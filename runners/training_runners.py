"""
This file defines training runners for demorphing models, including a base class and specific implementations.

This implementation uses variable names that differ from those in the original paper.
Instead, it follows the notation used in "StyleDemorpher: high-quality face demorphing via StyleGAN2's latent space".

Specifically, since training is performed only on bona fide and accomplice restoration scenarios, we have:
    A  - Document image of the bona fide or criminal identity based on the restoration scenario.
    B  - Document image of the accomplice identity that needs to be reconstructed.
    AB - Morph between A and B
    A' - Live capture image of identity A
    (A, A') pair represents the bona fide scenario. Note that A is treated as the bona fide user.
    (AB, A') pair represents the morphed scenario. Note that A is treated as the criminal.

This notation allows us to use the image set (A, B, AB, A') for training on both bona fide and morphed scenarios.

To implement a new method, create a new class inheriting from BaseDemorphingTrainingRunner.
Ensure that forward() and forward_val() are defined to return the data required by the loss function,
and that these requirements are properly specified in the configuration file.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, WeightedRandomSampler
from collections import defaultdict
from tqdm.auto import tqdm
from abc import abstractmethod
import numpy as np
import random
import re
from glob import glob
from runners.base_runner import BaseRunner
from datasets.loaders import InfiniteLoader
from datasets.datasets import datasets_registry
from training.losses import LossBuilder
from training.optimizers import optimizers
from training.loggers import TrainingLogger
from utils.class_registry import ClassRegistry
from utils.common_utils import toggle_grad
from utils.training_utils import DemorphingPlotManager
from utils.live_img_scheduler import LiveImageScheduler
from metrics.metrics import MetricsManager

training_runners = ClassRegistry()


@training_runners.add_to_registry(name="base_training_runner")
class BaseDemorphingTrainingRunner(BaseRunner):
    def setup(self):
        self._setup_device()
        self._setup_experiment_dir()
        self._setup_method()
        self._setup_logger()
        self._setup_datasets()

        start_batch_size = (
            self.config.train.bs_used_before_adv_loss if self.config.train.train_dis else self.config.model.batch_size
        )

        self._setup_dataloaders(start_batch_size)
        self._setup_optimizers()
        self._setup_loss()
        self._get_frs_thresh()
        self._setup_plot_manager()
        self._setup_metrics_manager()
        self._setup_live_img_scheduler()

        self.eval_metrics = ["DCI", "DAI", "DBI", "wasserstein", "demorphing_accuracy", "CER"]

        self.train_loss_accum = defaultdict(lambda: {"sum": 0.0, "count": 0})
        self.val_loss_accum = defaultdict(lambda: {"sum": 0.0, "count": 0})

        self.current_val_dataset_idx = 0

    def _setup_plot_manager(self):
        self.plot_manager = DemorphingPlotManager(
            num_plot_imgs=self.config.train.num_plot_imgs,
            train_plot_interval=self.config.train.log_step,
            val_step=self.config.train.val_step,
            val_progress_dir=self.val_progress_dir,
        )

    def _setup_metrics_manager(self):
        self.metrics_manager = MetricsManager(
            device=self.device, frs_model=self.config.train.val_frs, frs_thresh=self.frs_thresh
        )

    def _setup_live_img_scheduler(self):
        self.live_img_scheduler = LiveImageScheduler(
            start_step=self.config.train.live_scheduler_start_step,
            end_step=self.config.train.live_scheduler_end_step,
            final_prob=self.config.train.live_scheduler_final_prob,
        )

    def _setup_logger(self):
        self.logger = TrainingLogger(self.config, self.val_progress_file, verbose=True)

    def _set_discriminator_flag(self, dataset, value):
        if isinstance(dataset, ConcatDataset):
            for d in dataset.datasets:
                self._set_discriminator_flag(d, value)
        else:
            dataset.discriminator_imgs = value

    def _get_discriminator_flag(self, dataset):
        if isinstance(dataset, ConcatDataset):
            return getattr(dataset.datasets[0], "discriminator_imgs", False)
        else:
            return getattr(dataset, "discriminator_imgs", False)

    def _setup_datasets(self):
        print("Loading datasets...")

        def build_dataset(entry):
            dataset_cls = datasets_registry[entry["dataset_type"]]
            args = {k: v for k, v in entry.items() if k != "dataset_type"}
            return dataset_cls(**args)

        train_cfgs = self.config.data.train
        if len(train_cfgs) == 0:
            raise ValueError("No training datasets provided in config.data.train")

        train_datasets = []
        train_weights = []

        for cfg in train_cfgs:
            weight = cfg.pop("weight", 1.0)
            if weight <= 0:
                raise ValueError(f"Dataset weight must be > 0, got {weight}")
            ds = build_dataset(cfg)
            train_datasets.append(ds)
            train_weights.append(weight)

        # If multiple datasets => ConcatDataset, otherwise just use the single one
        self.train_dataset = ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
        self._train_dataset_weights = train_weights
        self._train_dataset_sizes = [len(d) for d in train_datasets]

        # NOTE: Test datasets do not use 'weight' argument
        test_cfgs = self.config.data.test
        if len(test_cfgs) == 0:
            raise ValueError("No test datasets provided in config.data.test")

        self.test_datasets = [build_dataset(cfg) for cfg in test_cfgs]
        self.num_val_datasets = len(self.test_datasets)

    def _setup_dataloaders(self, batch_size, discriminator_imgs=False):
        self._set_discriminator_flag(self.train_dataset, discriminator_imgs)
        for ds in self.test_datasets:
            self._set_discriminator_flag(ds, discriminator_imgs)

        train_sampler = None
        train_shuffle = True

        if len(self._train_dataset_sizes) > 1:
            all_one = all(w == 1.0 for w in self._train_dataset_weights)

            if not all_one:
                sample_weights = torch.cat(
                    [
                        torch.full((ds_size,), float(ds_weight), dtype=torch.double)
                        for ds_weight, ds_size in zip(self._train_dataset_weights, self._train_dataset_sizes)
                    ]
                )

                train_sampler = WeightedRandomSampler(
                    weights=sample_weights,
                    num_samples=len(sample_weights),
                    replacement=True,
                )

                train_shuffle = False

        self.train_dataloader = InfiniteLoader(
            self.train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            shuffle=train_shuffle,
            num_workers=self.config.model.workers,
            drop_last=True,
            is_infinite=True,
            pin_memory=("cuda" in self.device),
        )

        self.test_dataloaders = [
            InfiniteLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=self.config.model.workers,
                is_infinite=False,
                pin_memory=("cuda" in self.device),
            )
            for ds in self.test_datasets
        ]

    def _setup_optimizers(self):
        params = list(self.method.demorpher.parameters())

        optimizer_args = dict(self.config.optimizers[self.config.train.demorpher_optimizer])
        optimizer_args["params"] = params
        self.demorpher_optimizer = optimizers[self.config.train.demorpher_optimizer](**optimizer_args)

        if self.checkpoint_path != "":
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            if "demorpher_opt" in ckpt.keys():
                self.demorpher_optimizer.load_state_dict(ckpt["demorpher_opt"])
            else:
                print("[WARNING] continuing training without loading encoder optimizer state!")

        if self.config.train.train_dis:
            params = list(self.method.discriminator.parameters())
            optimizer_args = dict(self.config.optimizers[self.config.train.disc_optimizer])
            optimizer_args["params"] = params
            self.disc_optimizer = optimizers[self.config.train.disc_optimizer](**optimizer_args)

            if self.checkpoint_path != "":
                if "disc_opt" in ckpt.keys():
                    self.disc_optimizer.load_state_dict(ckpt["disc_opt"])
                else:
                    print("[WARNING] continuing training without loading disc optimizer state!")

    def _setup_loss(self):
        method_losses_dict = self.config.method_losses
        disc_losses_dict = self.config.disc_losses

        self.loss_builder = LossBuilder(method_losses_dict, disc_losses_dict, self.device)
        self.required_keys = self.loss_builder.required_input_keys

    def _accumulate_loss(self, mode, loss_dict):
        accum = self.train_loss_accum if mode == "train" else self.val_loss_accum if mode == "val" else None
        if accum is None:
            raise ValueError(f"Unknown mode: {mode}")

        for k, v in loss_dict.items():
            accum[k]["sum"] += float(v)
            accum[k]["count"] += 1

    def _get_and_reset_mean_losses(self, mode):
        """Compute and reset mean losses for 'train' or 'val'."""
        if mode == "train":
            accum = self.train_loss_accum
        elif mode == "val":
            accum = self.val_loss_accum
        else:
            raise ValueError(f"Unknown mode: {mode}")

        mean_losses = {k: v["sum"] / v["count"] for k, v in accum.items() if v["count"] > 0}
        accum.clear()
        return mean_losses

    def _prepare_input_data(
        self,
        a_img,
        a_prime_img,
        b_img,
        ab_img,
        a_img_clean,
        a_prime_img_clean,
        b_img_clean,
        a_img_hres,
        a_prime_img_hres,
        b_img_hres,
        use_a_prime,
    ):
        # Always include this data
        input_data_dict = {
            "a_img": a_img,
            "a_prime_img": a_prime_img,
            "a_chosen_img": a_prime_img if use_a_prime else a_img,
            "b_img": b_img,
            "ab_img": ab_img,
            "a_img_clean": a_img_clean,
            "a_prime_img_clean": a_prime_img_clean,
            "a_chosen_img_clean": a_prime_img_clean if use_a_prime else a_img_clean,
            "b_img_clean": b_img_clean,
            "a_img_hres": a_img_hres,
            "a_prime_img_hres": a_prime_img_hres,
            "a_chosen_img_hres": a_prime_img_hres if use_a_prime else a_img_hres,
            "b_img_hres": b_img_hres,
            "use_a_prime": use_a_prime,
        }

        # Encode and include only what is required
        with torch.no_grad():
            if any(k in self.required_keys for k in ["a_w", "a_feat", "a_chosen_w", "a_chosen_feat"]):
                a_w, a_feat = self.method.sfe_encode(a_img)
                input_data_dict.update({"a_w": a_w, "a_feat": a_feat})
            else:
                a_w = a_feat = None

            if any(
                k in self.required_keys
                for k in ["a_w_clean", "a_feat_clean", "a_chosen_w_clean", "a_chosen_feat_clean"]
            ):
                a_w_clean, a_feat_clean = self.method.sfe_encode(a_img_clean)
                input_data_dict.update({"a_w_clean": a_w_clean, "a_feat_clean": a_feat_clean})
            else:
                a_w_clean = a_feat_clean = None

            if any(k in self.required_keys for k in ["a_prime_w", "a_prime_feat", "a_chosen_w", "a_chosen_feat"]):
                a_prime_w, a_prime_feat = self.method.sfe_encode(a_prime_img)
                input_data_dict.update({"a_prime_w": a_prime_w, "a_prime_feat": a_prime_feat})
            else:
                a_prime_w = a_prime_feat = None

            if any(
                k in self.required_keys
                for k in ["a_prime_w_clean", "a_prime_feat_clean", "a_chosen_w_clean", "a_chosen_feat_clean"]
            ):
                a_prime_w_clean, a_prime_feat_clean = self.method.sfe_encode(a_prime_img_clean)
                input_data_dict.update({"a_prime_w_clean": a_prime_w_clean, "a_prime_feat_clean": a_prime_feat_clean})
            else:
                a_prime_w_clean = a_prime_feat_clean = None

            if "a_chosen_w" in self.required_keys or "a_chosen_feat" in self.required_keys:
                input_data_dict["a_chosen_w"] = a_prime_w if use_a_prime else a_w
                input_data_dict["a_chosen_feat"] = a_prime_feat if use_a_prime else a_feat

            if "a_chosen_w_clean" in self.required_keys or "a_chosen_feat_clean" in self.required_keys:
                input_data_dict["a_chosen_w_clean"] = a_prime_w_clean if use_a_prime else a_w_clean
                input_data_dict["a_chosen_feat_clean"] = a_prime_feat_clean if use_a_prime else a_feat_clean

            if any(k in self.required_keys for k in ["b_w", "b_feat"]):
                b_w, b_feat = self.method.sfe_encode(b_img)
                input_data_dict.update({"b_w": b_w, "b_feat": b_feat})

            if any(k in self.required_keys for k in ["b_w_clean", "b_feat_clean"]):
                b_w_clean, b_feat_clean = self.method.sfe_encode(b_img_clean)
                input_data_dict.update({"b_w_clean": b_w_clean, "b_feat_clean": b_feat_clean})

            if any(k in self.required_keys for k in ["ab_w", "ab_feat"]):
                ab_w, ab_feat = self.method.sfe_encode(ab_img)
                input_data_dict.update({"ab_w": ab_w, "ab_feat": ab_feat})

        return input_data_dict

    def _get_save_dict(self):
        state_dict = {
            "demorpher": self.method.demorpher.state_dict(),
        }

        # Add discriminator if used
        if self.config.train.train_dis:
            state_dict["discriminator"] = self.method.discriminator.state_dict()

        save_dict = {
            "state_dict": state_dict,
            "demorpher_opt": self.demorpher_optimizer.state_dict(),
            "numpy_rng_state": np.random.get_state(),
            "random_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

        if self.config.train.train_dis:
            save_dict["disc_opt"] = self.disc_optimizer.state_dict()

        return save_dict

    def _cleanup_old_checkpoints(self, ckpt_dir, max_checkpoints, maximize_metric):
        ckpt_paths = sorted(glob(os.path.join(ckpt_dir, "iteration_*.pt")))
        if len(ckpt_paths) <= max_checkpoints:
            return

        pattern = re.compile(r"iteration_(\d+)(?:_([\d\.eE+-]+))?\.pt")
        ckpts = []
        for path in ckpt_paths:
            m = pattern.search(os.path.basename(path))
            if not m:
                continue
            iteration = int(m.group(1))
            metric = float(m.group(2)) if m.group(2) is not None else None
            ckpts.append((iteration, metric, path))

        with_metric = [c for c in ckpts if c[1] is not None]
        without_metric = [c for c in ckpts if c[1] is None]

        if len(with_metric) == 0:
            # Case 1: only iteration-based -> remove oldest
            to_delete = min(ckpts, key=lambda c: c[0])

        elif len(without_metric) == 0:
            # Case 2: only metric-based -> remove worst metric
            if maximize_metric:
                worst_val = min(c[1] for c in with_metric)
            else:
                worst_val = max(c[1] for c in with_metric)

            # Get all with that worst metric, then pick the oldest among them
            worst_candidates = [c for c in with_metric if c[1] == worst_val]
            to_delete = min(worst_candidates, key=lambda c: c[0])

        else:
            # Case 3: mix -> remove oldest without metric
            to_delete = min(without_metric, key=lambda c: c[0])

        print(f"Removing old checkpoint: {to_delete[2]}")
        os.remove(to_delete[2])

    def save_checkpoint(self, eval_metric=None, max_checkpoints=3, maximize_metric=True):
        if eval_metric is None:
            filename = f"iteration_{self.global_step}.pt"
        else:
            filename = f"iteration_{self.global_step}_{eval_metric}.pt"

        ckpt_dir = os.path.join(self.experiment_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)

        checkpoint_path = os.path.join(ckpt_dir, filename)
        save_dict = self._get_save_dict()

        # Before saving make sure to enforce checkpoint limit
        self._cleanup_old_checkpoints(ckpt_dir, max_checkpoints, maximize_metric)

        print(f"Saving checkpoint to {checkpoint_path}")
        torch.save(save_dict, checkpoint_path)

    def to_train(self):
        self.method.train()

    def to_eval(self):
        self.method.eval()

    def run(self):
        self.to_train()
        wass_val = None
        for self.global_step in range(self.start_step, self.config.train.steps + 1):
            loss_dict = self.train_step()
            self._accumulate_loss("train", loss_dict)

            self.logger.update_progress(self.global_step, loss_dict)

            if (
                self.config.train.val_step
                and self.global_step % self.config.train.val_step == 0
                and self.global_step != self.start_step
            ):
                mean_val_losses, metrics_results, wass_val, hist_fig = self.validate()
                print("\n" + metrics_results)

                mean_train_losses = self._get_and_reset_mean_losses("train")

                self.logger.save_validation_data(
                    self.global_step, mean_train_losses, mean_val_losses, metrics_results, hist_fig
                )

            if (
                self.config.train.checkpoint_step
                and self.global_step % self.config.train.checkpoint_step == 0
                and self.global_step != self.start_step
            ):
                self.save_checkpoint(wass_val)

    def train_step(self):
        if self.config.train.train_dis and self.global_step >= self.config.train.dis_train_start_step:
            if self.global_step == self.config.train.dis_train_start_step:
                print("Start training with discriminator")
                self.logger.force_new_block()

            # If needed lower batch size once discriminator starts training. bs_used_before_adv_loss param in config
            if self.train_dataloader.batch_size != self.config.model.batch_size:
                print(f"Changing batch size from {self.train_dataloader.batch_size} to {self.config.model.batch_size}")
                self._setup_dataloaders(self.config.model.batch_size, discriminator_imgs=True)

            if not self._get_discriminator_flag(self.train_dataset):
                print("Updating dataset(s) to return images for discriminator")
                self._setup_dataloaders(self.config.model.batch_size, discriminator_imgs=True)

        (
            a_img,
            a_prime_img,
            b_img,
            ab_img,
            a_img_clean,
            a_prime_img_clean,
            b_img_clean,
            a_img_hres,
            a_prime_img_hres,
            b_img_hres,
        ) = next(self.train_dataloader)

        non_blocking = "cuda" in str(self.device)

        (
            a_img,
            a_prime_img,
            b_img,
            ab_img,
            a_img_clean,
            a_prime_img_clean,
            b_img_clean,
            a_img_hres,
            a_prime_img_hres,
            b_img_hres,
        ) = (
            a_img.to(self.device, non_blocking=non_blocking),
            a_prime_img.to(self.device, non_blocking=non_blocking),
            b_img.to(self.device, non_blocking=non_blocking),
            ab_img.to(self.device, non_blocking=non_blocking),
            a_img_clean.to(self.device, non_blocking=non_blocking),
            a_prime_img_clean.to(self.device, non_blocking=non_blocking),
            b_img_clean.to(self.device, non_blocking=non_blocking),
            a_img_hres.to(self.device, non_blocking=non_blocking),
            a_prime_img_hres.to(self.device, non_blocking=non_blocking),
            b_img_hres.to(self.device, non_blocking=non_blocking),
        )

        # Make a choice between A and A'
        use_a_prime = self.live_img_scheduler(self.global_step)

        input_data_dict = self._prepare_input_data(
            a_img,
            a_prime_img,
            b_img,
            ab_img,
            a_img_clean,
            a_prime_img_clean,
            b_img_clean,
            a_img_hres,
            a_prime_img_hres,
            b_img_hres,
            use_a_prime,
        )

        loss_dict = {}
        self.demorpher_optimizer.zero_grad()

        self.reset_vars()

        # Bona fide case
        bona_fide_batch_data_dict = self.forward(a_img, a_prime_img, mode="bona_fide")
        bona_fide_batch_data_dict = {**bona_fide_batch_data_dict, **input_data_dict}
        bona_fide_method_loss, bona_fide_loss_dict = self.loss_builder.method_loss(
            bona_fide_batch_data_dict,
            mode="bona_fide",
        )
        bona_fide_method_loss.backward()

        bona_fide_loss_dict["bona_fide_method_loss"] = float(bona_fide_method_loss)
        loss_dict.update(bona_fide_loss_dict)

        # Morph case
        morph_batch_data_dict = self.forward(
            ab_img, a_prime_img if use_a_prime else a_img, mode="morph", use_a_prime=use_a_prime
        )
        morph_batch_data_dict = {**morph_batch_data_dict, **input_data_dict}
        morph_method_loss, morph_loss_dict = self.loss_builder.method_loss(
            morph_batch_data_dict,
            mode="morph",
        )
        morph_method_loss.backward()

        morph_loss_dict["morph_method_loss"] = float(morph_method_loss)
        loss_dict.update(morph_loss_dict)

        # Total method loss
        total_method_loss_val = bona_fide_loss_dict["bona_fide_method_loss"] + morph_loss_dict["morph_method_loss"]
        loss_dict["total_method_loss"] = total_method_loss_val

        self.demorpher_optimizer.step()

        if self.plot_manager.check_current(mode="train", current_step=self.global_step):
            plot_dict = {
                "a_hat_img": bona_fide_batch_data_dict["a_hat_img"],
                "b_hat_img": morph_batch_data_dict["b_hat_img"],
            }
            plot_dict = {**plot_dict, **input_data_dict}
            self.plot_manager.save_img_row(mode="train", current_step=self.global_step, batch_data_dict=plot_dict)

        if self.config.train.train_dis and self.global_step >= self.config.train.dis_train_start_step:
            toggle_grad(self.method.discriminator, True)
            self.method.discriminator.train()
            self.disc_optimizer.zero_grad()

            # Bona fide case
            bona_fide_disc_loss, bona_fide_disc_loss_dict = self.loss_builder.disc_loss(
                self.method.discriminator, bona_fide_batch_data_dict, mode="bona_fide"
            )
            bona_fide_disc_loss.backward()
            bona_fide_disc_loss_dict["bona_fide_disc_loss"] = float(bona_fide_disc_loss)
            loss_dict.update(bona_fide_disc_loss_dict)

            # Morph case
            morph_disc_loss, morph_disc_loss_dict = self.loss_builder.disc_loss(
                self.method.discriminator, morph_batch_data_dict, mode="morph"
            )
            morph_disc_loss.backward()
            morph_disc_loss_dict["morph_disc_loss"] = float(morph_disc_loss)
            loss_dict.update(morph_disc_loss_dict)

            # Total disc loss
            total_disc_loss_val = (
                bona_fide_disc_loss_dict["bona_fide_disc_loss"] + morph_disc_loss_dict["morph_disc_loss"]
            )
            loss_dict["disc_total_loss"] = total_disc_loss_val

            self.disc_optimizer.step()

            toggle_grad(self.method.discriminator, False)
            self.method.discriminator.eval()

        return loss_dict

    @torch.inference_mode()
    def validate(self):
        self.to_eval()
        test_dataloader = self.test_dataloaders[self.current_val_dataset_idx]

        dataset_len = len(test_dataloader)

        for idx, (
            a_img,
            a_prime_img,
            b_img,
            ab_img,
            a_img_clean,
            a_prime_img_clean,
            b_img_clean,
            a_img_hres,
            a_prime_img_hres,
            b_img_hres,
        ) in enumerate(tqdm(test_dataloader, desc="Validating", leave=True)):
            non_blocking = "cuda" in str(self.device)

            (
                a_img,
                a_prime_img,
                b_img,
                ab_img,
                a_img_clean,
                a_prime_img_clean,
                b_img_clean,
                a_img_hres,
                a_prime_img_hres,
                b_img_hres,
            ) = (
                a_img.to(self.device, non_blocking=non_blocking),
                a_prime_img.to(self.device, non_blocking=non_blocking),
                b_img.to(self.device, non_blocking=non_blocking),
                ab_img.to(self.device, non_blocking=non_blocking),
                a_img_clean.to(self.device, non_blocking=non_blocking),
                a_prime_img_clean.to(self.device, non_blocking=non_blocking),
                b_img_clean.to(self.device, non_blocking=non_blocking),
                a_img_hres.to(self.device, non_blocking=non_blocking),
                a_prime_img_hres.to(self.device, non_blocking=non_blocking),
                b_img_hres.to(self.device, non_blocking=non_blocking),
            )

            # NOTE: A' is always used during validation
            use_a_prime = True

            input_data_dict = self._prepare_input_data(
                a_img,
                a_prime_img,
                b_img,
                ab_img,
                a_img_clean,
                a_prime_img_clean,
                b_img_clean,
                a_img_hres,
                a_prime_img_hres,
                b_img_hres,
                use_a_prime,
            )

            batch_data_dict = self.forward_val(input_data_dict, use_a_prime)

            if self.plot_manager.check_current(
                mode="val", current_step=self.global_step, batch_idx=idx, dataset_len=dataset_len
            ):
                self.plot_manager.save_img_row(
                    mode="val", current_step=self.global_step, batch_data_dict=batch_data_dict
                )

            method_loss, loss_dict = self.loss_builder.method_loss(batch_data_dict)

            loss_dict["method_loss"] = float(method_loss)

            if self.config.train.train_dis and self.global_step >= self.config.train.dis_train_start_step:
                disc_loss, disc_losses_dict = self.loss_builder.disc_loss(self.method.discriminator, batch_data_dict)
                loss_dict.update(disc_losses_dict)

            self._accumulate_loss("val", loss_dict)
            self.metrics_manager.compute_metrics(batch_data_dict)

        mean_val_losses = self._get_and_reset_mean_losses("val")

        metrics_results, wass_val, hist_fig = self.metrics_manager.finalize_metrics(self.eval_metrics)

        self.current_val_dataset_idx = (self.current_val_dataset_idx + 1) % self.num_val_datasets
        self.to_train()
        return mean_val_losses, metrics_results, wass_val, hist_fig

    @abstractmethod
    def forward(self, *args, **kwargs):
        raise NotImplementedError()

    @abstractmethod
    def forward_val(self, *args, **kwargs):
        raise NotImplementedError()

    @abstractmethod
    def reset_vars(self, *args, **kwargs):
        raise NotImplementedError()


@training_runners.add_to_registry(name="sfdemorpher")
class SFDemorpherTrainingRunner(BaseDemorphingTrainingRunner):
    def reset_vars(self):
        self.ab_img = None
        self.ab_w = None
        self.ab_fused_feat = None
        self.a_img = None
        self.a_w = None
        self.a_fused_feat = None
        self.a_prime_img = None
        self.a_prime_w = None
        self.a_prime_fused_feat = None

    def sfe_encode_and_store(self, doc_img, ref_img, mode, use_a_prime=False):
        if mode == "morph":
            self.ab_img = doc_img
            if self.ab_img.shape[-2:] != (256, 256):
                self.ab_img = F.interpolate(self.ab_img, size=(256, 256), mode="bilinear", align_corners=True)
            self.ab_img = self.ab_img.clamp(-1, 1)

            self.ab_w, self.ab_fused_feat = self.method.sfe_encode(self.ab_img)
            if use_a_prime:
                if self.a_prime_w is None:
                    self.a_prime_img = ref_img
                    if self.a_prime_img.shape[-2:] != (256, 256):
                        self.a_prime_img = F.interpolate(
                            self.a_prime_img, size=(256, 256), mode="bilinear", align_corners=True
                        )
                    self.a_prime_img = self.a_prime_img.clamp(-1, 1)

                    self.a_prime_w, self.a_prime_fused_feat = self.method.sfe_encode(self.a_prime_img)
                return (
                    self.ab_img,
                    self.ab_w,
                    self.ab_fused_feat,
                    self.a_prime_img,
                    self.a_prime_w,
                    self.a_prime_fused_feat,
                )
            else:
                if self.a_w is None:
                    self.a_img = ref_img
                    if self.a_img.shape[-2:] != (256, 256):
                        self.a_img = F.interpolate(self.a_img, size=(256, 256), mode="bilinear", align_corners=True)
                    self.a_img = self.a_img.clamp(-1, 1)
                    self.a_w, self.a_fused_feat = self.method.sfe_encode(self.a_img)
                return self.ab_img, self.ab_w, self.ab_fused_feat, self.a_img, self.a_w, self.a_fused_feat
        elif mode == "bona_fide":
            if self.a_w is None:
                self.a_img = doc_img
                if self.a_img.shape[-2:] != (256, 256):
                    self.a_img = F.interpolate(self.a_img, size=(256, 256), mode="bilinear", align_corners=True)
                self.a_img = self.a_img.clamp(-1, 1)

                self.a_w, self.a_fused_feat = self.method.sfe_encode(self.a_img)

            if self.a_prime_w is None:
                self.a_prime_img = ref_img
                if self.a_prime_img.shape[-2:] != (256, 256):
                    self.a_prime_img = F.interpolate(
                        self.a_prime_img, size=(256, 256), mode="bilinear", align_corners=True
                    )
                self.a_prime_img = self.a_prime_img.clamp(-1, 1)

                self.a_prime_w, self.a_prime_fused_feat = self.method.sfe_encode(self.a_prime_img)
            return self.a_img, self.a_w, self.a_fused_feat, self.a_prime_img, self.a_prime_w, self.a_prime_fused_feat

    def forward(self, doc_img, ref_img, mode, use_a_prime=False):
        self.doc_img, self.doc_w, self.doc_fused_feat, self.ref_img, self.ref_w, self.ref_fused_feat = (
            self.sfe_encode_and_store(doc_img, ref_img, mode, use_a_prime)
        )

        demorph_img, demorph_w, demorph_feat = self.method(
            (self.doc_img, self.doc_w, self.doc_fused_feat),
            (self.ref_img, self.ref_w, self.ref_fused_feat),
            return_latents=True,
        )
        use_adv_loss = self.config.train.train_dis and self.global_step >= self.config.train.dis_train_start_step

        if use_adv_loss:
            disc_demorph = self.method.discriminator(demorph_img, None)
        else:
            disc_demorph = None

        demorph_img_small = F.interpolate(
            demorph_img, size=(doc_img.size(2), doc_img.size(3)), mode="bilinear", align_corners=True
        ).clamp(-1, 1)

        if mode == "bona_fide":
            prefix = "a_hat"
        elif mode == "morph":
            prefix = "b_hat"
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        batch_data_dict = {
            f"{prefix}_img_hres": demorph_img,
            f"{prefix}_img": demorph_img_small,
            f"{prefix}_w": demorph_w,
            f"{prefix}_feat": demorph_feat,
            f"disc_{prefix}": disc_demorph,
            "use_adv_loss": use_adv_loss,
            "step": self.global_step,
        }

        return batch_data_dict

    def forward_val(self, input_data_dict, use_a_prime=True):
        b_hat_img, b_hat_w, b_hat_feat = self.method(
            input_data_dict["ab_img"],
            input_data_dict["a_prime_img"] if use_a_prime else input_data_dict["a_img"],
            return_latents=True,
        )

        a_hat_img, a_hat_w, a_hat_feat = self.method(
            input_data_dict["a_img"], input_data_dict["a_prime_img"], return_latents=True
        )
        use_adv_loss = self.config.train.train_dis and self.global_step >= self.config.train.dis_train_start_step

        if use_adv_loss:
            disc_a_hat = self.method.discriminator(a_hat_img, None)
            disc_b_hat = self.method.discriminator(b_hat_img, None)
        else:
            disc_a_hat = disc_b_hat = None

        size = input_data_dict["ab_img"].shape[2:]

        a_hat_img_small = F.interpolate(a_hat_img, size=size, mode="bilinear", align_corners=True).clamp(-1, 1)
        b_hat_img_small = F.interpolate(b_hat_img, size=size, mode="bilinear", align_corners=True).clamp(-1, 1)

        batch_data_dict = {
            **input_data_dict,  # include all input keys
            "a_hat_img": a_hat_img_small,
            "b_hat_img": b_hat_img_small,
            "a_hat_img_hres": a_hat_img,
            "b_hat_img_hres": b_hat_img,
            "a_hat_w": a_hat_w,
            "b_hat_w": b_hat_w,
            "a_hat_feat": a_hat_feat,
            "b_hat_feat": b_hat_feat,
            "disc_a_hat": disc_a_hat,
            "disc_b_hat": disc_b_hat,
            "use_adv_loss": use_adv_loss,
            "step": None,
        }

        return batch_data_dict


@training_runners.add_to_registry(name="sfdemorpher_idm")
class SFDemorpherIDMTrainingRunner(BaseDemorphingTrainingRunner):
    def reset_vars(self):
        pass

    def forward(self, doc_img, ref_img, mode, use_a_prime=False):
        demorph_img, demorph_w, demorph_feat = self.method(doc_img, ref_img, return_latents=True)

        use_adv_loss = self.config.train.train_dis and self.global_step >= self.config.train.dis_train_start_step

        if use_adv_loss:
            disc_demorph = self.method.discriminator(demorph_img, None)
        else:
            disc_demorph = None

        demorph_img_small = F.interpolate(
            demorph_img, size=(doc_img.size(2), doc_img.size(3)), mode="bilinear", align_corners=True
        ).clamp(-1, 1)

        if mode == "bona_fide":
            prefix = "a_hat"
        elif mode == "morph":
            prefix = "b_hat"
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        batch_data_dict = {
            f"{prefix}_img_hres": demorph_img,
            f"{prefix}_img": demorph_img_small,
            f"{prefix}_w": demorph_w,
            f"{prefix}_feat": demorph_feat,
            f"disc_{prefix}": disc_demorph,
            "use_adv_loss": use_adv_loss,
            "step": self.global_step,
        }

        return batch_data_dict

    def forward_val(self, input_data_dict, use_a_prime=True):
        b_hat_img, b_hat_w, b_hat_feat = self.method(
            input_data_dict["ab_img"],
            input_data_dict["a_prime_img"] if use_a_prime else input_data_dict["a_img"],
            return_latents=True,
        )

        a_hat_img, a_hat_w, a_hat_feat = self.method(
            input_data_dict["a_img"], input_data_dict["a_prime_img"], return_latents=True
        )
        use_adv_loss = self.config.train.train_dis and self.global_step >= self.config.train.dis_train_start_step

        if use_adv_loss:
            disc_a_hat = self.method.discriminator(a_hat_img, None)
            disc_b_hat = self.method.discriminator(b_hat_img, None)
        else:
            disc_a_hat = disc_b_hat = None

        size = input_data_dict["ab_img"].shape[2:]

        a_hat_img_small = F.interpolate(a_hat_img, size=size, mode="bilinear", align_corners=True).clamp(-1, 1)
        b_hat_img_small = F.interpolate(b_hat_img, size=size, mode="bilinear", align_corners=True).clamp(-1, 1)

        batch_data_dict = {
            **input_data_dict,  # include all input keys
            "a_hat_img": a_hat_img_small,
            "b_hat_img": b_hat_img_small,
            "a_hat_img_hres": a_hat_img,
            "b_hat_img_hres": b_hat_img,
            "a_hat_w": a_hat_w,
            "b_hat_w": b_hat_w,
            "a_hat_feat": a_hat_feat,
            "b_hat_feat": b_hat_feat,
            "disc_a_hat": disc_a_hat,
            "disc_b_hat": disc_b_hat,
            "use_adv_loss": use_adv_loss,
            "step": None,
        }

        return batch_data_dict
