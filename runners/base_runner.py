import torch
import json
from pathlib import Path
import omegaconf
import sys
import os
import re
from configs.paths import DefaultPaths
from models.methods import methods_registry


class BaseRunner:
    def __init__(self, config):
        self.config = config
        self.method_config = config.methods_args[config.model.method]
        self.start_step = 0
        self.checkpoint_path = ""

    def setup(self):
        self._setup_device()
        self._setup_experiment_dir()
        self._setup_method()
        self._get_frs_thresh()

    def _setup_device(self):
        config_device = self.config.model["device"].lower()

        if config_device == "cpu":
            device = "cpu"
        elif config_device.isdigit():
            device = "cuda:{}".format(config_device)
        elif config_device.startswith("cuda:"):
            device = config_device
        else:
            raise ValueError("Incorrect Device Type")

        try:
            torch.randn(1).to(device)
            print("Device: {}".format(device))
        except Exception as e:
            print("Could not use device {}, {}".format(device, e))
            print("Set device to CPU")
            device = "cpu"

        self.device = device

    def _setup_experiment_dir(self):
        base_root = Path(__file__).resolve().parent.parent

        exp_dir = self.config.exp.exp_dir
        exp_dir_name = self.config.exp.name

        exp_path = base_root / exp_dir / exp_dir_name
        self.experiment_dir = exp_path
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        print(f"Experiment directory: {self.experiment_dir}")

        checkpoint_dir = self.experiment_dir / "checkpoints"
        if checkpoint_dir.exists() and checkpoint_dir.is_dir():
            checkpoints = [f for f in os.listdir(checkpoint_dir) if re.match(r"iteration_(\d+)(?:_[\w\.]+)?\.pt$", f)]

            if checkpoints:
                # Sort by iteration number
                checkpoints.sort(key=lambda f: int(re.search(r"iteration_(\d+)", f).group(1)))
                latest_checkpoint = checkpoints[-1]

                self.checkpoint_path = checkpoint_dir / latest_checkpoint
                self.start_step = int(re.search(r"iteration_(\d+)", latest_checkpoint).group(1))
                print(f"Found latest checkpoint: {latest_checkpoint} (step {self.start_step})")
            else:
                print("No checkpoints found in directory.")

        configs_path = self.experiment_dir / "configs"
        configs_path.mkdir(exist_ok=True)

        config_file = configs_path / f"config_{self.start_step}.yaml"
        omegaconf.OmegaConf.save(config=self.config, f=str(config_file))

        run_command_file = configs_path / f"run_command_{self.start_step}.sh"
        with open(run_command_file, "w") as f:
            f.write(" ".join(sys.argv))
            f.write("\n")

        checkpoints_dir = self.experiment_dir / "checkpoints"
        checkpoints_dir.mkdir(exist_ok=True)

        self.val_progress_dir = self.experiment_dir / "val_progress"
        self.val_progress_dir.mkdir(exist_ok=True)

        self.val_progress_file = self.val_progress_dir / "val_progress.txt"

        if self.start_step == 0 or not self.val_progress_file.exists():
            with open(self.val_progress_file, "w") as f:
                pass

    def _setup_method(self):
        method_name = self.config.model.method

        self.method = methods_registry[method_name](
            device=self.device,
            checkpoint_path=self.checkpoint_path,
            **self.config.methods_args[method_name],
        ).to(self.device)

    def _get_frs_thresh(self):
        frs_options = ["arcface", "curricularface", "adaface"]
        assert self.config.train.val_frs in frs_options, f"FRS model '{self.config.train.val_frs}' is not implemented!"

        with open(DefaultPaths.frs_thresholds) as f:
            frs_thresholds = json.load(f)

            self.frs_thresh = frs_thresholds[str(self.config.train.frs_fmr)][self.config.train.val_frs]
