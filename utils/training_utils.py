import torch
from torchvision.utils import make_grid
import numpy as np
import multiprocessing as mp
import os
import random
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils.common_utils import normalize_0_to_1


class DemorphingPlotManager:
    def __init__(self, num_plot_imgs, train_plot_interval, val_step, val_progress_dir):
        # Lists of global steps at which data is stored for plots
        self.train_plot_idx = []
        self.val_plot_idx = []
        self.num_plot_imgs = num_plot_imgs
        self.train_plot_interval = train_plot_interval
        self.val_step = val_step
        self.val_progress_dir = val_progress_dir
        self.train_data = []
        self.val_data = []
        self.train_reset_step = None

    def select_indices(self, mode, current_step=None, dataset_len=None):
        if mode == "train":
            # Range: [current_step, current_step + interval)
            start = current_step
            end = current_step + self.train_plot_interval
            candidates = list(range(start, end))

            if self.num_plot_imgs >= self.train_plot_interval:
                # Take all
                self.train_plot_idx = candidates
            else:
                # Sample without replacement
                self.train_plot_idx = random.sample(candidates, self.num_plot_imgs)
        elif mode == "val":
            assert dataset_len is not None, "dataset_len must be provided for validation"
            all_indices = list(range(dataset_len))
            if self.num_plot_imgs >= dataset_len:
                self.val_plot_idx = all_indices
            else:
                self.val_plot_idx = random.sample(all_indices, self.num_plot_imgs)
        else:
            raise ValueError("mode must be 'train' or 'val'")

    def check_current(self, mode, current_step, batch_idx=None, dataset_len=None):
        if mode == "train" and not self.train_plot_interval:
            return False

        if mode == "val" and not self.val_step:
            return False

        if mode == "train":
            if self.train_reset_step is None:
                self.train_reset_step = current_step + self.train_plot_interval
            elif self.train_reset_step <= current_step:
                self.train_plot_idx = []
                self.train_reset_step += self.train_plot_interval

            if len(self.train_plot_idx) == 0:
                self.select_indices(mode, current_step=current_step)
            return current_step in self.train_plot_idx

        elif mode == "val":
            if batch_idx == 0:
                self.val_plot_idx = []

            if len(self.val_plot_idx) == 0:
                self.select_indices(mode, dataset_len=dataset_len)
            return batch_idx in self.val_plot_idx
        else:
            raise ValueError("mode must be 'train' or 'val'")

    def prepare_imgs(self, mode, batch_data_dict):
        if mode == "train":
            self.train_data.append(
                [
                    normalize_0_to_1(batch_data_dict["a_img"][0].detach().cpu()),
                    normalize_0_to_1(batch_data_dict["a_prime_img"][0].detach().cpu()),
                    normalize_0_to_1(batch_data_dict["a_hat_img"][0].detach().cpu()),
                    normalize_0_to_1(batch_data_dict["b_img"][0].detach().cpu()),
                    normalize_0_to_1(batch_data_dict["b_hat_img"][0].detach().cpu()),
                    normalize_0_to_1(batch_data_dict["ab_img"][0].detach().cpu()),
                ]
            )
        elif mode == "val":
            self.val_data.append(
                [
                    normalize_0_to_1(batch_data_dict["a_img"][0].detach().cpu()),
                    normalize_0_to_1(batch_data_dict["a_prime_img"][0].detach().cpu()),
                    normalize_0_to_1(batch_data_dict["a_hat_img"][0].detach().cpu()),
                    normalize_0_to_1(batch_data_dict["b_img"][0].detach().cpu()),
                    normalize_0_to_1(batch_data_dict["b_hat_img"][0].detach().cpu()),
                    normalize_0_to_1(batch_data_dict["ab_img"][0].detach().cpu()),
                ]
            )

    def save_img_row(self, mode, current_step, batch_data_dict):
        self.prepare_imgs(mode, batch_data_dict)
        if mode == "train":
            if len(self.train_data) >= len(self.train_plot_idx):
                self.plot_n_images(
                    self.train_data,
                    titles=["A", "A'", "$\hat{A}$", "B", "$\hat{B}$", "AB"],
                    current_step=current_step,
                    save=True,
                    mode=mode,
                )
                self.train_data = []
        elif mode == "val":
            if len(self.val_data) >= len(self.val_plot_idx):
                self.plot_n_images(
                    self.val_data,
                    titles=["A", "A'", "$\hat{A}$", "B", "$\hat{B}$", "AB"],
                    current_step=current_step,
                    save=True,
                    mode=mode,
                )
                self.val_data = []
        else:
            raise ValueError("mode must be 'train' or 'val'")

    def plot_n_images(
        self,
        image_groups,
        titles=None,
        save=False,
        mode=None,
        current_step=None,
        title_space_ratio=0.3,
    ):
        n_rows = len(image_groups)
        max_images_per_row = max(len(group) for group in image_groups)

        images = [torch.cat(group, dim=2) for group in image_groups]
        grid = make_grid(images, nrow=1, padding=2, pad_value=1)
        grid_np = grid.permute(1, 2, 0).cpu().numpy()

        args = (
            grid_np,
            n_rows,
            max_images_per_row,
            titles,
            save,
            mode,
            current_step,
            self.val_progress_dir,
            title_space_ratio,
        )

        # Spawn subprocess to avoid extra VRAM usage
        proc = mp.Process(target=self._plot_worker, args=args)
        proc.start()
        proc.join()

    @staticmethod
    def _plot_worker(
        grid_np,
        n_rows,
        max_images_per_row,
        titles,
        save,
        mode,
        current_step,
        val_progress_dir,
        title_space_ratio,
    ):
        img_h, img_w = grid_np.shape[:2]
        single_row_height = img_h / n_rows
        title_space_px = int(title_space_ratio * single_row_height)
        white_band = np.ones((title_space_px, img_w, 3), dtype=grid_np.dtype)
        combined = np.vstack((white_band, grid_np))
        total_h = img_h + title_space_px

        dpi = 100
        fig, ax = plt.subplots(figsize=(img_w / dpi, total_h / dpi), dpi=dpi)
        ax.imshow(combined, extent=[0, img_w, 0, total_h])
        ax.set_xlim(0, img_w)
        ax.set_ylim(0, total_h)
        ax.axis("off")

        if titles:
            img_width = img_w / max_images_per_row
            x_centers = [(i + 0.5) * img_width for i in range(max_images_per_row)]
            y_text = total_h - title_space_px / 2
            fontsize = title_space_px * 0.4 / 1.2
            for i, title in enumerate(titles):
                if i >= max_images_per_row:
                    break
                ax.text(
                    x_centers[i],
                    y_text,
                    title,
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    color="black",
                )

        if save:
            os.makedirs(os.path.join(val_progress_dir, "visual_results"), exist_ok=True)
            if mode == "val":
                plt.savefig(
                    os.path.join(val_progress_dir, "visual_results", f"step_{current_step}.png"),
                    bbox_inches="tight",
                    pad_inches=0,
                )
            elif mode == "train":
                plt.savefig(
                    os.path.join(val_progress_dir, "visual_results", "training_progress.png"),
                    bbox_inches="tight",
                    pad_inches=0,
                )
        plt.close(fig)
