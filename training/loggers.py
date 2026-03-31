from tqdm import tqdm
import sys
import os
import matplotlib.pyplot as plt


class TrainingLogger:
    def __init__(self, config, val_progress_file, verbose=True):
        self.training_steps = config.train.steps
        self.val_step = config.train.val_step
        self.val_progress_file = val_progress_file
        self.verbose = verbose

        self.progress_bar = tqdm(total=self.training_steps, desc="Training", leave=True)
        self.num_info_lines = 0
        self._force_new_block = False

    def force_new_block(self):
        self._force_new_block = True

    def update_progress(self, step, loss_dict):
        self.progress_bar.n = step

        if not self.verbose:
            self.progress_bar.refresh()
            return

        # Clear the old info
        if self.num_info_lines and not self._force_new_block:
            sys.stdout.write(f"\033[{self.num_info_lines}F")  # move up
            sys.stdout.write("\033[J")  # clear below
        else:
            # Do not clear anything
            self._force_new_block = False

        self.progress_bar.refresh()

        info_lines = [f"{k:<80}: {v:.6f}" for k, v in loss_dict.items()]
        print("\n".join(info_lines))
        self.num_info_lines = len(info_lines)

        # Redraw the bar above this block
        self.progress_bar.refresh()

    def save_validation_data(self, step, mean_train_losses, mean_val_losses, metrics_results, hist_fig):
        with open(self.val_progress_file, "a") as f:
            f.write("=" * 120 + "\n")
            f.write(f"Validation Summary — Step {step}\n\n")

            f.write("Mean Train Losses:\n")
            for k, v in mean_train_losses.items():
                f.write(f"  {k:<80}: {v:.6f}\n")

            f.write("\nMean Validation Losses:\n")
            for k, v in mean_val_losses.items():
                f.write(f"  {k:<80}: {v:.6f}\n")

            if metrics_results:
                f.write("\nMetrics Results:\n")
                f.write(f"  {metrics_results.strip()}\n")

            f.write("\n" + "=" * 120 + "\n\n")

        if hist_fig is not None:
            val_dir = os.path.dirname(self.val_progress_file)

            fig_dir = os.path.join(val_dir, "histograms")
            os.makedirs(fig_dir, exist_ok=True)

            fig_path = os.path.join(fig_dir, f"step_{step}.png")
            hist_fig.savefig(fig_path, bbox_inches="tight", dpi=500)
            plt.close(hist_fig)
            del hist_fig
            print(f"Validation histogram saved: {fig_path}")

        print(f"Validation log saved: {self.val_progress_file}")
        self._force_new_block = True
