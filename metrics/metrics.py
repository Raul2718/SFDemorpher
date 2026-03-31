import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from scipy.stats import wasserstein_distance
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.ticker import FuncFormatter
from scipy.interpolate import interp1d
from sklearn.metrics import roc_curve
from models.face_recognition.adaface.model import AdaFace
from models.face_recognition.arcface.model import ArcFace
from models.face_recognition.curricularface.model import CurricularFace
from utils.crop_faces import FaceCropper


class MetricsManager:
    def __init__(
        self,
        device,
        frs_model,
        frs_thresh,
        face_crop_type="mtcnn_aligned_crop",
        method_names=None,  # internal keys, e.g. ['sfdemorpher', 'sfdemorpher_step1000']
        default_method_name="SFDemorpher",
        method_display_map=None,  # dict: internal key => display name
        score_method_names=None,  # e.g. ['acida']
        score_method_display_map=None,  # dict: internal key => display name
        bootstrap_method_name=None,
        curve_colors=None,
    ):
        self.metrics_func_map = {
            "demorphing_accuracy": self.compute_demorphing_accuracy,
            "DCI": self.compute_dci,  # DCI = DNTI(A) for accomplice restoration or DNTI(C) for criminal restoration
            "DAI": self.compute_dai,  # DAI = DTI(A) for accomplice restoration or DTI(C) for criminal restoration
            "DBI": self.compute_dbi,  # DBI = DTA(B) for bona fide restoration
            "CER": self.compute_cer,
            "wasserstein": self.compute_wasserstein,
        }

        self.device = device
        frs_options = {"arcface": ArcFace, "curricularface": CurricularFace, "adaface": AdaFace}
        self.face_cropper = FaceCropper(device=self.device, crop_type=face_crop_type)
        self.frs = frs_options[frs_model](device=self.device)
        self.frs_thresh = frs_thresh

        self.baseline = frs_options[frs_model].__name__

        self.default_method_name = default_method_name
        self.method_names = []
        self.set_method_names(method_names)
        self.method_display_map = dict(method_display_map or {})

        self.score_method_names = list(score_method_names or [])
        self.score_method_display_map = dict(score_method_display_map or {})
        self.score_method_scores = defaultdict(lambda: {"bona_fide": [], "morph": []})

        self.bootstrap_method_name = bootstrap_method_name

        self.curve_colors = curve_colors or []

        self._reset_scores()

    def set_method_names(self, method_names):
        """
        If None or empty => single-method using default_method_name and
        expects a_hat_img and b_hat_img.
        If provided => expects suffixed keys with the method name:
           a_hat_img_<Name>, b_hat_img_<Name>
        """
        if not method_names:
            self.method_names = [self.default_method_name]
            self.multi_method = False
        else:
            self.method_names = list(method_names)
            self.multi_method = True

    def _get_bootstrapped_stats(self, morph_scores, bona_scores, n_bootstraps=1000):
        """
        Calculates the +/-1 std. dev. bands using roc_curve.
        """
        morph_scores = np.array(morph_scores)
        bona_scores = np.array(bona_scores)

        common_x = np.logspace(np.log10(1e-4), np.log10(1.0), 5000)
        interpolated_ys = []

        for _ in range(n_bootstraps):
            # Resample
            m_sample = np.random.choice(morph_scores, size=len(morph_scores), replace=True)
            b_sample = np.random.choice(bona_scores, size=len(bona_scores), replace=True)

            # Labels: 1 for bona fide, 0 for morph
            y_true = np.concatenate([np.zeros(len(m_sample)), np.ones(len(b_sample))])
            y_scores = np.concatenate([m_sample, b_sample])

            fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1, drop_intermediate=False)

            x = fpr  # MACER
            y = 1.0 - tpr  # BSCER

            # Clean up for interpolation
            unique_indices = np.append(np.where(np.diff(x) > 0)[0], len(x) - 1)
            x_unique = x[unique_indices]
            y_unique = y[unique_indices]

            if len(x_unique) < 2:
                continue

            # Interpolate to common grid mimicking step-post
            f = interp1d(
                x_unique, y_unique, kind="previous", bounds_error=False, fill_value=(y_unique[0], y_unique[-1])
            )
            interpolated_ys.append(f(common_x))

        if not interpolated_ys:
            return None, None, None, None

        interpolated_ys = np.array(interpolated_ys)

        mean_y = np.mean(interpolated_ys, axis=0)
        std_y = np.std(interpolated_ys, axis=0)

        # Calculate +/- 1 std
        lower_y = mean_y - std_y
        upper_y = mean_y + std_y

        lower_y = np.clip(lower_y, 0.0, 1.0)
        upper_y = np.clip(upper_y, 0.0, 1.0)

        return common_x, mean_y, lower_y, upper_y

    def _reset_scores(self):
        self.ab_vs_a_prime_scores = []
        self.ab_vs_b_scores = []
        self.a_vs_a_prime_scores = []

        self.method_scores = defaultdict(
            lambda: {
                "a_hat_vs_a_prime": [],
                "a_hat_vs_a": [],
                "b_hat_vs_a_prime": [],
                "b_hat_vs_b": [],
            }
        )

        for m in self.score_method_names:
            self.score_method_scores[m]["bona_fide"] = []
            self.score_method_scores[m]["morph"] = []

    def _reset_morph_scores(self):
        self.ab_vs_a_prime_scores = []
        self.ab_vs_b_scores = []
        for m in self.method_names:
            self.method_scores[m]["b_hat_vs_a_prime"] = []
            self.method_scores[m]["b_hat_vs_b"] = []

        for m in self.score_method_names:
            self.score_method_scores[m]["morph"] = []

    def _compute_id_sim(self, x, y):
        x_feats = self.frs(self.face_cropper.crop(x))
        y_feats = self.frs(self.face_cropper.crop(y))
        batch_scores = F.cosine_similarity(x_feats, y_feats, dim=1).tolist()
        return batch_scores

    def _plot_det_curves(self, det_curves, bootstrap_data_map=None):
        """
        det_curves: dict[display_name] -> (macer_array, bscer_array)

        Returns:
            matplotlib.figure.Figure
        """
        if not det_curves:
            return None

        plt.rcParams.update(
            {
                "font.size": 18,
                "axes.labelsize": 18,
                "xtick.labelsize": 18,
                "ytick.labelsize": 18,
                "legend.fontsize": 16,
            }
        )

        fig, ax = plt.subplots(figsize=(8, 8))

        min_prob = 1e-4
        max_prob = 1.0

        # EER line
        xs_line = np.logspace(np.log10(min_prob), np.log10(max_prob), 500)
        ax.plot(xs_line, xs_line, linestyle="--", linewidth=1.5, color="k")

        markers = ["o", "s", "^", "D", "v", "p", "*", "X", "<", ">", "h", "H", "d", "P"]
        target_xs = [min_prob, 1e-3, 1e-2, 1e-1]

        for i, (label, (macer_vals, bscer_vals)) in enumerate(det_curves.items()):
            x = np.clip(np.array(macer_vals), min_prob, max_prob)
            y = np.clip(np.array(bscer_vals), min_prob, max_prob)

            color = self.curve_colors[i] if hasattr(self, "curve_colors") and i < len(self.curve_colors) else None
            if color in ["", "None", "none"]:
                color = None

            current_marker = markers[i % len(markers)]

            exact_marker_xs = []
            exact_marker_ys = []

            # Find the first index where the curve hits its absolute minimum BSCER
            min_bscer_val = np.min(y)
            min_y_indices = np.where(y == min_bscer_val)[0]
            min_bscer_idx = min_y_indices[np.argmin(x[min_y_indices])]
            min_bscer_x = x[min_bscer_idx]

            # Target Xs intersections
            target_xs = [min_prob, 1e-3, 1e-2, 1e-1, max_prob]

            for tx in target_xs:
                # Stop plotting target_xs once the curve bottoms out
                if tx > min_bscer_x:
                    continue

                valid_idx = np.where(x <= tx)[0]

                if len(valid_idx) > 0:
                    pt_x = tx
                    pt_y = y[valid_idx[-1]]
                else:
                    # Fallback
                    idx = np.argmin(np.abs(x - tx))
                    pt_x, pt_y = x[idx], y[idx]

                exact_marker_xs.append(pt_x)
                exact_marker_ys.append(pt_y)

            # Append the minimum BSCER point
            exact_marker_xs.append(min_bscer_x)
            exact_marker_ys.append(min_bscer_val)

            # EER intersection
            eer_x, eer_y = None, None
            for k in range(len(x) - 1):
                # Check intersection on the horizontal segment: y = y[k]
                x_min, x_max = min(x[k], x[k + 1]), max(x[k], x[k + 1])
                if x_min <= y[k] <= x_max:
                    eer_x, eer_y = y[k], y[k]
                    break
                # Check intersection on the vertical segment: x = x[k+1]
                y_min, y_max = min(y[k], y[k + 1]), max(y[k], y[k + 1])
                if y_min <= x[k + 1] <= y_max:
                    eer_x, eer_y = x[k + 1], x[k + 1]
                    break

            if eer_x is None:  # Fallback
                eer_idx = np.argmin(np.abs(x - y))
                eer_x, eer_y = x[eer_idx], y[eer_idx]

            exact_marker_xs.append(eer_x)
            exact_marker_ys.append(eer_y)

            unique_markers = list(set(zip(exact_marker_xs, exact_marker_ys)))
            if unique_markers:
                marker_xs, marker_ys = zip(*unique_markers)
            else:
                marker_xs, marker_ys = [], []

            # Plot the main curve without the label
            (line,) = ax.plot(
                x,
                y,
                linewidth=1.5,
                drawstyle="steps-post",
                color=color,
                clip_on=False,
            )

            # Plot the standalone markers
            ax.plot(
                marker_xs,
                marker_ys,
                linestyle="None",
                color=line.get_color(),
                marker=current_marker,
                markersize=8,
                markeredgecolor="black",
                markeredgewidth=0.5,
                clip_on=False,
                zorder=10,
            )

            # Create a dummy plot specifically for the legend
            ax.plot(
                [],
                [],
                linestyle="-",
                color=line.get_color(),
                linewidth=1.5,
                marker=current_marker,
                markersize=8,
                markeredgecolor="black",
                markeredgewidth=0.5,
                label=label,
            )

            # Check if this specific curve needs a bootstrap band
            if bootstrap_data_map and label in bootstrap_data_map:
                print(f"Generating bootstrap band for: {label} ...")
                m_scores, b_scores = bootstrap_data_map[label]

                bx, _, blower, bupper = self._get_bootstrapped_stats(m_scores, b_scores, n_bootstraps=1000)

                if bx is not None:
                    bx = np.clip(bx, min_prob, max_prob)
                    blower = np.clip(blower, min_prob, max_prob)
                    bupper = np.clip(bupper, min_prob, max_prob)

                    ax.fill_between(
                        bx,
                        blower,
                        bupper,
                        color=line.get_color(),
                        alpha=0.1,
                        step="post",
                    )

        ax.text(
            0.2,  # 0.3, # 0.001
            0.27,  # 0.375,  # 0.00125
            "EER line",
            rotation=45,
            fontsize=18,
            ha="left",
            va="bottom",
            color="k",
            zorder=11,
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(min_prob, max_prob)
        ax.set_ylim(min_prob, max_prob)

        def scientific_log_formatter(x, pos):
            if x == 1.0:
                return "$1$"

            exponent = int(np.log10(x))
            return f"$10^{{{exponent}}}$"

        formatter = FuncFormatter(scientific_log_formatter)
        ax.xaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_formatter(formatter)

        major_ticks = [1e-4, 1e-3, 1e-2, 1e-1, 1e0]
        ax.set_xticks(major_ticks)
        ax.set_yticks(major_ticks)
        ax.minorticks_on()
        ax.tick_params(axis="both", which="both", length=0, pad=10)
        ax.grid(which="major", linestyle="-", linewidth=1.1, alpha=0.9)
        ax.grid(which="minor", linestyle="--", linewidth=0.5, alpha=0.5)
        ax.set_xlabel("MACER")
        ax.set_ylabel("BSCER")
        leg = ax.legend(loc="best")  # "lower left" "upper right"
        leg.set_zorder(12)

        fig.tight_layout()
        return fig

    # Process one batch
    def compute_metrics(self, batch_data_dict):
        def safe_compute(key1, key2, target_list):
            if key1 in batch_data_dict and key2 in batch_data_dict:
                target_list.extend(self._compute_id_sim(batch_data_dict[key1], batch_data_dict[key2]))

        # Baseline
        safe_compute("a_img", "a_prime_img", self.a_vs_a_prime_scores)
        safe_compute("ab_img", "a_prime_img", self.ab_vs_a_prime_scores)
        safe_compute("ab_img", "b_img", self.ab_vs_b_scores)

        if not self.multi_method:
            # Single method mode
            name = self.method_names[0]
            if "a_hat_img" in batch_data_dict and "b_hat_img" in batch_data_dict:
                safe_compute("a_hat_img", "a_prime_img", self.method_scores[name]["a_hat_vs_a_prime"])
                safe_compute("a_hat_img", "a_img", self.method_scores[name]["a_hat_vs_a"])
                safe_compute("b_hat_img", "a_prime_img", self.method_scores[name]["b_hat_vs_a_prime"])
                safe_compute("b_hat_img", "b_img", self.method_scores[name]["b_hat_vs_b"])
            else:
                print("Warning: expected 'a_hat_img' and 'b_hat_img' in single-method mode.")
        else:
            # Multi-method mode
            for name in self.method_names:
                a_hat_key = f"a_hat_img_{name}"
                b_hat_key = f"b_hat_img_{name}"

                safe_compute(a_hat_key, "a_prime_img", self.method_scores[name]["a_hat_vs_a_prime"])
                safe_compute(a_hat_key, "a_img", self.method_scores[name]["a_hat_vs_a"])
                safe_compute(b_hat_key, "a_prime_img", self.method_scores[name]["b_hat_vs_a_prime"])
                safe_compute(b_hat_key, "b_img", self.method_scores[name]["b_hat_vs_b"])

        is_morph = "ab_img" in batch_data_dict
        is_bona_fide = "a_img" in batch_data_dict and not is_morph

        # Expect keys like "score_acida" in batch_data_dict.
        for name in self.score_method_names:
            key = f"score_{name}"
            if key in batch_data_dict:
                vals = batch_data_dict[key].detach().cpu().numpy().tolist()
                if is_bona_fide:
                    self.score_method_scores[name]["bona_fide"].extend(vals)
                elif is_morph:
                    self.score_method_scores[name]["morph"].extend(vals)

    def finalize_metrics(self, metrics, reset_all=True, return_det_fig=False):
        """
        Compute all selected metrics and return:
          full_report: str
          wass_val: float (single method) OR dict {method: float} (multi-method)
          hist_fig: matplotlib.figure.Figure
          det_fig: matplotlib.figure.Figure (optional, if return_det_fig=True and CER is requested)
        """
        hist_fig = self.plot_histograms()

        report_lines = []
        wass_val = None
        det_fig = None

        for metric in metrics:
            if metric == "wasserstein":
                text, wass_val = self.compute_wasserstein()
                report_lines.append(text)
            elif metric == "CER":
                if return_det_fig:
                    text, det_fig = self.compute_cer(plot_det=True)
                else:
                    text = self.compute_cer()
                report_lines.append(text)
            elif metric in self.metrics_func_map:
                result = self.metrics_func_map[metric]()
                report_lines.append(result)
            else:
                print(f"Warning: Unknown metric '{metric}'")

        full_report = "\n\n".join(report_lines)

        if reset_all:
            self._reset_scores()
        else:
            self._reset_morph_scores()

        if return_det_fig:
            return full_report, wass_val, hist_fig, det_fig
        else:
            return full_report, wass_val, hist_fig

    @staticmethod
    def _mean(x):
        return float(torch.mean(torch.tensor(x)).item()) if len(x) else float("nan")

    # Metrics
    def compute_dci(self):
        base = torch.mean(torch.tensor(self.ab_vs_a_prime_scores)).item() - self.frs_thresh
        lines = [f"  {'DCI ' + self.baseline:<80}: {base:.3f}"]
        for name in self.method_names:
            disp_name = self.method_display_map.get(name, name)
            val = torch.mean(torch.tensor(self.method_scores[name]["b_hat_vs_a_prime"])).item() - self.frs_thresh
            lines.append(f"  {'DCI ' + disp_name:<80}: {val:.3f}")
        return "\n".join(lines)

    def compute_dai(self):
        base = torch.mean(torch.tensor(self.ab_vs_b_scores)).item() - self.frs_thresh
        lines = [f"  {'DAI ' + self.baseline:<80}: {base:.3f}"]
        for name in self.method_names:
            disp_name = self.method_display_map.get(name, name)
            val = torch.mean(torch.tensor(self.method_scores[name]["b_hat_vs_b"])).item() - self.frs_thresh
            lines.append(f"  {'DAI ' + disp_name:<80}: {val:.3f}")
        return "\n".join(lines)

    def compute_dbi(self):
        base = torch.mean(torch.tensor(self.a_vs_a_prime_scores)).item() - self.frs_thresh
        lines = [f"  {'DBI ' + self.baseline:<80}: {base:.3f}"]
        for name in self.method_names:
            disp_name = self.method_display_map.get(name, name)
            val = torch.mean(torch.tensor(self.method_scores[name]["a_hat_vs_a"])).item() - self.frs_thresh
            lines.append(f"  {'DBI ' + disp_name:<80}: {val:.3f}")
        return "\n".join(lines)

    def compute_wasserstein(self):
        base = wasserstein_distance(self.a_vs_a_prime_scores, self.ab_vs_a_prime_scores)
        lines = [f"  {'Wasserstein ' + self.baseline:<80}: {base:.3f}"]

        vals = {}
        for name in self.method_names:
            disp_name = self.method_display_map.get(name, name)
            v = wasserstein_distance(
                self.method_scores[name]["a_hat_vs_a_prime"],
                self.method_scores[name]["b_hat_vs_a_prime"],
            )
            vals[name] = round(v, 4)
            lines.append(f"  {'Wasserstein ' + disp_name:<80}: {v:.3f}")

        if len(vals) == 1:
            return "\n".join(lines), next(iter(vals.values()))
        return "\n".join(lines), vals

    def compute_cer(self, plot_det=False):
        lines = []
        det_curves = {} if plot_det else None
        bootstrap_data_map = {}

        def get_metrics_from_scores(m_scores, b_scores):
            m_scores = np.array(m_scores)
            b_scores = np.array(b_scores)

            if len(m_scores) == 0 or len(b_scores) == 0:
                return float("nan"), float("nan"), float("nan"), float("nan"), [], []

            y_true = np.concatenate([np.zeros(len(m_scores)), np.ones(len(b_scores))])
            y_scores = np.concatenate([m_scores, b_scores])
            fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1, drop_intermediate=False)

            macer_vals = fpr
            bscer_vals = 1.0 - tpr

            diff = macer_vals - bscer_vals

            # Find where the curves cross (MACER - BSCER changes sign)
            crossings = np.where(np.diff(np.sign(diff)))[0]

            if len(crossings) == 0:
                eer_percent = bscer_vals[np.argmin(np.abs(diff))] * 100.0
            else:
                idx = crossings[0]
                # The two points straddling the EER line
                x1, y1 = macer_vals[idx], bscer_vals[idx]
                x2, y2 = macer_vals[idx + 1], bscer_vals[idx + 1]

                # If vertical step, EER is the X coordinate
                if x1 == x2:
                    eer_percent = x1 * 100.0
                # If horizontal step, EER is the Y coordinate
                elif y1 == y2:
                    eer_percent = y1 * 100.0
                else:
                    # intersection of line segment with y = x
                    m = (y2 - y1) / (x2 - x1)
                    eer_val = (y1 - m * x1) / (1.0 - m)
                    eer_percent = eer_val * 100.0

            def get_min_bscer(target_macer):
                valid_mask = macer_vals <= target_macer
                if np.any(valid_mask):
                    return np.min(bscer_vals[valid_mask]) * 100.0
                return float("nan")

            b_01 = get_min_bscer(0.10)
            b_005 = get_min_bscer(0.05)
            b_001 = get_min_bscer(0.01)

            return eer_percent, b_01, b_005, b_001, macer_vals, bscer_vals

        # Baseline
        eer, b10, b05, b01, m_v, b_v = get_metrics_from_scores(self.ab_vs_a_prime_scores, self.a_vs_a_prime_scores)
        lines += [
            f"  {'D-EER ' + self.baseline:<80}: {eer:.3f}%",
            f"  {'B_0.1 ' + self.baseline:<80}: {b10:.3f}%",
            f"  {'B_0.05 ' + self.baseline:<80}: {b05:.3f}%",
            f"  {'B_0.01 ' + self.baseline:<80}: {b01:.3f}%",
        ]
        if plot_det:
            det_curves[self.baseline] = (m_v, b_v)

        # Score-based methods
        for name in self.score_method_names:
            disp_name = self.score_method_display_map.get(name, name)
            eer, b10, b05, b01, m_v, b_v = get_metrics_from_scores(
                self.score_method_scores[name]["morph"], self.score_method_scores[name]["bona_fide"]
            )
            if len(m_v) == 0:
                continue
            lines += [
                f"  {'D-EER ' + disp_name:<80}: {eer:.3f}%",
                f"  {'B_0.1 ' + disp_name:<80}: {b10:.3f}%",
                f"  {'B_0.05 ' + disp_name:<80}: {b05:.3f}%",
                f"  {'B_0.01 ' + disp_name:<80}: {b01:.3f}%",
            ]
            if plot_det:
                det_curves[disp_name] = (m_v, b_v)

        # Demorphing methods
        for name in self.method_names:
            disp_name = self.method_display_map.get(name, name)
            eer, b10, b05, b01, m_v, b_v = get_metrics_from_scores(
                self.method_scores[name]["b_hat_vs_a_prime"], self.method_scores[name]["a_hat_vs_a_prime"]
            )
            lines += [
                f"  {'D-EER ' + disp_name:<80}: {eer:.3f}%",
                f"  {'B_0.1 ' + disp_name:<80}: {b10:.3f}%",
                f"  {'B_0.05 ' + disp_name:<80}: {b05:.3f}%",
                f"  {'B_0.01 ' + disp_name:<80}: {b01:.3f}%",
            ]
            if plot_det:
                det_curves[disp_name] = (m_v, b_v)
                if self.bootstrap_method_name and name == self.bootstrap_method_name:
                    bootstrap_data_map[disp_name] = (
                        self.method_scores[name]["b_hat_vs_a_prime"],
                        self.method_scores[name]["a_hat_vs_a_prime"],
                    )

        if plot_det:
            # Pass the clean arrays to the det curve function
            det_fig = self._plot_det_curves(det_curves, bootstrap_data_map)
            return "\n".join(lines), det_fig

        return "\n".join(lines)

    def compute_demorphing_accuracy(self):
        success = sum(
            (ab_vs_b >= self.frs_thresh and ab_vs_a_prime < self.frs_thresh)
            for ab_vs_b, ab_vs_a_prime in zip(self.ab_vs_b_scores, self.ab_vs_a_prime_scores)
        )
        base_acc = (success / max(len(self.ab_vs_b_scores), 1)) * 100
        lines = [f"  {'Demorphing Accuracy ' + self.baseline:<80}: {base_acc:.3f}"]

        for name in self.method_names:
            disp_name = self.method_display_map.get(name, name)
            success = sum(
                (b_hat_vs_b >= self.frs_thresh and b_hat_vs_a_prime < self.frs_thresh)
                for b_hat_vs_b, b_hat_vs_a_prime in zip(
                    self.method_scores[name]["b_hat_vs_b"], self.method_scores[name]["b_hat_vs_a_prime"]
                )
            )
            acc = (success / max(len(self.method_scores[name]["b_hat_vs_b"]), 1)) * 100
            lines.append(f"  {'Demorphing Accuracy ' + disp_name:<80}: {acc:.3f}")
        return "\n".join(lines)

    def plot_histograms(self):
        plt.rcParams.update(
            {
                "font.size": 26,
                "axes.labelsize": 26,
                "xtick.labelsize": 26,
                "ytick.labelsize": 26,
                "legend.fontsize": 26,
            }
        )
        n_rows = 1 + len(self.method_names)
        fig, axs = plt.subplots(n_rows, 1, figsize=(10, 4 * n_rows), sharex=True)
        if n_rows == 1:
            axs = [axs]

        def plot_kde(ax, data, color, label, fill_alpha=0.25, bw=0.1):
            data = np.array(data)
            if len(data) == 0:
                return
            kde = gaussian_kde(data, bw_method=bw)
            xs = np.linspace(-0.4, 1.0, 400)
            ys = kde(xs)
            ys[ys < 1e-3 * ys.max()] = 0
            mask = ys > 0
            ax.plot(xs[mask], ys[mask], color=color, linewidth=2.5, label=label)
            ax.fill_between(xs[mask], ys[mask], color=color, alpha=fill_alpha)

        # No demorphing baseline
        ax0 = axs[0]
        ax0.axvline(x=self.frs_thresh, color="r", linestyle="--")  # , label="Decision\nThreshold")

        plot_kde(ax0, self.a_vs_a_prime_scores, "tab:green", "$D_B$")
        plot_kde(ax0, self.ab_vs_b_scores, "tab:blue", "$D_D$")
        plot_kde(ax0, self.ab_vs_a_prime_scores, "tab:purple", "$D_M$")

        ax0.legend(loc="upper left", handlelength=1.0)
        ax0.set_title(self.baseline, fontsize=28)
        ax0.set_ylabel("Density", fontsize=26)

        # Demorphing methods
        for i, name in enumerate(self.method_names, start=1):
            disp_name = self.method_display_map.get(name, name)
            ax = axs[i]
            ax.axvline(x=self.frs_thresh, color="r", linestyle="--")  # , label="Decision\nThreshold")

            plot_kde(ax, self.method_scores[name]["a_hat_vs_a_prime"], "tab:green", "$D_B$")
            plot_kde(ax, self.method_scores[name]["b_hat_vs_b"], "tab:blue", "$D_D$")
            plot_kde(ax, self.method_scores[name]["b_hat_vs_a_prime"], "tab:purple", "$D_M$")

            # ax.legend(loc="upper left", handlelength=1.0)
            ax.set_title(disp_name, fontsize=28)
            ax.set_ylabel("Density", fontsize=26)

        for ax in axs:
            ax.set_xlim(-0.4, 1)
            ax.set_ylim(bottom=0)
            ax.xaxis.set_tick_params(which="both", labelbottom=True)
        axs[-1].set_xlabel("Identity Similarity Score", fontsize=24)
        # plt.tight_layout(pad=1.5)
        plt.subplots_adjust(left=0.25, right=0.95, top=0.95, bottom=0.08, hspace=0.5)
        return fig
