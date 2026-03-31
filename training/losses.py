"""
This module defines loss functions and a configurable management system for demorphing training.
Currently it supports several loss functions.

LossSpec classes (MethodLossSpec, DiscLossSpec) encapsulate the configuration for individual loss terms,
defining coefficients, required input keys (from the config file), and operational modes (e.g., 'morph' vs 'bona_fide').

The LossBuilder class orchestrates the instantiation and computation of losses based on configuration dictionaries.
It manages loss instances to avoid redundancy, filters losses by mode during calculation,
and aggregates weighted total losses for both the demorphing model and discriminator.
"""

import torch
import torch.nn.functional as F
from torch import nn
import lpips
import inspect
from pytorch_msssim import SSIM, MS_SSIM
from utils.class_registry import ClassRegistry
from utils.crop_faces import FaceCropper
from utils.common_utils import normalize_0_to_1
from models.face_recognition.arcface.model import ArcFace
from models.face_recognition.curricularface.model import CurricularFace
from models.face_recognition.adaface.model import AdaFace

method_losses = ClassRegistry()
disc_losses = ClassRegistry()


class MethodLossSpec:
    """Encapsulates configuration for a specific method loss term."""

    def __init__(self, name, loss_type, loss_ref, coef, input_keys, mode=None):
        """
        Args:
            name (str): Unique identifier name for the loss term.
            loss_type (str): Type of the loss (e.g., "l1", "id") defined by ClassRegistry.
            loss_ref (callable | nn.Module): Reference to the loss object.
            coef (float): Weighting coefficient for this loss term.
            input_keys (list[str]): List of keys to extract from batch data for this loss.
            mode (str, optional): Operational mode filter ('morph' or 'bona_fide').
                If None, applies to all modes.
        """
        if mode is not None:
            assert mode in [
                "morph",
                "bona_fide",
            ], f"Loss '{name}' has invalid mode parameter: '{mode}'. Must be either 'morph' or 'bona_fide'."
        self.name = name
        self.loss_type = loss_type
        self.loss_ref = loss_ref  # reference to shared instance
        self.coef = coef
        self.input_keys = input_keys
        self.mode = mode

    def compute(self, batch_data_dict):
        inputs = [batch_data_dict[k] for k in self.input_keys]
        val = self.loss_ref(*inputs)
        return self.coef * val, {self.name: float(val.detach().item())}


class DiscLossSpec:
    """Encapsulates configuration for a specific discriminator loss term."""

    def __init__(self, name, loss_type, loss_ref, coef, input_keys, mode=None):
        """
        Args:
            name (str): Unique identifier name for the loss term.
            loss_type (str): Type of the loss (e.g., "disc_adv", "r1") defined by ClassRegistry.
            loss_ref (callable | nn.Module): Reference to the loss object.
            coef (float): Weighting coefficient for this loss term.
            input_keys (list[str]): List of keys to extract from batch data for this loss.
            mode (str, optional): Operational mode filter ('morph' or 'bona_fide').
                If None, applies to all modes.
        """
        if mode is not None:
            assert mode in [
                "morph",
                "bona_fide",
            ], f"Loss '{name}' has invalid mode parameter: '{mode}'. Must be either 'morph' or 'bona_fide'."
        self.name = name
        self.loss_type = loss_type
        self.loss_ref = loss_ref
        self.coef = coef
        self.input_keys = input_keys
        self.mode = mode

    def compute(self, disc, batch_data_dict):
        inputs = [batch_data_dict[k] for k in self.input_keys]
        val = self.loss_ref(disc, *inputs)
        return self.coef * val, {self.name: float(val.detach().item())}


class LossBuilder:
    """Orchestrates instantiation and computation of losses based on config file."""

    def __init__(self, method_losses_cfg, disc_losses_cfg, device):
        """
        Args:
            method_losses_cfg (DictConfig): OmegaConf config object containing a 'losses'
                key with a list of method loss definitions.
            disc_losses_cfg (DictConfig): OmegaConf config object containing a 'losses'
                key with a list of discriminator loss definitions.
            device (str): Device to load loss models onto (e.g., 'cuda').
        """
        self.device = device
        method_losses_cfg = method_losses_cfg.losses
        disc_losses_cfg = disc_losses_cfg.losses

        self.method_loss_instances = {}  # (type, frozenset(kwargs.items())) -> module
        self.method_loss_specs = []
        for loss_cfg in method_losses_cfg:
            coef = loss_cfg["coef"]
            if coef <= 0:
                continue

            loss_type = loss_cfg["type"]
            extra_kwargs = {
                k: v for k, v in loss_cfg.items() if k not in ("name", "type", "coef", "input_keys", "mode")
            }
            key = (loss_type, frozenset(extra_kwargs.items()))

            if key not in self.method_loss_instances:
                loss_cls = method_losses[loss_type]
                sig = inspect.signature(loss_cls.__init__)
                if "device" in sig.parameters and "device" not in extra_kwargs:
                    extra_kwargs["device"] = self.device
                self.method_loss_instances[key] = loss_cls(**extra_kwargs)

            spec = MethodLossSpec(
                name=loss_cfg["name"],
                loss_type=loss_type,
                loss_ref=self.method_loss_instances[key],
                coef=coef,
                input_keys=loss_cfg.get("input_keys"),
                mode=loss_cfg.get("mode", None),
            )
            self.method_loss_specs.append(spec)

        self.disc_loss_instances = {}  # (type, frozenset(kwargs.items())) -> module
        self.disc_loss_specs = []
        for loss_cfg in disc_losses_cfg:
            coef = loss_cfg["coef"]
            if coef <= 0:
                continue

            loss_type = loss_cfg["type"]
            extra_kwargs = {
                k: v for k, v in loss_cfg.items() if k not in ("name", "type", "coef", "input_keys", "mode")
            }
            key = (loss_type, frozenset(extra_kwargs.items()))

            if key not in self.disc_loss_instances:
                loss_cls = disc_losses[loss_type]
                sig = inspect.signature(loss_cls.__init__)
                if "device" in sig.parameters and "device" not in extra_kwargs:
                    extra_kwargs["device"] = self.device
                self.disc_loss_instances[key] = loss_cls(**extra_kwargs)

            spec = DiscLossSpec(
                name=loss_cfg["name"],
                loss_type=loss_type,
                loss_ref=self.disc_loss_instances[key],
                coef=coef,
                input_keys=loss_cfg.get("input_keys"),
                mode=loss_cfg.get("mode", None),
            )
            self.disc_loss_specs.append(spec)

        # Collect all required input keys across method and disc losses
        self.required_input_keys = set()

        for spec in self.method_loss_specs + self.disc_loss_specs:
            self.required_input_keys.update(spec.input_keys)

    def method_loss(self, batch_data_dict, mode=None):
        if mode is not None:
            assert mode in [
                "morph",
                "bona_fide",
            ], f"Invalid mode parameter: '{mode}'. Must be either 'morph' or 'bona_fide'."

        total_loss = None
        loss_dict = {}

        for spec in self.method_loss_specs:
            if spec.loss_type == "method_adv" and not batch_data_dict["use_adv_loss"]:
                continue

            if mode is not None and spec.mode != mode:  # or (mode is None and spec.mode is not None):
                continue

            val, log = spec.compute(batch_data_dict)

            total_loss = val if total_loss is None else total_loss + val
            loss_dict.update(log)

        if total_loss is None:
            total_loss = torch.tensor(0.0, device=self.device)

        return total_loss, loss_dict

    def disc_loss(self, disc, batch_data_dict, mode=None):
        if mode is not None:
            assert mode in [
                "morph",
                "bona_fide",
            ], f"Invalid mode parameter: '{mode}'. Must be either 'morph' or 'bona_fide'."

        total_loss = None
        loss_dict = {}

        for spec in self.disc_loss_specs:
            if mode is not None and spec.mode != mode:  # or (mode is None and spec.mode is not None):
                continue

            val, log = spec.compute(disc, batch_data_dict)
            total_loss = val if total_loss is None else total_loss + val
            loss_dict.update(log)

        if total_loss is None:
            total_loss = torch.tensor(0.0, device=self.device)

        return total_loss, loss_dict


@method_losses.add_to_registry(name="l1")
class L1Loss(nn.L1Loss):
    pass


@method_losses.add_to_registry(name="l2")
class L2Loss(nn.MSELoss):
    pass


# NOTE: inputs normalized to [-1,1]
# based on https://ieeexplore.ieee.org/document/8578166
@method_losses.add_to_registry(name="lpips")
class LPIPSLoss(nn.Module):
    def __init__(self, device, net="vgg"):
        super().__init__()
        lpips_model = lpips.LPIPS(net=net)
        self.device = device
        self.lpips = lpips_model.to(self.device).eval()

        for p in self.lpips.parameters():
            p.requires_grad = False

    def forward(self, x, y):
        with torch.autocast(device_type=self.device):
            return self.lpips.forward(x, y).squeeze().mean()


# NOTE: inputs normalized to [-1,1]
@method_losses.add_to_registry(name="lpips_scale")
class LPIPSScaleLoss(nn.Module):
    def __init__(self, device, net="vgg"):
        super().__init__()
        self.loss_fn = LPIPSLoss(device=device, net=net)

    def forward(self, x, y):
        out = 0
        for res in [256, 128, 64]:
            x_scale = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
            y_scale = F.interpolate(y, size=(res, res), mode="bilinear", align_corners=False)
            out += self.loss_fn.forward(x_scale, y_scale).mean()
        return out


# NOTE: inputs normalized to [-1,1]
@method_losses.add_to_registry(name="id")
class IDLoss(nn.Module):
    def __init__(
        self,
        device,
        frs_model="arcface",
        crop_type="mtcnn_aligned_crop",
        batch_average=True,
        inverse_id=False,
        margin=0.0,
    ):
        super().__init__()

        frs_options = {"arcface": ArcFace, "curricularface": CurricularFace, "adaface": AdaFace}
        frs_model = frs_model.lower()
        assert frs_model in frs_options.keys(), f"FRS model '{frs_model}' is not implemented!"

        self.device = device

        self.crop_type = crop_type

        self.cosine_loss = nn.CosineEmbeddingLoss(margin=margin, reduction="mean" if batch_average else "none")
        # Use 1 to maximize similarity. -1 would maximize dissimilarity.
        self.register_buffer(
            "target", torch.tensor([1 if not inverse_id else -1], dtype=torch.float32, device=self.device)
        )

        self.frs = frs_options[frs_model](device=self.device)

        if self.crop_type is not None:
            self.cropper = FaceCropper(device=self.device, crop_type=crop_type)

    def forward(self, x, y):
        with torch.autocast(device_type=self.device):
            if self.crop_type is not None:
                # Crop faces for FRS
                x = self.cropper.crop(x)
                y = self.cropper.crop(y)

            # Calculate embeddings
            x = self.frs(x, enable_grad=True)
            y = self.frs(y, enable_grad=True)

            return self.cosine_loss(x, y, self.target)


# NOTE: inputs normalized to [-1,1]
@method_losses.add_to_registry(name="id_inv")
class IDInvLoss(IDLoss):
    def __init__(self, device, **kwargs):
        super().__init__(device, inverse_id=True, **kwargs)


# NOTE: inputs normalized to [-1,1]
@method_losses.add_to_registry(name="psnr")
class PSNRLoss(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.mse = nn.MSELoss()
        self.eps = eps

    def forward(self, x, y):
        x = normalize_0_to_1(x)
        y = normalize_0_to_1(y)
        mse_loss = self.mse(x, y)
        # 1.0 is max value of a pixel
        psnr = 10 * torch.log10(1.0**2 / (mse_loss + self.eps))
        return -psnr


# NOTE: inputs normalized to [-1,1]
@method_losses.add_to_registry(name="ssim")
class SSIMLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ssim_module = SSIM(data_range=1, size_average=True, channel=3)

    def forward(self, x, y):
        x = normalize_0_to_1(x)
        y = normalize_0_to_1(y)
        return 1 - self.ssim_module(x, y)


# NOTE: inputs normalized to [-1,1]
@method_losses.add_to_registry(name="ms-ssim")
class MS_SSIMLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ms_ssim_module = MS_SSIM(data_range=1, size_average=True, channel=3)

    def forward(self, x, y):
        x = normalize_0_to_1(x)
        y = normalize_0_to_1(y)
        return 1 - self.ms_ssim_module(x, y)


@method_losses.add_to_registry(name="method_adv")
class MethodAdvLoss:
    def __call__(self, fake_preds):
        loss_G_adv = F.softplus(-fake_preds).mean()
        return loss_G_adv


@disc_losses.add_to_registry(name="disc_adv")
class DiscAdvLoss:
    def __init__(self):
        pass

    def __call__(self, disc, real_images, fake_images):
        real_images = real_images.detach()
        fake_images = fake_images.detach()

        fake_preds = disc(fake_images, None)
        real_preds = disc(real_images, None)

        return self.d_logistic_loss(real_preds, fake_preds)

    def d_logistic_loss(self, real_preds, fake_preds):
        real_loss = F.softplus(-real_preds)
        fake_loss = F.softplus(fake_preds)
        return (real_loss.mean() + fake_loss.mean()) / 2


@disc_losses.add_to_registry(name="r1")
class R1Loss:
    def __init__(self, device, hyper_d_reg_every=16):
        self.device = device
        self.hyper_d_reg_every = hyper_d_reg_every

    def __call__(self, disc, real_images, step):
        if step is None:  # do not use r1 during validation
            return torch.tensor([0.0], requires_grad=False, device=self.device)

        if step % self.hyper_d_reg_every != 0:  # use r1 only once per 'hyper_d_reg_every' steps
            return torch.tensor([0.0], requires_grad=True, device=self.device)

        real_images.requires_grad = True
        real_preds = disc(real_images, None)
        real_preds = real_preds.view(real_images.size(0), -1)
        real_preds = real_preds.mean(dim=1).unsqueeze(1)
        r1_loss = self.d_r1_loss(real_preds, real_images)

        return r1_loss * self.hyper_d_reg_every / 2

    def d_r1_loss(self, real_pred, real_img):
        (grad_real,) = torch.autograd.grad(outputs=real_pred.sum(), inputs=real_img, create_graph=True)
        grad_penalty = grad_real.pow(2).reshape(grad_real.shape[0], -1).sum(1).mean()

        return grad_penalty


@method_losses.add_to_registry(name="feat_rec")
class FeatReconLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.MSELoss()

    def forward(self, x_feats, y_feats):
        return self.loss_fn(x_feats, y_feats).mean()
