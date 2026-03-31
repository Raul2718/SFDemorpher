import sys
import pickle
import torch
import torch.nn.functional as F
from torch import nn
from models.psp.encoders import psp_encoders
from models.psp.stylegan2.model import Generator
from models.stylegan2_ada import Discriminator
from utils.class_registry import ClassRegistry
from utils.common_utils import get_keys, toggle_grad
from configs.paths import DefaultPaths
from argparse import Namespace
import numpy as np
import random
import models.demorphers.demorphers as demorphers


sys.path.append("./utils")
methods_registry = ClassRegistry()


@methods_registry.add_to_registry("sfdemorpher", stop_args=("self", "device", "checkpoint_path"))
class SFDemorpher(nn.Module):
    def __init__(self, device="cuda:0", checkpoint_path=None, no_disc=False):
        super().__init__()
        self.opts = {"device": device, "checkpoint_path": checkpoint_path, "stylegan_size": 1024}
        self.opts.update(DefaultPaths)
        self.opts = Namespace(**self.opts)
        self.no_disc = no_disc

        self.device = device
        self.encoder = psp_encoders.Inverter(opts=self.opts, n_styles=18)
        self.decoder = Generator(self.opts.stylegan_size, 512, 8)
        self.demorpher = demorphers.Demorpher(opts=self.opts)

        self.latent_avg = None
        if not self.no_disc:
            self.load_disc()

        self.load_weights()

    def train(self, mode=True):
        super().train(mode)

        # Always keep frozen parts in eval mode
        self.encoder.eval()
        self.decoder.eval()

        if not self.no_disc:
            self.discriminator.eval()

        return self

    def load_disc(self):
        print("Loading default Discriminator from ", self.opts.stylegan_weights_pkl)
        # We used the hyperinverter discriminator since it has a cars checkpoint
        with open(self.opts.stylegan_weights_pkl, "rb") as f:
            ckpt = pickle.load(f)

        D_original = ckpt["D"]
        D_original = D_original.float()

        self.discriminator = Discriminator(**D_original.init_kwargs)
        self.discriminator.load_state_dict(D_original.state_dict())
        self.discriminator.to(self.device).eval()
        toggle_grad(self.discriminator, False)

    def load_weights(self):
        if self.opts.checkpoint_path != "":
            print(f"Loading from checkpoint: {self.opts.checkpoint_path}")
            ckpt = torch.load(self.opts.checkpoint_path, map_location="cpu", weights_only=False)

            # Restoring RNG states
            np.random.set_state(ckpt["numpy_rng_state"])
            random.setstate(ckpt["random_rng_state"])
            torch.set_rng_state(ckpt["torch_rng_state"])
            if torch.cuda.is_available() and "cuda_rng_state_all" in ckpt and ckpt["cuda_rng_state_all"] is not None:
                torch.cuda.set_rng_state_all(ckpt["cuda_rng_state_all"])

            # Load demorpher
            self.change_input_layer()
            self.demorpher.load_state_dict(get_keys(ckpt, "demorpher"), strict=True)
            self.demorpher.to(self.device)

            # Load discriminator if available
            if not self.no_disc:
                unique_keys = set(key.split(".")[0] for key in ckpt["state_dict"].keys())
                if "discriminator" in unique_keys:
                    self.discriminator.load_state_dict(get_keys(ckpt, "discriminator"), strict=True)
                    self.discriminator.to(self.device).eval()
                    toggle_grad(self.discriminator, False)
                else:
                    print("Can not find Discriminator weights in checkpoint, leave default weights.")
        else:
            print("Loading demorpher from default encoder", self.opts.sfe_encoder_weights)
            ckpt = torch.load(self.opts.sfe_encoder_weights, map_location="cpu")
            self.demorpher.image_demorpher_module.load_state_dict(get_keys(ckpt, "encoder"), strict=True)
            self.demorpher.feature_fuser.load_state_dict(get_keys(ckpt, "encoder.fuser"))
            self.demorpher.to(self.device)
            self.change_input_layer()

        print("Loading decoder from", self.opts.stylegan_weights)
        ckpt = torch.load(self.opts.stylegan_weights, map_location="cpu")
        self.decoder.load_state_dict(ckpt["g_ema"], strict=False)
        self.decoder.to(self.device).eval()
        toggle_grad(self.decoder, False)  # Disabled since not trained
        self.latent_avg = ckpt["latent_avg"].to(self.device)
        self.latent_avg.requires_grad_(False)  # Disabled since not trained

        print("Loading encoder from", self.opts.sfe_encoder_weights)
        ckpt = torch.load(self.opts.sfe_encoder_weights, map_location="cpu")
        self.encoder.load_state_dict(get_keys(ckpt, "encoder"), strict=True)
        self.encoder.to(self.device).eval()
        toggle_grad(self.encoder, False)  # Disabled since not trained

    def change_input_layer(self, duplicate=True):
        print("Changing IDM input layer to have 6 channels")

        old_conv = self.demorpher.image_demorpher_module.fs_backbone.conv[0]
        new_conv = nn.Conv2d(
            in_channels=6,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight[:, :3, :, :] = old_conv.weight
            if duplicate:
                new_conv.weight[:, 3:, :, :] = old_conv.weight.clone()
            else:
                nn.init.kaiming_normal_(new_conv.weight[:, 3:, :, :], mode="fan_out", nonlinearity="relu")
        self.demorpher.image_demorpher_module.fs_backbone.conv[0] = new_conv

    def sfe_encode(self, img):
        if img.shape[-2:] != (256, 256):
            img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=True)
        img = img.clamp(-1, 1)

        w, predicted_feat = self.encoder.fs_backbone(img)
        w = w + self.latent_avg

        _, w_feats = self.decoder(
            [w],
            input_is_latent=True,
            return_features=True,
            is_stylespace=False,
            randomize_noise=False,
            early_stop=64,
        )

        w_feat = w_feats[9]  # bs x 512 x 64 x 64
        fused_feat = self.encoder.fuser(torch.cat([predicted_feat, w_feat], dim=1))

        return w, fused_feat

    def forward(self, doc, ref, return_latents=False):
        if isinstance(doc, tuple):
            doc_img, _, doc_fused_feat = doc
        else:
            doc_img = doc

        if isinstance(ref, tuple):
            ref_img, _, ref_fused_feat = ref
        else:
            ref_img = ref

        if doc_img.shape[-2:] != (256, 256):
            doc_img = F.interpolate(doc_img, size=(256, 256), mode="bilinear", align_corners=True)
        doc_img = doc_img.clamp(-1, 1)

        if ref_img.shape[-2:] != (256, 256):
            ref_img = F.interpolate(ref_img, size=(256, 256), mode="bilinear", align_corners=True)
        ref_img = ref_img.clamp(-1, 1)

        if not isinstance(doc, tuple):
            _, doc_fused_feat = self.sfe_encode(doc_img)

        if not isinstance(doc, tuple):
            _, ref_fused_feat = self.sfe_encode(ref_img)

        idm_demorph_w, idm_demorph_predicted_feat = self.demorpher.image_demorpher_module.fs_backbone(
            torch.cat([doc_img, ref_img], dim=1)
        )
        idm_demorph_w = idm_demorph_w + self.latent_avg

        _, idm_demorph_w_feats = self.decoder(
            [idm_demorph_w],
            input_is_latent=True,
            return_features=True,
            is_stylespace=False,
            randomize_noise=False,
            early_stop=64,
        )

        idm_demorph_w_feat = idm_demorph_w_feats[9]  # bs x 512 x 64 x 64
        idm_demorph_feat = self.demorpher.image_demorpher_module.fuser(
            torch.cat([idm_demorph_predicted_feat, idm_demorph_w_feat], dim=1)
        )

        fdm_demorph_feat = self.demorpher.feature_demorpher_module(torch.cat([doc_fused_feat, ref_fused_feat], dim=1))

        demorph_w = idm_demorph_w
        demorph_feat = self.demorpher.feature_fuser(torch.cat([idm_demorph_feat, fdm_demorph_feat], dim=1))

        demorph_feats = [None] * 9 + [demorph_feat] + [None] * (17 - 9)

        demorph_img, _ = self.decoder(
            [demorph_w],
            input_is_latent=True,
            return_features=False,
            new_features=demorph_feats,
            feature_scale=1.0,
            is_stylespace=False,
            randomize_noise=False,
        )

        if return_latents:
            return demorph_img, demorph_w, demorph_feat
        return demorph_img


# NOTE: This class corresponds to SFDemorpher without FDM module
@methods_registry.add_to_registry("sfdemorpher_idm", stop_args=("self", "device", "checkpoint_path"))
class SFDemorpher_IDM(nn.Module):
    def __init__(self, device="cuda:0", checkpoint_path=None, no_disc=False):
        super().__init__()
        self.opts = {"device": device, "checkpoint_path": checkpoint_path, "stylegan_size": 1024}
        self.opts.update(DefaultPaths)
        self.opts = Namespace(**self.opts)
        self.no_disc = no_disc

        self.device = device
        self.encoder = psp_encoders.Inverter(opts=self.opts, n_styles=18)
        self.decoder = Generator(self.opts.stylegan_size, 512, 8)
        self.demorpher = demorphers.Demorpher_IDM(opts=self.opts)

        self.latent_avg = None
        if not self.no_disc:
            self.load_disc()

        self.load_weights()

    def train(self, mode=True):
        super().train(mode)

        # Always keep frozen parts in eval mode
        self.encoder.eval()
        self.decoder.eval()

        if not self.no_disc:
            self.discriminator.eval()

        return self

    def load_disc(self):
        print("Loading default Discriminator from ", self.opts.stylegan_weights_pkl)
        # We used the hyperinverter discriminator since it has a cars checkpoint
        with open(self.opts.stylegan_weights_pkl, "rb") as f:
            ckpt = pickle.load(f)

        D_original = ckpt["D"]
        D_original = D_original.float()

        self.discriminator = Discriminator(**D_original.init_kwargs)
        self.discriminator.load_state_dict(D_original.state_dict())
        self.discriminator.to(self.device).eval()
        toggle_grad(self.discriminator, False)

    def load_weights(self):
        if self.opts.checkpoint_path != "":
            print(f"Loading from checkpoint: {self.opts.checkpoint_path}")
            ckpt = torch.load(self.opts.checkpoint_path, map_location="cpu", weights_only=False)

            # Restoring RNG states
            np.random.set_state(ckpt["numpy_rng_state"])
            random.setstate(ckpt["random_rng_state"])
            torch.set_rng_state(ckpt["torch_rng_state"])
            if torch.cuda.is_available() and "cuda_rng_state_all" in ckpt and ckpt["cuda_rng_state_all"] is not None:
                torch.cuda.set_rng_state_all(ckpt["cuda_rng_state_all"])

            # Load demorpher
            self.change_input_layer()
            self.demorpher.load_state_dict(get_keys(ckpt, "demorpher"), strict=True)
            self.demorpher.to(self.device)

            # Load discriminator if available
            if not self.no_disc:
                unique_keys = set(key.split(".")[0] for key in ckpt["state_dict"].keys())
                if "discriminator" in unique_keys:
                    self.discriminator.load_state_dict(get_keys(ckpt, "discriminator"), strict=True)
                    self.discriminator.to(self.device).eval()
                    toggle_grad(self.discriminator, False)
                else:
                    print("Can not find Discriminator weights in checkpoint, leave default weights.")
        else:
            print("Loading demorpher from default encoder", self.opts.sfe_encoder_weights)
            ckpt = torch.load(self.opts.sfe_encoder_weights, map_location="cpu")
            self.demorpher.image_demorpher_module.load_state_dict(get_keys(ckpt, "encoder"), strict=True)
            self.demorpher.to(self.device)
            self.change_input_layer()

        print("Loading decoder from", self.opts.stylegan_weights)
        ckpt = torch.load(self.opts.stylegan_weights, map_location="cpu")
        self.decoder.load_state_dict(ckpt["g_ema"], strict=False)
        self.decoder.to(self.device).eval()
        toggle_grad(self.decoder, False)  # Disabled since not trained
        self.latent_avg = ckpt["latent_avg"].to(self.device)
        self.latent_avg.requires_grad_(False)  # Disabled since not trained

        print("Loading encoder from", self.opts.sfe_encoder_weights)
        ckpt = torch.load(self.opts.sfe_encoder_weights, map_location="cpu")
        self.encoder.load_state_dict(get_keys(ckpt, "encoder"), strict=True)
        self.encoder.to(self.device).eval()
        toggle_grad(self.encoder, False)  # Disabled since not trained

    def change_input_layer(self, duplicate=True):
        print("Changing IDM input layer to have 6 channels")

        old_conv = self.demorpher.image_demorpher_module.fs_backbone.conv[0]
        new_conv = nn.Conv2d(
            in_channels=6,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight[:, :3, :, :] = old_conv.weight
            if duplicate:
                new_conv.weight[:, 3:, :, :] = old_conv.weight.clone()
            else:
                nn.init.kaiming_normal_(new_conv.weight[:, 3:, :, :], mode="fan_out", nonlinearity="relu")
        self.demorpher.image_demorpher_module.fs_backbone.conv[0] = new_conv

    def sfe_encode(self, img):
        if img.shape[-2:] != (256, 256):
            img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=True)
        img = img.clamp(-1, 1)

        w, predicted_feat = self.encoder.fs_backbone(img)
        w = w + self.latent_avg

        _, w_feats = self.decoder(
            [w],
            input_is_latent=True,
            return_features=True,
            is_stylespace=False,
            randomize_noise=False,
            early_stop=64,
        )

        w_feat = w_feats[9]  # bs x 512 x 64 x 64
        fused_feat = self.encoder.fuser(torch.cat([predicted_feat, w_feat], dim=1))

        return w, fused_feat

    def forward(self, doc_img, ref_img, return_latents=False):
        if doc_img.shape[-2:] != (256, 256):
            doc_img = F.interpolate(doc_img, size=(256, 256), mode="bilinear", align_corners=True)
        doc_img = doc_img.clamp(-1, 1)

        if ref_img.shape[-2:] != (256, 256):
            ref_img = F.interpolate(ref_img, size=(256, 256), mode="bilinear", align_corners=True)
        ref_img = ref_img.clamp(-1, 1)

        demorph_w, demorph_predicted_feat = self.demorpher.image_demorpher_module.fs_backbone(
            torch.cat([doc_img, ref_img], dim=1)
        )
        demorph_w = demorph_w + self.latent_avg

        _, demorph_w_feats = self.decoder(
            [demorph_w],
            input_is_latent=True,
            return_features=True,
            is_stylespace=False,
            randomize_noise=False,
            early_stop=64,
        )

        demorph_w_feat = demorph_w_feats[9]  # bs x 512 x 64 x 64
        demorph_feat = self.demorpher.image_demorpher_module.fuser(
            torch.cat([demorph_predicted_feat, demorph_w_feat], dim=1)
        )

        demorph_feats = [None] * 9 + [demorph_feat] + [None] * (17 - 9)

        demorph_img, _ = self.decoder(
            [demorph_w],
            input_is_latent=True,
            return_features=False,
            new_features=demorph_feats,
            feature_scale=1.0,
            is_stylespace=False,
            randomize_noise=False,
        )

        if return_latents:
            return demorph_img, demorph_w, demorph_feat
        return demorph_img
