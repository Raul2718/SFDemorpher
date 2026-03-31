# Based on: Huang, Yuge, et al. "Curricularface: adaptive curriculum learning loss for deep face recognition."

import os
import torch
import torch.nn as nn
from models.face_recognition.networks import Backbone
from configs.paths import DefaultPaths


class CurricularFace(nn.Module):
    _instance = None
    _device = None

    def __new__(cls, device):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._device = device
        else:
            if device != cls._device:
                raise RuntimeError(
                    f"CurricularFace already initialized on {cls._device}, " f"but requested on {device}"
                )
        return cls._instance

    def __init__(self, device):
        if not hasattr(self, "initialized"):  # Prevent __init__ from running more than once
            super().__init__()
            self.initialized = True  # Mark the instance as initialized

            self.model = Backbone(num_layers=100, mode="ir", drop_ratio=0.4, affine=False)
            self.model.to(device)

            checkpoint_path = DefaultPaths.curricularface_weights
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))

            self.model.eval()

            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, x, enable_grad=False):
        with torch.set_grad_enabled(enable_grad):
            return self.model(x)
