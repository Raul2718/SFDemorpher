# Based on: Kim, Minchul, et al. "AdaFace: Quality Adaptive Margin for Face Recognition."

import torch
import torch.nn as nn
import models.face_recognition.adaface.net as net
from configs.paths import DefaultPaths


class AdaFace(nn.Module):
    _instance = None
    _device = None

    def __new__(cls, device):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._device = device
        else:
            if device != cls._device:
                raise RuntimeError(f"AdaFace already initialized on {cls._device}, " f"but requested on {device}")
        return cls._instance

    def __init__(self, device):
        if not hasattr(self, "initialized"):  # Prevent __init__ from running more than once
            super().__init__()
            self.initialized = True

            self.model = net.build_model("ir_101")
            self.model.to(device)
            checkpoint_path = DefaultPaths.adaface_weights

            statedict = torch.load(checkpoint_path, map_location=device, weights_only=False)["state_dict"]
            model_statedict = {key[6:]: val for key, val in statedict.items() if key.startswith("model.")}
            self.model.load_state_dict(model_statedict)
            self.model.eval()

            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, x, enable_grad=False):
        with torch.set_grad_enabled(enable_grad):
            # Swap RGB → BGR
            x = x[:, [2, 1, 0], :, :]
            features, _ = self.model(x)
            return features
