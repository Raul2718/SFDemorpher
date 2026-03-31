import torch.nn as nn
from models.demorphers import networks
from models.psp.encoders import psp_encoders


class Demorpher(nn.Module):
    def __init__(self, opts):
        super().__init__()
        self.opts = opts
        self.feature_demorpher_module = networks.FeatureDemorpher(in_channels=512, pre_depth=2, post_depth=4)
        self.image_demorpher_module = psp_encoders.Inverter(opts=self.opts, n_styles=18)
        self.feature_fuser = psp_encoders.ContentLayerDeepFast(6, 1024, 512)


class Demorpher_IDM(nn.Module):
    def __init__(self, opts):
        super().__init__()
        self.opts = opts
        self.image_demorpher_module = psp_encoders.Inverter(opts=self.opts, n_styles=18)
