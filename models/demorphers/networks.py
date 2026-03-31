import torch.nn as nn
from models.psp.encoders.psp_encoders import FeatureEncoderBlock


class FeatureDemorpher(nn.Module):
    def __init__(self, in_channels=512, pre_depth=0, post_depth=0):

        super().__init__()
        self.pre_blocks = nn.Sequential(
            *[FeatureEncoderBlock(inp=in_channels * 2, out=in_channels * 2) for _ in range(pre_depth)]
        )

        self.compress = nn.Conv2d(in_channels * 2, in_channels, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))

        self.post_blocks = nn.Sequential(
            *[FeatureEncoderBlock(inp=in_channels, out=in_channels) for _ in range(post_depth)]
        )

    def forward(self, x):
        for block in self.pre_blocks:
            x = x + block(x)

        x = self.compress(x)

        for block in self.post_blocks:
            x = x + block(x)

        return x
