# cython: language_level=3
"""
rrdbnet.model
~~~~~~~~~~~~~
Self-contained RRDBNet (Residual-in-Residual Dense Block Network) for
Real-ESRGAN inference.  Zero external dependencies beyond PyTorch.

The architecture faithfully reimplements the RRDBNet used by Real-ESRGAN
for 4× super-resolution and 1× JPEG artifact removal.

Classes
-------
ResidualDenseBlock
    Five-layer dense block with 3×3 convolutions and LeakyReLU.
RRDB
    Residual-in-Residual Dense Block — three cascaded RDBs.
RRDBNet
    The full network supporting arbitrary scale factors.

References
----------
- Wang et al., "ESRGAN: Enhanced Super-Resolution Generative Adversarial
  Networks", ECCV 2018 Workshops.
- Wang et al., "Real-ESRGAN: Training Real-World Blind Super-Resolution
  with Pure Synthetic Data", ICCVW 2021.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F



class ResidualDenseBlock(nn.Module):
    """Five-layer dense block with 3×3 convolutions and LeakyReLU.

    Each convolution takes the concatenation of all previous feature maps
    as input, creating dense connections within the block.  The output is
    scaled by *residual_scale* and added to the input (residual learning).

    Parameters
    ----------
    num_feat : int
        Number of input feature channels (default 64).
    num_grow_ch : int
        Growth channels added per convolution (default 32).
    residual_scale : float
        Scaling factor for the residual connection (default 0.2).
    """

    def __init__(self, num_feat=64, num_grow_ch=32, residual_scale=0.2):
        super().__init__()
        self.residual_scale = residual_scale
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * self.residual_scale + x


class RRDB(nn.Module):
    """Residual-in-Residual Dense Block — three cascaded RDBs with a
    residual connection around the entire block.

    Parameters
    ----------
    num_feat : int
        Number of feature channels.
    num_grow_ch : int
        Growth channels per dense layer (default 32).
    residual_scale : float
        Scaling factor for the block-level residual (default 0.2).
    """

    def __init__(self, num_feat, num_grow_ch=32, residual_scale=0.2):
        super().__init__()
        self.residual_scale = residual_scale
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * self.residual_scale + x


class RRDBNet(nn.Module):
    """RRDBNet architecture for Real-ESRGAN.

    Supports 1× (de-artifact / restoration), 2×, and 4× (super-resolution)
    scale factors.  For scale ≤ 2 the input is pixel-unshuffled so that the
    network operates at reduced spatial resolution.

    Parameters
    ----------
    num_in_ch : int
        Number of input channels (3 for RGB/BGR).
    num_out_ch : int
        Number of output channels (3 for RGB/BGR).
    scale : int
        Upscale factor.  Use 1 for de-JPEG, 4 for super-resolution.
    num_feat : int
        Number of intermediate feature channels (default 64).
    num_block : int
        Number of RRDB blocks (default 23).
    num_grow_ch : int
        Growth channels per dense layer (default 32).
    """

    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4,
                 num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale

        if scale <= 2:
            num_in_ch = num_in_ch * 4

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)

        self.body = nn.Sequential(
            *[RRDB(num_feat, num_grow_ch) for _ in range(num_block)]
        )
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        if self.scale <= 2:
            x = F.pixel_unshuffle(x, 2)

        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        feat = self.lrelu(self.conv_up1(
            F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(
            F.interpolate(feat, scale_factor=2, mode="nearest")))

        return self.conv_last(self.lrelu(self.conv_hr(feat)))
