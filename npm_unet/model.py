"""U-Net with optional residual Non-uniform Pooling Modules.

This is new code for a clean implementation. The decoder uses transposed-
convolution upsampling, a U-Net design choice described in the project's
manuscript. Setting ``npm_positions=()`` gives the paired baseline. The default
places NPM after the fourth encoder downsampling stage; all encoder positions
are configurable for ablation.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .modules import NonUniformPooling, _positive_int, _validate_bins


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class Down(nn.Module):
    """Max-pool by two, then a double convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Transposed-convolution decoder stage with size-safe skip fusion."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        if in_channels % 2:
            raise ValueError("in_channels must be even for transposed-conv upsampling")
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        # After upsampling and skip concatenation, channels = in_channels.
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.up(x)
        diff_h = skip.shape[-2] - x.shape[-2]
        diff_w = skip.shape[-1] - x.shape[-1]
        if diff_h < 0 or diff_w < 0:
            raise ValueError("skip tensor must be at least as large as decoder state")
        if diff_h or diff_w:
            x = F.pad(x, (diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2))
        return self.conv(torch.cat((skip, x), dim=1))


class UNet(nn.Module):
    """Configurable U-Net with optional NPM blocks.

    Args:
        n_channels: Input channels (3 for RGB).
        n_classes: Number of output classes, including background if used.
        base_channels: Width of first convolution; default 64.
        npm_positions: Any subset of ("down1", "down2", "down3", "down4").
            Default ("down4",) inserts one NPM at the bottleneck. Pass an
            empty iterable for the paired baseline.
        npm_reduction: Channel reduction inside each NPM.
        npm_bins: Adaptive average-pool bin sizes for local context.
    """

    VALID_POSITIONS = ("down1", "down2", "down3", "down4")

    def __init__(
        self,
        n_channels: int = 3,
        n_classes: int = 6,
        base_channels: int = 64,
        npm_positions: Iterable[str] = ("down4",),
        npm_reduction: int = 4,
        npm_bins: Iterable[int] = (1, 2, 3),
    ) -> None:
        super().__init__()
        n_channels = _positive_int(n_channels, "n_channels")
        n_classes = _positive_int(n_classes, "n_classes")
        base_channels = _positive_int(base_channels, "base_channels")
        if base_channels < 4:
            raise ValueError("base_channels must be an integer >= 4")
        npm_reduction = _positive_int(npm_reduction, "npm_reduction")
        validated_bins = _validate_bins(npm_bins)
        positions = tuple(npm_positions)
        if any(not isinstance(position, str) for position in positions):
            raise ValueError("npm_positions must contain strings")
        unknown = set(positions) - set(self.VALID_POSITIONS)
        if unknown:
            raise ValueError(f"unknown NPM positions: {sorted(unknown)}")
        if len(set(positions)) != len(positions):
            raise ValueError("npm_positions contains duplicates")
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.base_channels = base_channels
        self.npm_positions = positions
        self.npm_reduction = npm_reduction
        self.npm_bins = validated_bins

        c = base_channels
        self.inc = DoubleConv(n_channels, c)
        self.down1 = Down(c, c * 2)
        self.down2 = Down(c * 2, c * 4)
        self.down3 = Down(c * 4, c * 8)
        self.down4 = Down(c * 8, c * 16)
        self.up1 = Up(c * 16, c * 8)
        self.up2 = Up(c * 8, c * 4)
        self.up3 = Up(c * 4, c * 2)
        self.up4 = Up(c * 2, c)
        self.outc = nn.Conv2d(c, n_classes, kernel_size=1)

        stage_channels = {
            "down1": c * 2,
            "down2": c * 4,
            "down3": c * 8,
            "down4": c * 16,
        }
        self.npm = nn.ModuleDict(
            {
                position: NonUniformPooling(
                    stage_channels[position], reduction=npm_reduction, bins=self.npm_bins
                )
                for position in positions
            }
        )

    def _apply_npm(self, name: str, x: Tensor) -> Tensor:
        if name in self.npm:
            return self.npm[name](x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected [B, C, H, W], got shape {tuple(x.shape)}")
        x1 = self.inc(x)
        x2 = self._apply_npm("down1", self.down1(x1))
        x3 = self._apply_npm("down2", self.down2(x2))
        x4 = self._apply_npm("down3", self.down3(x3))
        x5 = self._apply_npm("down4", self.down4(x4))
        dec = self.up1(x5, x4)
        dec = self.up2(dec, x3)
        dec = self.up3(dec, x2)
        dec = self.up4(dec, x1)
        return self.outc(dec)


# A descriptive alias for users who want the module named by its purpose.
NPMUNet = UNet
