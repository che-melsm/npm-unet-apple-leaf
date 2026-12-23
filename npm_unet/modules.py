"""Shape-safe building blocks for the Non-uniform Pooling Module (NPM).

This is a clean implementation based on the module's stated design goals:
long-range strip context, multi-scale local context, and spatial attention.
It does not copy the original team project's datasets, weights, or reports.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_bins(bins: Sequence[int]) -> tuple[int, ...]:
    try:
        values = tuple(bins)
    except TypeError as exc:
        raise ValueError("bins must be a non-empty sequence of positive ints") from exc
    if not values or any(
        isinstance(b, bool) or not isinstance(b, int) or b < 1 for b in values
    ):
        raise ValueError("bins must be a non-empty sequence of positive ints")
    if len(set(values)) != len(values):
        raise ValueError("bins must not contain duplicates")
    return values


class SpatialAttention(nn.Module):
    """CBAM-style spatial attention with valid shapes for arbitrary H, W.

    The previous prototype pooled channel statistics to (1, 1), then
    concatenated them with a full-resolution tensor. That cannot broadcast.
    Here both descriptors have shape (B, 1, H, W).
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if (
            isinstance(kernel_size, bool)
            or not isinstance(kernel_size, int)
            or kernel_size < 3
            or kernel_size % 2 == 0
        ):
            raise ValueError("kernel_size must be an odd integer >= 3")
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=True
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected [B, C, H, W], got shape {tuple(x.shape)}")
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        weights = torch.sigmoid(self.conv(torch.cat((avg_map, max_map), dim=1)))
        return x * weights


class StripContext(nn.Module):
    """Aggregate long-range context along rows and columns.

    Horizontal pooling averages each row; vertical pooling averages each
    column. A depth-wise 1-D convolution mixes neighbouring responses on
    each strip, and expanded strips are summed back at the original size.
    All spatial dimensions are derived at runtime.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        channels = _positive_int(channels, "channels")
        self.conv_h = nn.Conv1d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.conv_v = nn.Conv1d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        row_ctx = F.adaptive_avg_pool2d(x, (h, 1)).squeeze(-1)  # [B, C, H]
        row_ctx = self.conv_h(row_ctx).unsqueeze(-1).expand(-1, -1, -1, w)
        col_ctx = F.adaptive_avg_pool2d(x, (1, w)).squeeze(-2)  # [B, C, W]
        col_ctx = self.conv_v(col_ctx).unsqueeze(-2).expand(-1, -1, h, -1)
        return F.relu(row_ctx + col_ctx)


class LocalPyramid(nn.Module):
    """Multi-scale local context with adaptive pooling bins (1, 2, 3, ...).

    Each bin is followed by a 1x1 projection to a narrow bottleneck and
    bilinear upsampling to the input resolution before channel concatenation.
    """

    def __init__(
        self, channels: int, bottleneck: int, bins: Sequence[int] = (1, 2, 3)
    ) -> None:
        super().__init__()
        channels = _positive_int(channels, "channels")
        bottleneck = _positive_int(bottleneck, "bottleneck")
        self.bins = _validate_bins(bins)
        self.bottleneck = bottleneck
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.AdaptiveAvgPool2d((b, b)),
                nn.Conv2d(channels, bottleneck, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
            )
            for b in self.bins
        )
        self.out_channels = bottleneck * len(self.bins)

    def forward(self, x: Tensor) -> Tensor:
        target = x.shape[-2:]
        scales = [
            F.interpolate(branch(x), size=target, mode="bilinear", align_corners=False)
            for branch in self.branches
        ]
        return torch.cat(scales, dim=1)


class NonUniformPooling(nn.Module):
    """Learnable residual NPM block.

    Design improvements over the original unfinished prototype:
    - channel bottleneck keeps the module lightweight at the deepest layer;
    - strip and pyramid branches use adaptive pooling, so any H x W works;
    - spatial attention descriptors have matching shapes;
    - a learnable residual scale starts at zero, so the model starts as its
      baseline and learns how much context to inject.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        bins: Sequence[int] = (1, 2, 3),
        attention_kernel: int = 7,
    ) -> None:
        super().__init__()
        channels = _positive_int(channels, "channels")
        reduction = _positive_int(reduction, "reduction")
        validated_bins = _validate_bins(bins)
        bottleneck = max(4, channels // reduction)
        self.channels = channels
        self.bottleneck = bottleneck
        self.bins = validated_bins
        self.project = nn.Sequential(
            nn.Conv2d(channels, bottleneck, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck),
            nn.ReLU(inplace=True),
        )
        self.strip = StripContext(bottleneck)
        self.local = LocalPyramid(bottleneck, bottleneck, bins=self.bins)
        fused_channels = bottleneck + bottleneck + self.local.out_channels
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.spatial = SpatialAttention(kernel_size=attention_kernel)
        # Scalar residual gate (ReZero/LayerScale style). Starting at zero
        # gives an exact baseline at initialization while its gradient is not
        # suppressed by a saturating activation.
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected [B, C, H, W], got shape {tuple(x.shape)}")
        if x.shape[1] != self.channels:
            raise ValueError(
                f"expected {self.channels} channels, got {x.shape[1]}"
            )
        projected = self.project(x)
        strip = self.strip(projected)
        local = self.local(projected)
        fused = self.fuse(torch.cat((projected, strip, local), dim=1))
        attended = self.spatial(fused)
        return x + self.gate * attended
