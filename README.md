# NPM-UNet — clean implementation

[![CI](https://github.com/che-melsm/npm-unet-apple-leaf/actions/workflows/ci.yml/badge.svg)](https://github.com/che-melsm/npm-unet-apple-leaf/actions/workflows/ci.yml)

A compact, shape-safe implementation of the **Non-uniform Pooling Module (NPM)** inside a U-Net for apple-leaf lesion segmentation research. The owner confirms that the NPM design direction is by **Haoyang Chen**. This repository is a new clean implementation prepared on 2026-12-23 from that direction. Bottleneck projections, normalization, residual gating, the local-pyramid bin layout, the U-Net code, and placement defaults are release-specific engineering choices; they are not claimed as the original prototype's exact code. The repository is not a copy of the original team's training project and contains **no dataset, weights, training logs, or benchmark results**.

## What NPM does

The module is inserted on the encoder path and combines three complementary contexts at a bottleneck width:

1. **Strip context** — adaptive row/column average pooling, depth-wise 1-D convolutions with kernel 3, and broadcast fusion to recover long-range context.
2. **Local pyramid context** — adaptive pooling at 1×1, 2×2 and 3×3 bins, 1×1 channel bottlenecks, and bilinear upsampling to the current feature size.
3. **Spatial attention** — channel-mean and channel-max descriptors, each full resolution (B,1,H,W), followed by a 7×7 convolution and sigmoid weighting.

The fused context is added through a per-block learnable scalar gate initialized to **exactly zero**. With identical common weights and evaluation mode, the initial forward output equals the paired U-Net's output. This is a forward-output property, not state or optimization equivalence: during training, NPM batch-normalization buffers update even before the gate opens, and non-gate NPM weights receive zero gradient on the first backward pass while the gate gradient is nonzero. With AdamW in the synthetic two-step smoke test, the gate opens and branch training proceeds; other optimizers may need a separate gate learning rate or a small nonzero initialization. The decoder uses transposed-convolution upsampling, a U-Net design choice documented in the project manuscript; the implementation here is new. The default places NPM after `down4`; encoder-stage placements are configurable for controlled ablation.

These are design choices intended to make the idea testable. **No claim of improved mIoU is made here**; that requires training and a fixed, independently evaluated split on a licensed dataset.

## Files

```text
npm_unet/modules.py    SpatialAttention, StripContext, LocalPyramid, NonUniformPooling
npm_unet/model.py      DoubleConv, Down, Up, configurable UNet (+ NPMUNet alias)
tests/test_npm_unet.py synthetic shape, initialization, gradient, and optimizer tests
examples/smoke.py      two-step CPU forward/backward smoke test
requirements.txt      torch>=2.0
```

Only model source and synthetic checks are included. No apple-leaf images, annotations, pretrained weights, training scripts tied to the private dataset, old reports, or old result numbers are included.

## Usage

```python
import torch
from npm_unet import UNet

# Paired baseline and default NPM model (RGB, six classes).
baseline = UNet(n_channels=3, n_classes=6, npm_positions=())
model = UNet(n_channels=3, n_classes=6, npm_positions=("down4",))

# Optional placement / capacity choices for a controlled ablation.
wide = UNet(npm_positions=("down3", "down4"), base_channels=64, npm_reduction=4)

logits = model(torch.randn(2, 3, 256, 256))  # [2, 6, 256, 256]
```

For synthetic verification:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py" -v
python examples/smoke.py
```

The default width-64 configuration has **32,811,626** parameters with one NPM at `down4`, versus **31,037,958** for the paired baseline (1,773,668 extra, about 5.7%). The `examples/smoke.py` run uses a narrower width for speed and asserts shape, finite logits/loss/gradients, backward propagation, two AdamW steps, and gate activation on random tensors. These checks do not measure segmentation accuracy.

GitHub Actions runs the same unit tests and smoke example on Python 3.11 with CPU-only PyTorch for every push and pull request (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

The standard four-pooling U-Net requires input height and width of at least 16. A training batch size of at least 2 is recommended: with a batch of one, a 1×1 bottleneck feature map is incompatible with BatchNorm. Neither constraint is specific to NPM.

## Design changes relative to the unfinished prototype

- Replaced undefined global `HEIGHT`, `WIDTH`, `CHANNEL` dependencies with runtime shapes and adaptive pooling.
- Corrected the spatial-attention concatenation so both descriptors have identical `[B,1,H,W]` shape.
- Added the missing learnable projections, normalization, and residual interface for plugging into a network.
- Replaced the unused/global-heavy prototype imports with a standard PyTorch package.
- Added the paired U-Net baseline and optional insertion positions for ablation.
- Added zero-initialized residual gating (with the initialization behavior documented above) and synthetic gradient/shape tests.

See [NOTICE.md](NOTICE.md) and [LICENSE](LICENSE). The code is public for review; no open-source reuse license is granted unless the copyright holder adds one.
