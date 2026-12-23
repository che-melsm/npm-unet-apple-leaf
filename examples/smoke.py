#!/usr/bin/env python3
"""Synthetic CPU smoke test: forward, loss, backward and two optimizer steps."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npm_unet import UNet


def parameter_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    torch.manual_seed(7)
    kwargs = dict(n_channels=3, n_classes=6, base_channels=8, npm_bins=(1, 2))
    baseline = UNet(npm_positions=(), **kwargs)
    model = UNet(npm_positions=("down4",), **kwargs)
    print(f"baseline params: {parameter_count(baseline):,}")
    print(f"NPM-UNet params: {parameter_count(model):,}")
    print(f"extra parameters: {parameter_count(model) - parameter_count(baseline):,}")
    x = torch.randn(2, 3, 32, 32)
    target = torch.randint(0, 6, (2, 32, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        assert logits.shape == (2, 6, 32, 32), tuple(logits.shape)
        assert torch.isfinite(logits).all(), "non-finite logits"
        loss = F.cross_entropy(logits, target)
        assert torch.isfinite(loss), "non-finite loss"
        loss.backward()
        grad_values = [p.grad for p in model.parameters() if p.grad is not None]
        assert grad_values, "no parameter received a gradient"
        assert all(torch.isfinite(g).all() for g in grad_values), "non-finite gradient"
        gate = model.npm["down4"].gate
        assert gate.grad is not None and gate.grad.abs().item() > 0.0, "gate received no gradient"
        opt.step()
        print(f"step {step + 1}: logits={tuple(logits.shape)} loss={loss.item():.6f} finite={torch.isfinite(logits).all().item()}")
    assert model.npm["down4"].gate.abs().item() > 1e-6, "residual gate did not open"
    with torch.no_grad():
        assert torch.isfinite(model(x)).all()
    print(f"opened residual gate: {model.npm['down4'].gate.item():.6g}")
    print("SMOKE PASS (synthetic tensors only; no accuracy claim)")


if __name__ == "__main__":
    main()
