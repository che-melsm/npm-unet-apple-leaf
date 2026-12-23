"""CPU tests for the clean NPM-UNet implementation (synthetic tensors only)."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from npm_unet import LocalPyramid, NonUniformPooling, SpatialAttention, StripContext, UNet


class ModuleTests(unittest.TestCase):
    def test_spatial_attention_has_valid_broadcast_shapes(self):
        torch.manual_seed(0)
        layer = SpatialAttention()
        x = torch.randn(2, 8, 9, 11)
        y = layer(x)
        self.assertEqual(tuple(y.shape), tuple(x.shape))
        self.assertTrue(torch.isfinite(y).all())

    def test_strip_and_local_context_are_shape_safe(self):
        torch.manual_seed(1)
        x = torch.randn(2, 12, 9, 11)
        self.assertEqual(tuple(StripContext(12)(x).shape), (2, 12, 9, 11))
        pyramid = LocalPyramid(12, bottleneck=4, bins=(1, 2, 3))
        self.assertEqual(tuple(pyramid(x).shape), (2, 12, 9, 11))

    def test_npm_residual_gate_is_baseline_equivalent_at_init_and_learnable(self):
        torch.manual_seed(2)
        layer = NonUniformPooling(16, reduction=4, bins=(1, 2, 3))
        layer.eval()
        x = torch.randn(2, 16, 17, 19)
        y = layer(x)
        self.assertEqual(tuple(y.shape), tuple(x.shape))
        self.assertTrue(torch.equal(y, x))
        self.assertEqual(layer.gate.item(), 0.0)
        layer.gate.data.fill_(0.1)
        y2 = layer(x)
        self.assertGreater((y2 - x).abs().max().item(), 1e-5)
        self.assertTrue(torch.isfinite(y2).all())

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            UNet(npm_positions=("bottleneck_typo",))
        with self.assertRaises(ValueError):
            UNet(npm_positions=("down4", "down4"))
        with self.assertRaises(ValueError):
            SpatialAttention(kernel_size=4)
        with self.assertRaises(ValueError):
            SpatialAttention(kernel_size=7.0)
        with self.assertRaises(ValueError):
            UNet(npm_positions=(), npm_bins=(1.9,))
        with self.assertRaises(ValueError):
            UNet(npm_positions=("down4",), npm_bins=(1, 1))
        with self.assertRaises(ValueError):
            UNet(npm_positions=("down4",), npm_bins=(True,))
        with self.assertRaises(ValueError):
            UNet(npm_positions=(), npm_reduction=True)


class UNetTests(unittest.TestCase):
    def test_forward_shapes_for_standard_and_odd_inputs(self):
        torch.manual_seed(3)
        model = UNet(
            n_channels=3,
            n_classes=6,
            base_channels=8,
            npm_positions=("down4",),
            npm_reduction=4,
            npm_bins=(1, 2, 3),
        )
        model.eval()
        with torch.no_grad():
            for size in ((16, 16), (17, 19), (32, 32), (64, 48), (65, 67)):
                x = torch.randn(2, 3, *size)
                y = model(x)
                self.assertEqual(tuple(y.shape), (2, 6, *size))
                self.assertTrue(torch.isfinite(y).all())

    def test_all_insertion_positions_on_small_odd_maps(self):
        torch.manual_seed(8)
        for positions in (("down1",), ("down2",), ("down3",), ("down4",), ("down3", "down4")):
            model = UNet(
                base_channels=8,
                npm_positions=positions,
                npm_bins=(1, 2, 3),
            ).eval()
            with torch.no_grad():
                x = torch.randn(2, 3, 17, 19)
                self.assertEqual(tuple(model(x).shape), (2, 6, 17, 19))

    def test_default_init_matches_paired_baseline(self):
        torch.manual_seed(4)
        kw = dict(n_channels=3, n_classes=6, base_channels=8, npm_bins=(1, 2))
        with_npm = UNet(npm_positions=("down4",), **kw).eval()
        baseline = UNet(npm_positions=(), **kw).eval()
        base_state = baseline.state_dict()
        common = {k: v for k, v in with_npm.state_dict().items() if k in base_state}
        baseline.load_state_dict(common, strict=True)
        x = torch.randn(2, 3, 41, 43)
        with torch.no_grad():
            a = with_npm(x)
            b = baseline(x)
        self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-5))

    def test_npm_is_optional_and_default_placements_are_reported(self):
        baseline = UNet(base_channels=8, npm_positions=())
        default = UNet(base_channels=8)
        self.assertEqual(len(baseline.npm), 0)
        self.assertEqual(default.npm_positions, ("down4",))
        self.assertEqual(tuple(default.npm.keys()), ("down4",))
        multi = UNet(base_channels=8, npm_positions=("down3", "down4"), npm_bins=(1, 2))
        self.assertEqual(tuple(multi.npm.keys()), ("down3", "down4"))

    def test_backward_reaches_npm_branch_when_gate_is_open(self):
        torch.manual_seed(5)
        model = UNet(base_channels=8, npm_positions=("down4",), npm_bins=(1, 2))
        model.train()
        # Open the residual gate for the gradient-flow check. At initialization
        # gradients already reach the residual gate; branch gradients begin once open.
        model.npm["down4"].gate.data.fill_(0.1)
        x = torch.randn(2, 3, 32, 32, requires_grad=True)
        target = torch.randint(0, 6, (2, 32, 32))
        logits = model(x)
        loss = F.cross_entropy(logits, target)
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.abs().sum().item(), 0.0)
        branch = model.npm["down4"]
        self.assertIsNotNone(branch.gate.grad)
        grads = [p.grad for p in branch.parameters() if p is not branch.gate and p.grad is not None]
        self.assertTrue(grads)
        self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.0)
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_default_npm_adds_parameters_and_handles_gradient_step(self):
        torch.manual_seed(6)
        model = UNet(base_channels=8, npm_positions=("down4",), npm_bins=(1, 2))
        baseline = UNet(base_channels=8, npm_positions=(), npm_bins=(1, 2))
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertGreater(count(model), count(baseline))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 6, (2, 32, 32))
        branch = model.npm["down4"]
        branch_params = [p for n, p in branch.named_parameters() if n != "gate"]
        # Exact residual bootstrap: first backward gives gate gradient only.
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), target).backward()
        self.assertIsNotNone(branch.gate.grad)
        self.assertGreater(branch.gate.grad.abs().item(), 0.0)
        self.assertTrue(all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in branch_params))
        opt.zero_grad(set_to_none=True)
        # Two optimizer steps confirm the zero-initialized residual path starts
        # training its branch after the first small gate update.
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), target)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            if _ == 1:
                self.assertTrue(
                    any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in branch_params)
                )
            opt.step()
        self.assertGreater(model.npm["down4"].gate.abs().item(), 1e-6)
        self.assertTrue(torch.isfinite(model(x)).all())


if __name__ == "__main__":
    unittest.main()
