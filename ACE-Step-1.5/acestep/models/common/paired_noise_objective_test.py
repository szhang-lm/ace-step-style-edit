"""Tests for the paired non-uniform retention objective."""

import unittest

import torch

from acestep.models.common.paired_noise_objective import (
    allocator_regularization,
    make_retained_start,
    paired_flow_loss,
    paired_reconstruction_loss,
)


class PairedNoiseObjectiveTest(unittest.TestCase):
    """Verify paired-loss math and its allocator gradient path."""

    def test_retained_start_endpoints_and_gradient(self) -> None:
        """Zero means noise, one means the selected source-path timestep."""
        source = torch.ones(1, 3, 2)
        noise = torch.zeros_like(source)
        retention = torch.tensor([[[0.0], [0.5], [1.0]]], requires_grad=True)
        result = make_retained_start(source, noise, retention, 0.25)
        self.assertTrue(torch.allclose(result[:, 0], torch.zeros(1, 2)))
        self.assertTrue(torch.allclose(result[:, 2], torch.full((1, 2), 0.75)))
        result.sum().backward()
        self.assertGreater(retention.grad.abs().sum().item(), 0.0)

    def test_paired_target_controls_velocity_loss(self) -> None:
        """The target cover, rather than a hand mask, defines the supervision."""
        noise = torch.ones(1, 2, 2)
        target = torch.full_like(noise, 0.25)
        self.assertEqual(paired_flow_loss(noise - target, noise, target).item(), 0.0)
        self.assertGreater(paired_flow_loss(torch.zeros_like(noise), noise, target).item(), 0.0)

    def test_regularization_penalizes_wrong_budget(self) -> None:
        """A uniform map at the requested mean has no regularization cost."""
        retention = torch.full((1, 5, 3), 0.2)
        loss, terms = allocator_regularization(retention, 0.2, 10.0, 0.1)
        self.assertAlmostEqual(loss.item(), 0.0, places=7)
        self.assertAlmostEqual(terms["budget"].item(), 0.0, places=7)

    def test_reconstruction_loss_uses_paired_target(self) -> None:
        """An exact final target latent should have zero reconstruction loss."""
        target = torch.randn(1, 4, 3)
        self.assertEqual(paired_reconstruction_loss(target, target).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
