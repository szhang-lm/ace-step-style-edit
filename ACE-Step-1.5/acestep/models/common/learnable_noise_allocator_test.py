"""Tests for the learnable latent noise allocator."""

import unittest

import torch

from acestep.models.common.learnable_noise_allocator import (
    LatentNoiseAllocator,
    shift_logits_to_mean,
    shift_logits_to_frame_means,
    top_budget_mask,
)


class LatentNoiseAllocatorTest(unittest.TestCase):
    """Verify shape, gradients, and budget calibration."""

    def test_forward_returns_frame_mask_and_gradients(self) -> None:
        """Allocator should produce differentiable weights for every frame."""
        model = LatentNoiseAllocator(latent_dim=8, hidden_dim=12)
        latents = torch.randn(2, 31, 8, requires_grad=True)

        mask = model(latents)
        mask.mean().backward()

        self.assertEqual(mask.shape, (2, 31, 1))
        self.assertTrue(torch.all((mask >= 0.0) & (mask <= 1.0)))
        self.assertIsNotNone(latents.grad)

    def test_invalid_latent_shape_is_rejected(self) -> None:
        """A missing batch dimension should fail explicitly."""
        model = LatentNoiseAllocator(latent_dim=8, hidden_dim=12)

        with self.assertRaisesRegex(ValueError, "batch, time, channels"):
            model(torch.randn(31, 8))

    def test_feature_allocator_returns_time_channel_map(self) -> None:
        """An allocator may independently control every latent feature."""
        model = LatentNoiseAllocator(latent_dim=8, hidden_dim=12, output_dim=8)

        mask = model(torch.randn(2, 31, 8))

        self.assertEqual(mask.shape, (2, 31, 8))

    def test_optional_style_condition_changes_output(self) -> None:
        """A configured allocator must consume a per-song style condition."""
        torch.manual_seed(4)
        model = LatentNoiseAllocator(latent_dim=8, output_dim=8, condition_dim=6)
        latents = torch.randn(2, 31, 8)

        first = model(latents, torch.zeros(2, 6))
        second = model(latents, torch.ones(2, 6))

        self.assertEqual(first.shape, (2, 31, 8))
        self.assertFalse(torch.allclose(first, second))

    def test_rejects_missing_configured_condition(self) -> None:
        """Missing style input should fail instead of silently becoming unconditional."""
        model = LatentNoiseAllocator(latent_dim=8, condition_dim=6)
        with self.assertRaisesRegex(ValueError, "condition must have shape"):
            model(torch.randn(1, 10, 8))

    def test_logit_shift_matches_requested_budget(self) -> None:
        """Calibration should retain ranking and match the desired mean."""
        logits = torch.linspace(-3.0, 3.0, 101)
        calibrated = shift_logits_to_mean(logits, target_mean=0.08)

        self.assertAlmostEqual(calibrated.mean().item(), 0.08, places=5)
        self.assertTrue(torch.all(calibrated[1:] >= calibrated[:-1]))

    def test_invalid_budget_is_rejected(self) -> None:
        """Degenerate all-source or all-noise budgets are not valid."""
        with self.assertRaisesRegex(ValueError, "strictly"):
            shift_logits_to_mean(torch.zeros(4), target_mean=0.0)

    def test_top_budget_mask_has_requested_cardinality(self) -> None:
        """Hard allocation should retain the highest-scoring frames only."""
        scores = torch.arange(20, dtype=torch.float32)

        mask = top_budget_mask(scores, target_mean=0.2)

        self.assertEqual(mask.sum().item(), 4.0)
        self.assertTrue(torch.equal(mask[-4:], torch.ones(4)))

    def test_frame_shift_preserves_each_temporal_budget(self) -> None:
        """Feature redistribution must not alter the successful time schedule."""
        logits = torch.randn(5, 8)
        targets = torch.tensor([0.01, 0.08, 0.2, 0.5, 0.9])

        calibrated = shift_logits_to_frame_means(logits, targets)

        torch.testing.assert_close(calibrated.mean(dim=-1), targets, atol=1e-6, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
