"""Tests for the timestep-aware dynamic noise controller."""

import unittest

import torch

from acestep.models.common.dynamic_noise_controller import DynamicNoiseController


class DynamicNoiseControllerTest(unittest.TestCase):
    """Validate controller shapes, conditioning, and input checks."""

    def setUp(self) -> None:
        """Create a compact deterministic controller for unit tests."""
        torch.manual_seed(7)
        self.model = DynamicNoiseController(
            latent_dim=8,
            condition_dim=12,
            hidden_dim=32,
            layers=2,
            heads=4,
            time_dim=16,
        ).eval()
        self.current = torch.randn(2, 20, 8)
        self.source = torch.randn(2, 20, 8)
        self.condition = torch.randn(2, 12)

    def test_outputs_dense_bounded_gate(self) -> None:
        """The controller returns one bounded value per latent cell."""
        gate = self.model(
            self.current,
            self.source,
            torch.tensor([1.0, 0.5]),
            self.condition,
        )
        self.assertEqual(self.current.shape, gate.shape)
        self.assertTrue(torch.all((gate >= 0.0) & (gate <= 1.0)))

    def test_timestep_changes_decision(self) -> None:
        """Identical states at different denoising times receive different gates."""
        early = self.model(
            self.current, self.source, torch.ones(2), self.condition
        )
        late = self.model(
            self.current, self.source, torch.full((2,), 0.1), self.condition
        )
        self.assertFalse(torch.allclose(early, late))

    def test_rejects_mismatched_source(self) -> None:
        """A source sequence with incompatible length fails explicitly."""
        with self.assertRaisesRegex(ValueError, "share shape"):
            self.model(
                self.current,
                self.source[:, :-1],
                torch.ones(2),
                self.condition,
            )


if __name__ == "__main__":
    unittest.main()
