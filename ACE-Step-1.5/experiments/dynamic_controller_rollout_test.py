"""Tests for differentiable dynamic source-path rollout."""

import unittest

import torch
from torch import nn

from experiments.dynamic_controller_rollout import (
    dynamic_regularization,
    dynamic_rollout,
    pool_condition,
)


class _ZeroDecoder(nn.Module):
    def forward(self, hidden_states: torch.Tensor, **_: object) -> tuple[torch.Tensor]:
        return (torch.zeros_like(hidden_states),)


class _ConstantController(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, current: torch.Tensor, *_: object) -> torch.Tensor:
        return torch.full_like(current, self.value)


class DynamicRolloutTest(unittest.TestCase):
    """Check schedule integration and dynamic budget accounting."""

    def test_zero_gate_preserves_noise_with_zero_velocity(self) -> None:
        """A disabled controller is an exact no-op in the sampler."""
        noise = torch.randn(1, 5, 3)
        pair = {
            "source": torch.randn_like(noise),
            "encoder": torch.randn(1, 4, 6),
            "encoder_mask": torch.ones(1, 4),
            "context": torch.randn(1, 5, 4),
        }
        output, gates = dynamic_rollout(
            _ZeroDecoder(), _ConstantController(0.0), pair, 0, noise
        )
        self.assertTrue(torch.equal(output, noise))
        self.assertEqual((7, 1, 5, 3), gates.shape)

    def test_condition_pool_ignores_padding(self) -> None:
        """Masked encoder tokens do not affect the controller condition."""
        encoder = torch.tensor([[[1.0], [3.0], [99.0]]])
        pooled = pool_condition(encoder, torch.tensor([[1, 1, 0]]))
        self.assertEqual(2.0, pooled.item())

    def test_budget_counts_all_injection_steps(self) -> None:
        """The regularizer constrains cumulative rather than per-step injection."""
        gates = torch.full((7, 1, 4, 3), 0.01)
        loss, terms = dynamic_regularization(gates, total_budget=0.07)
        self.assertAlmostEqual(0.0, terms["budget"].item(), places=6)
        self.assertAlmostEqual(0.0, loss.item(), places=6)


if __name__ == "__main__":
    unittest.main()
