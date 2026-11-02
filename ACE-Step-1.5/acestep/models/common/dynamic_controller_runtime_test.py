"""Tests for opt-in dynamic-controller inference helpers."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from acestep.models.common.dynamic_controller_runtime import (
    CONTROLLER_PATH_ENV,
    apply_dynamic_injection,
    load_dynamic_controller_from_env,
    pool_runtime_condition,
)
from acestep.models.common.dynamic_noise_controller import DynamicNoiseController


class DynamicControllerRuntimeTest(unittest.TestCase):
    """Verify disabled, loaded, and injection behavior."""

    def test_unset_environment_is_noop(self) -> None:
        """Stock ACE does not allocate a controller unless explicitly enabled."""
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(load_dynamic_controller_from_env(torch.zeros(1, 2, 4), 6))

    def test_checkpoint_loads_from_environment(self) -> None:
        """A compatible checkpoint reconstructs the trained architecture."""
        config = {"latent_dim": 4, "condition_dim": 6, "hidden_dim": 16,
                  "layers": 1, "heads": 4, "time_dim": 8}
        model = DynamicNoiseController(**config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "controller.pt"
            torch.save({"config": config, "model": model.state_dict()}, path)
            with patch.dict(os.environ, {CONTROLLER_PATH_ENV: str(path)}):
                loaded = load_dynamic_controller_from_env(torch.zeros(1, 2, 4), 6)
        self.assertIsInstance(loaded, DynamicNoiseController)

    def test_full_gate_moves_to_source_path(self) -> None:
        """A unit gate exactly selects the matched source forward path."""
        class FullGate(torch.nn.Module):
            def forward(self, current: torch.Tensor, *_: object) -> torch.Tensor:
                return torch.ones_like(current)

        current = torch.randn(1, 3, 4)
        source = torch.randn_like(current)
        noise = torch.randn_like(current)
        output, gate = apply_dynamic_injection(
            FullGate(), current, source, noise, torch.randn(1, 6), 0.25
        )
        self.assertTrue(torch.allclose(output, 0.25 * noise + 0.75 * source))
        self.assertTrue(torch.equal(gate, torch.ones_like(gate)))

    def test_pooling_ignores_padding(self) -> None:
        """Runtime conditioning matches the training-time masked pooling."""
        encoder = torch.tensor([[[1.0], [3.0], [99.0]]])
        pooled = pool_runtime_condition(encoder, torch.tensor([[1, 1, 0]]))
        self.assertEqual(2.0, pooled.item())


if __name__ == "__main__":
    unittest.main()
