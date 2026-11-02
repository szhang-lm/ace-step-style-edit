"""Opt-in inference support for a trained dynamic noise controller."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

from acestep.models.common.dynamic_noise_controller import DynamicNoiseController


CONTROLLER_PATH_ENV = "ACESTEP_DYNAMIC_NOISE_CONTROLLER"


def load_dynamic_controller_from_env(
    source: torch.Tensor,
    condition_dim: int,
) -> Optional[DynamicNoiseController]:
    """Load the optional trained controller, returning ``None`` when disabled."""
    raw_path = os.environ.get(CONTROLLER_PATH_ENV, "").strip()
    if not raw_path:
        return None
    path = Path(raw_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"dynamic controller checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["latent_dim"] != source.shape[-1]:
        raise ValueError("dynamic controller latent width does not match ACE latents")
    if config["condition_dim"] != condition_dim:
        raise ValueError("dynamic controller condition width does not match ACE encoder")
    model = DynamicNoiseController(**config)
    model.load_state_dict(checkpoint["model"])
    return model.to(device=source.device, dtype=torch.float32).eval()


def pool_runtime_condition(
    encoder: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Pool valid target-style tokens for the controller."""
    weights = attention_mask.to(encoder.dtype).unsqueeze(-1)
    return (encoder * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


@torch.no_grad()
def apply_dynamic_injection(
    controller: DynamicNoiseController,
    current: torch.Tensor,
    source: torch.Tensor,
    noise: torch.Tensor,
    condition: torch.Tensor,
    timestep: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict and apply one dynamic source-path injection after a sampler step."""
    time = torch.full(
        (current.shape[0],), timestep, device=current.device, dtype=torch.float32
    )
    gate = controller(
        current.float(), source.float(), time, condition.float()
    ).to(current.dtype)
    source_path = timestep * noise + (1.0 - timestep) * source
    return torch.lerp(current, source_path, gate), gate
