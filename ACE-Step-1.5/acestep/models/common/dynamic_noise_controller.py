"""Timestep-aware controller for dynamic source-path retention."""

from __future__ import annotations

import math

import torch
from torch import nn


def timestep_embedding(
    timestep: torch.Tensor,
    width: int,
    max_period: float = 10_000.0,
) -> torch.Tensor:
    """Encode scalar diffusion timesteps as sinusoidal feature vectors."""
    if timestep.ndim != 1:
        raise ValueError("timestep must have shape [batch]")
    half = width // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=timestep.device, dtype=timestep.dtype)
        / max(half - 1, 1)
    )
    angles = timestep[:, None] * frequencies[None] * max_period
    embedding = torch.cat([angles.cos(), angles.sin()], dim=-1)
    if width % 2:
        embedding = torch.nn.functional.pad(embedding, (0, 1))
    return embedding


class DynamicNoiseController(nn.Module):
    """Predict a time-by-channel source-path injection gate at every sampler step."""

    def __init__(
        self,
        latent_dim: int = 64,
        condition_dim: int = 0,
        hidden_dim: int = 256,
        layers: int = 4,
        heads: int = 8,
        time_dim: int = 64,
    ) -> None:
        """Build a globally contextual controller for ACE latent sequences."""
        super().__init__()
        self.latent_dim = latent_dim
        self.time_dim = time_dim
        input_dim = latent_dim * 3 + time_dim
        self.condition_projection = (
            nn.Linear(condition_dim, hidden_dim) if condition_dim else None
        )
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            enable_nested_tensor=False,
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, latent_dim)

    def logits(
        self,
        current: torch.Tensor,
        source: torch.Tensor,
        timestep: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return unbounded injection logits for one denoising step."""
        if current.ndim != 3 or source.shape != current.shape:
            raise ValueError("current and source must share shape [batch, time, channels]")
        if current.shape[-1] != self.latent_dim:
            raise ValueError(f"expected {self.latent_dim} latent channels")
        if timestep.shape != current.shape[:1]:
            raise ValueError("timestep must have shape [batch]")
        source_delta = torch.diff(source, dim=1, prepend=source[:, :1])
        time = timestep_embedding(timestep.to(current.dtype), self.time_dim)
        time = time[:, None, :].expand(-1, current.shape[1], -1)
        hidden = self.input_projection(
            torch.cat([current, source, source_delta, time], dim=-1)
        )
        if self.condition_projection is not None:
            if condition is None or condition.ndim != 2:
                raise ValueError("condition must have shape [batch, channels]")
            hidden = hidden + self.condition_projection(condition)[:, None, :]
        elif condition is not None:
            raise ValueError("condition provided to an unconditional controller")
        hidden = self.transformer(hidden)
        return self.output_projection(self.output_norm(hidden))

    def forward(
        self,
        current: torch.Tensor,
        source: torch.Tensor,
        timestep: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return continuous source-path injection strengths in ``[0, 1]``."""
        return torch.sigmoid(self.logits(current, source, timestep, condition))
