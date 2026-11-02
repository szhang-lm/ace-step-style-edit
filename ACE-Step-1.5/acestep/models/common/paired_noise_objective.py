"""Paired objective primitives for learning non-uniform source retention."""

import torch
import torch.nn.functional as F


def make_retained_start(
    source: torch.Tensor,
    noise: torch.Tensor,
    retention: torch.Tensor,
    retained_timestep: float,
) -> torch.Tensor:
    """Blend pure noise toward the matched noisy source path cell by cell."""
    source_path = retained_timestep * noise + (1.0 - retained_timestep) * source
    return torch.lerp(noise, source_path, retention)


def paired_flow_loss(
    predicted_velocity: torch.Tensor,
    noise: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Measure frozen-DiT velocity error against the paired target audio."""
    return F.mse_loss(predicted_velocity.float(), (noise - target).float())


def paired_reconstruction_loss(
    generated: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Measure final latent reconstruction error against the paired target."""
    return F.mse_loss(generated.float(), target.float())


def allocator_regularization(
    retention: torch.Tensor,
    budget: float,
    budget_weight: float,
    smoothness_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Constrain mean source retention and discourage abrupt temporal changes."""
    budget_loss = (retention.mean() - budget).square()
    smoothness = (retention[:, 1:] - retention[:, :-1]).abs().mean()
    total = budget_weight * budget_loss + smoothness_weight * smoothness
    return total, {"budget": budget_loss, "smoothness": smoothness}
