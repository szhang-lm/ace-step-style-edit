"""Small network for allocating source-retention strength over audio latents."""

import torch
from torch import nn


class LatentNoiseAllocator(nn.Module):
    """Predict continuous source-retention weights from VAE latents.

    The temporal derivative is included so the allocator can detect transitions
    without requiring an ASR boundary detector at inference time.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 48,
        output_dim: int = 1,
        condition_dim: int = 0,
        condition_features: int = 16,
    ) -> None:
        """Build the allocator for ``latent_dim`` input channels."""
        super().__init__()
        self.condition_projection = (
            nn.Linear(condition_dim, condition_features) if condition_dim else None
        )
        input_dim = latent_dim * 2 + (condition_features if condition_dim else 0)
        self.network = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=7, padding=3),
            nn.GroupNorm(4, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GroupNorm(4, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, output_dim, kernel_size=1),
        )

    def logits(
        self,
        latents: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return frame logits for latents shaped ``[batch, time, channels]``."""
        if latents.ndim != 3:
            raise ValueError("latents must have shape [batch, time, channels]")
        delta = torch.diff(latents, dim=1, prepend=latents[:, :1])
        features = [latents, delta]
        if self.condition_projection is not None:
            if condition is None or condition.ndim != 2:
                raise ValueError("condition must have shape [batch, channels]")
            projected = self.condition_projection(condition)
            features.append(projected[:, None, :].expand(-1, latents.shape[1], -1))
        elif condition is not None:
            raise ValueError("condition was provided but condition_dim is zero")
        features = torch.cat(features, dim=-1).transpose(1, 2)
        return self.network(features).transpose(1, 2)

    def forward(
        self,
        latents: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return continuous source-retention weights in ``[0, 1]``."""
        return torch.sigmoid(self.logits(latents, condition))


def shift_logits_to_mean(
    logits: torch.Tensor,
    target_mean: float,
    iterations: int = 48,
) -> torch.Tensor:
    """Shift logits so their sigmoid has a requested global mean."""
    if not 0.0 < target_mean < 1.0:
        raise ValueError("target_mean must be strictly between zero and one")
    low, high = -30.0, 30.0
    for _ in range(iterations):
        middle = (low + high) / 2.0
        if torch.sigmoid(logits + middle).mean().item() < target_mean:
            low = middle
        else:
            high = middle
    return torch.sigmoid(logits + (low + high) / 2.0)


def top_budget_mask(scores: torch.Tensor, target_mean: float) -> torch.Tensor:
    """Convert continuous scores to a binary mask with a fixed frame budget."""
    if not 0.0 < target_mean < 1.0:
        raise ValueError("target_mean must be strictly between zero and one")
    count = max(1, min(scores.numel() - 1, round(scores.numel() * target_mean)))
    selected = torch.topk(scores.flatten(), k=count).indices
    mask = torch.zeros_like(scores).flatten()
    mask[selected] = 1.0
    return mask.reshape_as(scores)


def shift_logits_to_frame_means(
    logits: torch.Tensor,
    target_means: torch.Tensor,
    iterations: int = 48,
) -> torch.Tensor:
    """Shift every frame's feature logits to preserve its temporal budget."""
    if logits.ndim != 2 or target_means.shape != logits.shape[:1]:
        raise ValueError("expected logits [time, channels] and target_means [time]")
    if torch.any((target_means <= 0.0) | (target_means >= 1.0)):
        raise ValueError("all frame means must be strictly between zero and one")
    low = torch.full_like(target_means[:, None], -30.0)
    high = torch.full_like(target_means[:, None], 30.0)
    for _ in range(iterations):
        middle = (low + high) / 2.0
        current = torch.sigmoid(logits + middle).mean(dim=-1, keepdim=True)
        low = torch.where(current < target_means[:, None], middle, low)
        high = torch.where(current < target_means[:, None], high, middle)
    return torch.sigmoid(logits + (low + high) / 2.0)
