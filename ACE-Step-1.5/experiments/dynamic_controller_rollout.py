"""Differentiable ACE rollout with timestep-aware source-path injection."""

from __future__ import annotations

import torch
import torch.nn.functional as F


TURBO_SCHEDULE = (1.0, 0.9545454545, 0.9, 0.8333333333, 0.75, 0.6428571429, 0.5, 0.3)


def pool_condition(encoder: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool valid ACE encoder tokens into one style descriptor."""
    weights = mask.to(encoder.dtype).unsqueeze(-1)
    return (encoder * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def predict_velocity(
    decoder: torch.nn.Module,
    state: torch.Tensor,
    pair: dict[str, torch.Tensor],
    start: int,
    timestep: float,
) -> torch.Tensor:
    """Run one frozen ACE DiT evaluation for a temporal training chunk."""
    time = torch.full(
        (state.shape[0],), timestep, device=state.device, dtype=state.dtype
    )
    output = decoder(
        hidden_states=state,
        timestep=time,
        timestep_r=time,
        attention_mask=torch.ones_like(state[..., 0]),
        encoder_hidden_states=pair["encoder"],
        encoder_attention_mask=pair["encoder_mask"],
        context_latents=pair["context"][:, start:start + state.shape[1]],
        use_cache=False,
    )
    return output[0]


def dynamic_rollout(
    decoder: torch.nn.Module,
    controller: torch.nn.Module,
    pair: dict[str, torch.Tensor],
    start: int,
    noise: torch.Tensor,
    schedule: tuple[float, ...] = TURBO_SCHEDULE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the exact turbo Euler schedule and inject before each next DiT step."""
    source = pair["source"][:, start:start + noise.shape[1]]
    condition = pool_condition(pair["encoder"], pair["encoder_mask"])
    state = noise
    gates = []
    for index, current in enumerate(schedule):
        velocity = predict_velocity(decoder, state, pair, start, current)
        if index == len(schedule) - 1:
            state = state - current * velocity
            break
        following = schedule[index + 1]
        state = state - (current - following) * velocity
        timestep = torch.full(
            (state.shape[0],), following, device=state.device, dtype=state.dtype
        )
        gate = controller(
            state.float(), source.float(), timestep.float(), condition.float()
        ).to(state.dtype)
        source_path = following * noise + (1.0 - following) * source
        state = torch.lerp(state, source_path, gate)
        gates.append(gate)
    return state, torch.stack(gates)


def dynamic_regularization(
    gates: torch.Tensor,
    total_budget: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Limit cumulative injection and smooth it over time and sampler steps."""
    cumulative = gates.mean(dim=(1, 2, 3)).sum()
    budget = (cumulative - total_budget).square()
    temporal = (gates[:, :, 1:] - gates[:, :, :-1]).abs().mean()
    stepwise = (gates[1:] - gates[:-1]).abs().mean()
    total = 50.0 * budget + 0.01 * temporal + 0.01 * stepwise
    return total, {"budget": budget, "temporal": temporal, "stepwise": stepwise}


def target_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Measure final latent reconstruction against the aligned real cover."""
    return F.mse_loss(output.float(), target.float())
