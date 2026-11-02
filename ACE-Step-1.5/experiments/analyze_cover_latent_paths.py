"""Compare real-cover latent geometry with ACE denoising trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from loguru import logger

from experiments.dynamic_controller_rollout import TURBO_SCHEDULE, predict_velocity
from experiments.paired_allocator_setup import initialize_handler


def parse_args() -> argparse.Namespace:
    """Read the cached corpus index and analysis settings."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--chunk-frames", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261018)
    return parser.parse_args()


def _cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    """Return flattened cosine similarity in float precision."""
    first = first.float().reshape(-1)
    second = second.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(first, second, dim=0))


def _mse(first: torch.Tensor, second: torch.Tensor) -> float:
    """Return mean squared error in float precision."""
    return float((first.float() - second.float()).square().mean())


def _smooth(latent: torch.Tensor, width: int = 21) -> torch.Tensor:
    """Low-pass a latent over time to expose slowly varying song structure."""
    pooled = torch.nn.functional.avg_pool1d(latent.transpose(1, 2), width, 1, width // 2)
    return pooled.transpose(1, 2)[:, :latent.shape[1]]


def _retrieval(sources: list[torch.Tensor], targets: list[torch.Tensor]) -> dict[str, float]:
    """Measure whether each source retrieves its paired cover among all covers."""
    ranks = []
    for index, source in enumerate(sources):
        scores = [_cosine(source, target) for target in targets]
        ranks.append(1 + sum(score > scores[index] for score in scores))
    ordered = sorted(ranks)
    return {"mean_rank": sum(ranks) / len(ranks), "median_rank": ordered[len(ranks) // 2],
            "top_1": sum(rank == 1 for rank in ranks),
            "top_10": sum(rank <= 10 for rank in ranks)}


def _load(record: dict[str, object], device: torch.device | str) -> dict[str, torch.Tensor]:
    """Load one cached cover pair onto a selected device."""
    pair = torch.load(str(record["cache"]), map_location="cpu", weights_only=True)
    return {name: value.to(device) for name, value in pair.items()}


def corpus_geometry(records: list[dict[str, object]]) -> dict[str, object]:
    """Compare matched clean latents against every non-matching cyclic pairing."""
    pairs = [_load(record, "cpu") for record in records]
    sources = [pair["source"] for pair in pairs]
    targets = [pair["target"] for pair in pairs]
    matched_cos = [_cosine(source, target) for source, target in zip(sources, targets)]
    matched_mse = [_mse(source, target) for source, target in zip(sources, targets)]
    mismatched_cos, mismatched_mse = [], []
    for offset in range(1, len(records)):
        for index, source in enumerate(sources):
            target = targets[(index + offset) % len(targets)]
            mismatched_cos.append(_cosine(source, target))
            mismatched_mse.append(_mse(source, target))
    smoothed_sources = [_smooth(source) for source in sources]
    smoothed_targets = [_smooth(target) for target in targets]
    smooth_matched = [_cosine(a, b) for a, b in zip(smoothed_sources, smoothed_targets)]
    smooth_mismatched = [_cosine(smoothed_sources[i], smoothed_targets[(i + offset) % len(records)])
                         for offset in range(1, len(records)) for i in range(len(records))]
    return {
        "pair_count": len(records),
        "matched_cosine": sum(matched_cos) / len(matched_cos),
        "mismatched_cosine": sum(mismatched_cos) / len(mismatched_cos),
        "cosine_gap": sum(matched_cos) / len(matched_cos)
        - sum(mismatched_cos) / len(mismatched_cos),
        "matched_mse": sum(matched_mse) / len(matched_mse),
        "mismatched_mse": sum(mismatched_mse) / len(mismatched_mse),
        "mse_ratio": (sum(matched_mse) / len(matched_mse))
        / (sum(mismatched_mse) / len(mismatched_mse)),
        "smoothed_cosine_gap": sum(smooth_matched) / len(smooth_matched)
        - sum(smooth_mismatched) / len(smooth_mismatched),
        "raw_retrieval": _retrieval(sources, targets),
        "smoothed_retrieval": _retrieval(smoothed_sources, smoothed_targets),
    }


def _step_metrics(
    state: torch.Tensor,
    velocity: torch.Tensor,
    noise: torch.Tensor,
    target: torch.Tensor,
    shuffled: torch.Tensor,
    timestep: float,
) -> dict[str, float]:
    """Measure one model step against matched and shuffled target paths."""
    matched_path = timestep * noise + (1.0 - timestep) * target
    expanded_noise = noise.expand_as(shuffled)
    shuffled_path = timestep * expanded_noise + (1.0 - timestep) * shuffled
    predicted_clean = state - timestep * velocity
    matched_velocity = noise - target
    shuffled_velocity = noise - shuffled
    return {
        "timestep": timestep,
        "state_mse_matched": _mse(state, matched_path),
        "state_mse_shuffled": _mse(state, shuffled_path),
        "clean_mse_matched": _mse(predicted_clean, target),
        "clean_mse_shuffled": _mse(predicted_clean.expand_as(shuffled), shuffled),
        "velocity_cosine_matched": _cosine(velocity, matched_velocity),
        "velocity_cosine_shuffled": _cosine(velocity.expand_as(shuffled), shuffled_velocity),
    }


@torch.no_grad()
def denoising_geometry(
    records: list[dict[str, object]], chunk_frames: int, seed: int
) -> list[dict[str, float]]:
    """Run frozen ACE trajectories and aggregate correct-vs-shuffled metrics."""
    handler = initialize_handler()
    decoder = handler.model.decoder.eval()
    device = next(decoder.parameters()).device
    pairs = [_load(record, device) for record in records]
    rows: list[list[dict[str, float]]] = []
    for index, pair in enumerate(pairs):
        source, target = pair["source"], pair["target"]
        start = max(0, (source.shape[1] - chunk_frames) // 2)
        target = target[:, start:start + chunk_frames]
        shuffled = torch.cat([other["target"][:, start:start + chunk_frames]
                              for other_index, other in enumerate(pairs)
                              if other_index != index])
        generator = torch.Generator(device="cpu").manual_seed(seed + index)
        noise = torch.randn(target.shape, generator=generator).to(target)
        state = noise
        trace = []
        for step, current in enumerate(TURBO_SCHEDULE):
            velocity = predict_velocity(decoder, state, pair, start, current)
            trace.append(_step_metrics(state, velocity, noise, target, shuffled, current))
            following = TURBO_SCHEDULE[step + 1] if step + 1 < len(TURBO_SCHEDULE) else 0.0
            state = state - (current - following) * velocity
        trace.append({"timestep": 0.0, "state_mse_matched": _mse(state, target),
                      "state_mse_shuffled": _mse(state, shuffled),
                      "clean_mse_matched": _mse(state, target),
                      "clean_mse_shuffled": _mse(state, shuffled),
                      "velocity_cosine_matched": 0.0,
                      "velocity_cosine_shuffled": 0.0})
        rows.append(trace)
        logger.info("analyzed {}/{}: {}", index + 1, len(pairs), records[index]["song"])
    return [
        {key: sum(trace[step][key] for trace in rows) / len(rows)
         for key in rows[0][step]}
        for step in range(len(rows[0]))
    ]


def main() -> None:
    """Write corpus-level and model-path evidence to one JSON report."""
    args = parse_args()
    records = json.loads(args.index.read_text(encoding="utf-8"))
    selected = [record for record in records if record["split"] == args.split]
    if len(selected) < 2:
        raise ValueError("Path analysis requires at least two records")
    report = {
        "all_corpus_clean_geometry": corpus_geometry(records),
        "trajectory_split": args.split,
        "trajectory_pair_count": len(selected),
        "trajectory": denoising_geometry(selected, args.chunk_frames, args.seed),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("wrote {}", args.output)


if __name__ == "__main__":
    main()
