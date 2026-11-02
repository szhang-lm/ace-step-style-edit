"""Generate held-out Covers80 outputs for none / uniform / MSE-controller / structure-controller.

Every arm uses the same cached conditioning and the same per-song noise, so only the
source-path injection differs. Audio is decoded with the ACE VAE for CoverHunter scoring.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from loguru import logger

from acestep.models.common.dynamic_noise_controller import DynamicNoiseController
from experiments.dynamic_controller_rollout import dynamic_rollout
from experiments.paired_allocator_setup import initialize_handler
from experiments.train_covers80_dynamic_controller import _ConstantController, _load_pair
from experiments.train_covers80_structure_controller import latent_ssm, ssm_corr


def parse_args() -> argparse.Namespace:
    """Read cache index, controller checkpoints, and output location."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--mse-controller", type=Path, required=True)
    parser.add_argument("--structure-controller", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", default="test,validation")
    parser.add_argument("--total-budget", type=float, default=0.078333333)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--extra-uniform", default="",
                        help="comma-separated per-step gates for extra uniform arms")
    parser.add_argument("--roundtrip", action="store_true",
                        help="also decode the source latent directly (pipeline sanity check)")
    parser.add_argument("--only-extra", action="store_true")
    return parser.parse_args()


def _load_controller(path: Path, device: torch.device) -> DynamicNoiseController:
    """Restore a trained controller from its portable checkpoint."""
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    model = DynamicNoiseController(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def main() -> None:
    """Roll out every arm per held-out song, decode, and save latent structure metrics."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = set(args.splits.split(","))
    records = [r for r in json.loads(args.index.read_text(encoding="utf-8"))
               if r["split"] in splits]
    handler = initialize_handler()
    decoder = handler.model.decoder.eval()
    decoder.requires_grad_(False)
    device = next(decoder.parameters()).device
    arms = {
        "none": _ConstantController(0.0),
        "uniform": _ConstantController(args.total_budget / 7.0),
        "mse_controller": _load_controller(args.mse_controller, device),
        "structure_controller": _load_controller(args.structure_controller, device),
    }
    if args.only_extra:
        arms = {}
    for value in filter(None, args.extra_uniform.split(",")):
        arms[f"uniform_{value}"] = _ConstantController(float(value))
    results = []
    for index, record in enumerate(records):
        pair = _load_pair(record, device)
        generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
        noise = torch.randn(pair["source"].shape, generator=generator).to(pair["source"])
        src_ssm = latent_ssm(pair["source"], 5)
        tgt_ssm = latent_ssm(pair["target"], 5)
        entry = {"song": record["song"], "split": record["split"], "arms": {}}
        for name, controller in arms.items():
            with torch.no_grad():
                output, gates = dynamic_rollout(decoder, controller, pair, 0, noise)
            entry["arms"][name] = _decode_arm(handler, output, gates, record, name,
                                              src_ssm, tgt_ssm, args)
        if args.roundtrip:
            entry["arms"]["vae_roundtrip"] = _decode_arm(
                handler, pair["source"], torch.zeros(1, 1, 1, 1), record,
                "vae_roundtrip", src_ssm, tgt_ssm, args)
        results.append(entry)
        logger.info("[{}/{}] {} {}", index + 1, len(records), record["song"],
                    {k: round(v["ssm_corr_source"], 3) for k, v in entry["arms"].items()})
        del pair
    name = "generation_extra.json" if args.only_extra else "generation.json"
    (args.output_dir / name).write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def _decode_arm(handler, output, gates, record, name, src_ssm, tgt_ssm, args) -> dict:
    """Decode one arm to audio and record its latent-structure metrics."""
    out_ssm = latent_ssm(output, 5)
    wavs, _, _ = handler._decode_generate_music_pred_latents(
        output, None, False, {"total_time_cost": 0.0})
    path = args.output_dir / record["song"] / f"{name}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wavs[0].cpu().numpy().T, handler.sample_rate)
    return {
        "wav": str(path),
        "gate_sum": gates.mean(dim=(1, 2, 3)).sum().item(),
        "ssm_corr_source": ssm_corr(out_ssm, src_ssm).item(),
        "ssm_corr_cover": ssm_corr(out_ssm, tgt_ssm).item(),
    }


if __name__ == "__main__":
    main()
