"""Score generated controller arms with pretrained CoverHunter (never used in training).

For each held-out song: similarity of every arm's output to the original and to the real
cover, plus the rank of the correct original when the output is retrieved against all 80
Covers80 originals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.evaluate_coverhunter_covers80 import _coverhunter_api, _embed, _feature


def parse_args() -> argparse.Namespace:
    """Read CoverHunter, corpus, and generation locations."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--coverhunter-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Embed originals, covers, and generated arms; write per-song and summary metrics."""
    args = parse_args()
    PyCqt, shorter, Model, load_hparams = _coverhunter_api(args.coverhunter_root)
    extractor = PyCqt(sample_rate=16000, hop_size=0.04)
    pairs = json.loads(args.manifest.read_text(encoding="utf-8"))["pairs"]
    songs = [p["song"] for p in pairs]
    generation = json.loads(args.generation.read_text(encoding="utf-8"))
    arm_names = list(generation[0]["arms"])
    features = [_feature(args.audio_root / p["version_a"], extractor, shorter) for p in pairs]
    features += [_feature(args.audio_root / p["version_b"], extractor, shorter) for p in pairs]
    for entry in generation:
        features += [_feature(Path(entry["arms"][a]["wav"]), extractor, shorter)
                     for a in arm_names]
    hp = load_hparams(str(args.model_dir / "config/hparams.yaml"))
    model = Model(hp)
    model.load_model_parameters(str(args.model_dir / "pt_model"), device="cpu")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device).eval()
    lengths = {f.shape[0] for f in features}
    if len(lengths) > 1:
        frames = min(lengths)
        features = [f[:frames] for f in features]
    embeddings = _embed(model, features, 16, device)
    count = len(pairs)
    originals, covers = embeddings[:count], embeddings[count:2 * count]
    generated = embeddings[2 * count:].view(len(generation), len(arm_names), -1)
    per_song = []
    for g, entry in enumerate(generation):
        own = songs.index(entry["song"])
        row = {"song": entry["song"], "split": entry["split"], "arms": {}}
        for a, name in enumerate(arm_names):
            vector = generated[g, a]
            to_originals = originals @ vector
            row["arms"][name] = {
                "sim_original": float(to_originals[own]),
                "sim_real_cover": float(covers[own] @ vector),
                "rank_among_80_originals": 1 + int((to_originals > to_originals[own]).sum()),
                **{k: v for k, v in entry["arms"][name].items() if k != "wav"},
            }
        per_song.append(row)
    summary = {}
    for name in arm_names:
        values = [r["arms"][name] for r in per_song]
        ranks = [v["rank_among_80_originals"] for v in values]
        summary[name] = {
            "sim_original": float(np.mean([v["sim_original"] for v in values])),
            "sim_real_cover": float(np.mean([v["sim_real_cover"] for v in values])),
            "mean_rank": float(np.mean(ranks)),
            "top_1": sum(r == 1 for r in ranks),
            "top_5": sum(r <= 5 for r in ranks),
            "ssm_corr_source": float(np.mean([v["ssm_corr_source"] for v in values])),
            "ssm_corr_cover": float(np.mean([v["ssm_corr_cover"] for v in values])),
            "gate_sum": float(np.mean([v["gate_sum"] for v in values])),
        }
    wins = {
        name: sum(r["arms"]["structure_controller"]["sim_original"]
                  > r["arms"][name]["sim_original"] for r in per_song)
        for name in arm_names if name != "structure_controller"
    } if "structure_controller" in arm_names else {}
    report = {"songs": len(per_song), "summary": summary,
              "structure_wins_on_sim_original": wins, "per_song": per_song}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "wins": wins}, indent=2))


if __name__ == "__main__":
    main()
