#!/usr/bin/env python3
"""Probe whether MERT layers retain song content across cover/style changes."""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, Wav2Vec2FeatureExtractor


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "checkpoints" / "MERT-v1-95M"
OUT_DIR = ROOT / "experiments" / "data" / "mert_content_probe"

FILES = {
    "cn_source": ROOT / "experiments/data/chinese_path_probe/source.wav",
    "cn_jazz": ROOT / "experiments/data/chinese_path_probe/target_jazz.wav",
    "enjoy_source": ROOT.parent / "答辩材料/路径修正试听/enjoy_00_source.wav",
    "enjoy_cover": ROOT.parent / "答辩材料/路径修正试听/enjoy_01_real_cover.wav",
    "faith_source": ROOT.parent / "答辩材料/路径修正试听/faith_00_source.wav",
    "faith_cover": ROOT.parent / "答辩材料/路径修正试听/faith_01_real_cover.wav",
    "myheart_source": ROOT.parent / "答辩材料/路径修正试听/myheart_00_source.wav",
    "myheart_cover": ROOT.parent / "答辩材料/路径修正试听/myheart_01_real_cover.wav",
}

REAL_PAIRS = [
    ("enjoy_source", "enjoy_cover"),
    ("faith_source", "faith_cover"),
    ("myheart_source", "myheart_cover"),
]


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a, b, dim=0).item())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    missing = [str(path) for path in FILES.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing audio files: " + ", ".join(missing))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True).to(device).eval()

    embeddings: dict[str, list[torch.Tensor]] = {}
    for name, path in FILES.items():
        wav, _ = librosa.load(path, sr=extractor.sampling_rate, mono=True, duration=20.0)
        inputs = extractor(wav, sampling_rate=extractor.sampling_rate, return_tensors="pt")
        input_values = inputs.input_values.to(device)
        with torch.inference_mode():
            outputs = model(input_values, output_hidden_states=True)
        # Global mean is deliberately used here: this probe asks whether a layer
        # provides a compact song-content descriptor, not frame-perfect alignment.
        embeddings[name] = [h[0].float().mean(dim=0).cpu() for h in outputs.hidden_states]
        print(f"encoded {name}: {path.name}")

    results = []
    names = list(FILES)
    for layer in range(len(next(iter(embeddings.values())))):
        same_scores = [cosine(embeddings[a][layer], embeddings[b][layer]) for a, b in REAL_PAIRS]
        cross_scores = []
        for a, _ in REAL_PAIRS:
            for _, b in REAL_PAIRS:
                if (a, b) not in REAL_PAIRS:
                    cross_scores.append(cosine(embeddings[a][layer], embeddings[b][layer]))
        cn_score = cosine(embeddings["cn_source"][layer], embeddings["cn_jazz"][layer])
        results.append(
            {
                "layer": layer,
                "real_cover_same_mean": float(np.mean(same_scores)),
                "real_cover_same_scores": same_scores,
                "real_cover_cross_mean": float(np.mean(cross_scores)),
                "cover_retrieval_gap": float(np.mean(same_scores) - np.mean(cross_scores)),
                "chinese_source_jazz_similarity": cn_score,
            }
        )

    ranked = sorted(results, key=lambda row: row["cover_retrieval_gap"], reverse=True)
    payload = {
        "model": "m-a-p/MERT-v1-95M",
        "device": str(device),
        "sample_rate": extractor.sampling_rate,
        "files": {name: str(path) for name, path in FILES.items()},
        "note": "Chinese jazz is a generated pseudo-cover; real-cover retrieval gap is computed only from three Covers80 pairs.",
        "layers": results,
        "ranked_layers": [row["layer"] for row in ranked],
        "best_layer": ranked[0],
    }
    output_path = OUT_DIR / "mert_layer_probe.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "top_layers": ranked[:5]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
