"""Measure held-out reference similarity without inventing target genre labels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "ACE-Step-1.5/experiments"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/style_reference_matplotlib")


def main():
    """Score generated, source, short reference and wrong-reference audio consistently."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--full-windows", action="store_true")
    args = parser.parse_args()
    import numpy as np
    import torch
    from evaluate_nonuniform_noise import ClapEmbedder, load_audio, to_mono_48k
    from summarize_oracle_multisong import chroma_distance
    torch.set_num_threads(2)
    torch.manual_seed(20261201)
    model = ClapEmbedder(device=args.device)
    rows = json.loads((args.output_dir / "generation.json").read_text())["rows"]
    references = list(dict.fromkeys(r["target_style_reference"] for r in rows))
    cache = {}
    def embed(path):
        if path not in cache:
            seed = int(hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8], 16)
            rng = np.random.get_state()
            np.random.seed(seed)
            try:
                audio = to_mono_48k(*load_audio(Path(path)))
                if args.full_windows:
                    # Every <=10s window fits CLAP's input. All methods use the
                    # same window positions instead of content-dependent random crops.
                    window = 10 * 48000
                    starts = list(range(0, len(audio), window))
                    if len(starts) > 1 and len(audio) - starts[-1] < window // 2:
                        starts[-1] = max(0, len(audio) - window)
                    vectors = [model.embed(audio[start:start + window]) for start in dict.fromkeys(starts)]
                    vector = np.stack([v / (np.linalg.norm(v) + 1e-12) for v in vectors]).mean(0)
                else:
                    vector = model.embed(audio)
            finally:
                np.random.set_state(rng)
            cache[path] = vector / (np.linalg.norm(vector) + 1e-12)
        return cache[path]
    results = []
    prefix = "acoustic_full_windows" if args.full_windows else "acoustic_scores"
    path = args.output_dir / f"{prefix}_shard{args.shard_index}.json"
    for row in rows[args.shard_index::args.shard_count]:
        audio, source, reference = (embed(row[k]) for k in ("wav", "source", "target_style_reference"))
        wrong = references[(references.index(row["target_style_reference"]) + 1) % len(references)]
        similarity, original = float(audio @ reference), float(source @ reference)
        results.append({"job_id": row["job_id"], "reference_similarity": similarity,
            "original_reference_similarity": original, "reference_gain": similarity - original,
            "wrong_reference_similarity": float(audio @ embed(wrong)),
            "reference_margin": similarity - float(audio @ embed(wrong)),
            "target_audio_similarity": float(audio @ embed(row["target_audio"])),
            "chroma_similarity": 1 - chroma_distance(Path(row["source"]), Path(row["wav"])),
            "clap_crop_protocol": "full_10s_windows_mean_v1" if args.full_windows else "file_sha256_seed_v1",
            "audio_sha256": hashlib.sha256(Path(row["wav"]).read_bytes()).hexdigest(),
            "measurement_status": "uncalibrated_reference_similarity_not_pure_style_metric"})
        path.write_text(json.dumps(results, indent=2))
        print(row["song"], row["arm"], similarity, flush=True)


if __name__ == "__main__":
    main()
