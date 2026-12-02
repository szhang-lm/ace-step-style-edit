"""Reuse CLAP and chroma measurements; save proxies without asserting exact control."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/style_edit_agent_matplotlib")
sys.path.insert(0, str(ROOT / "ACE-Step-1.5/experiments"))


def main():
    """Use independently phrased genre texts and score detailed requests separately."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=HERE / "pilot")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--full-windows", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid score shard")
    import numpy as np
    import torch
    from evaluate_nonuniform_noise import ClapEmbedder, load_audio, to_mono_48k
    from summarize_oracle_multisong import chroma_distance
    torch.set_num_threads(2)
    torch.manual_seed(20261201)
    model = ClapEmbedder(device=args.device)
    prompts = {genre: f"A song performed in {genre} style."
               for genre in ("jazz", "rock", "folk", "electronic", "classical", "blues")}
    text_vectors, audio_vectors = {}, {}

    def text_vector(text):
        if text not in text_vectors:
            inputs = model.processor(text=[text], return_tensors="pt")
            with torch.no_grad():
                vector = model.model.get_text_features(
                    **{k: v.to(model.device) for k, v in inputs.items()})[0].float().cpu().numpy()
            text_vectors[text] = vector / (np.linalg.norm(vector) + 1e-12)
        return text_vectors[text]

    def audio_vector(path):
        if path not in audio_vectors:
            # CLAP chooses a random crop for long clips. Bind the crop RNG to file
            # content, so the same WAV always receives the same objective score.
            crop_seed = int(hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8], 16)
            previous_rng = np.random.get_state()
            np.random.seed(crop_seed)
            try:
                audio = to_mono_48k(*load_audio(Path(path)))
                if args.full_windows:
                    window = 10 * 48000
                    starts = list(range(0, len(audio), window))
                    if len(starts) > 1 and len(audio) - starts[-1] < window // 2:
                        starts[-1] = max(0, len(audio) - window)
                    vectors = [model.embed(audio[start:start + window]) for start in dict.fromkeys(starts)]
                    vector = np.stack([v / (np.linalg.norm(v) + 1e-12) for v in vectors]).mean(0)
                else:
                    vector = model.embed(audio)
            finally:
                np.random.set_state(previous_rng)
            audio_vectors[path] = vector / (np.linalg.norm(vector) + 1e-12)
        return audio_vectors[path]

    all_rows = json.loads((args.output_dir / "generation.json").read_text())["rows"]
    songs = list(dict.fromkeys(row["song"] for row in all_rows))
    sources = {r["song"]: r["source"] for r in all_rows}
    rows = all_rows[args.shard_index::args.shard_count]
    suffix = f"_shard{args.shard_index}" if args.shard_count > 1 else ""
    prefix = "acoustic_full_windows" if args.full_windows else "acoustic_scores"
    result_path = args.output_dir / f"{prefix}{suffix}.json"
    results = []
    for row in rows:
        features = audio_vector(row["wav"])
        source_features = audio_vector(row["source"])
        scores = {genre: float(features @ text_vector(text)) for genre, text in prompts.items()}
        source_scores = {genre: float(source_features @ text_vector(text))
                         for genre, text in prompts.items()}
        genre = row["genre"]
        record = {"job_id": row["job_id"], "genre_scores": scores,
                  "genre_score": scores[genre], "original_genre_score": source_scores[genre],
                  "genre_gain": scores[genre] - source_scores[genre],
                  "genre_margin": scores[genre] - max(v for k, v in scores.items() if k != genre),
                  "chroma_similarity": 1 - chroma_distance(Path(row["source"]), Path(row["wav"])),
                  "measurement_status": "uncalibrated_proxies"}
        record["clap_crop_protocol"] = "full_10s_windows_mean_v1" if args.full_windows else "file_sha256_seed_v1"
        record["audio_sha256"] = hashlib.sha256(Path(row["wav"]).read_bytes()).hexdigest()
        if len(songs) > 1:
            wrong = sources[songs[(songs.index(row["song"]) + 1) % len(songs)]]
            wrong_similarity = 1 - chroma_distance(Path(wrong), Path(row["wav"]))
            record["chroma_identity_margin"] = record["chroma_similarity"] - wrong_similarity
        semantic = row["requirements"]
        descriptors = {f"{field}:{i}": text for field in (
            "style_attributes", "instrument_preferences", "rhythm_preferences", "avoid")
            for i, text in enumerate(semantic[field])}
        record["attribute_scores"] = {key: float(features @ text_vector(f"Music with {text}."))
                                      for key, text in descriptors.items()}
        results.append(record)
        result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(row["song"], row["request_id"], row["arm"], record["genre_gain"], flush=True)


if __name__ == "__main__":
    main()
