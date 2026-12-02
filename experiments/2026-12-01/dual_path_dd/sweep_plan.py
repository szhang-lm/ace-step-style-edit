"""Plan native and source-injection controls without importing GPU libraries."""

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ACE = ROOT / "ACE-Step-1.5"
CAPTIONS = {
    "jazz": "jazz cover, swing feel, piano, upright bass, brushed drums, warm vocals",
    "rock": "hard rock cover, distorted electric guitars, heavy drums, powerful vocals",
}


def csv_values(text, convert):
    """Parse nonempty, nonduplicated CLI values."""
    values = [convert(value.strip()) for value in text.split(",")]
    if not values or len(set(values)) != len(values):
        raise ValueError("Empty or duplicate values")
    return values


def native_execution(cns, acs):
    """Mirror the local eight-step, shift-three Euler schedule and truncation."""
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (cns, acs)):
        raise ValueError("Native strengths must be finite values in [0, 1]")
    schedule = [3 * t / (1 + 2 * t) for t in (1 - i / 8 for i in range(8))]
    start = schedule.index(min(schedule, key=lambda t: abs(t - (1 - cns)))) if cns else 0
    remaining = schedule[start:]
    return {"expected_schedule": remaining, "expected_nfe": len(remaining),
            "expected_cover_steps": int(len(remaining) * acs),
            "initial_source_fraction": 1 - remaining[0]}


def configurations(cns_values, acs_values, gates, scales, checkpoint):
    """Collapse identical native execution, keeping every requested alias."""
    native = {}
    for cns in cns_values:
        for acs in acs_values:
            execution = native_execution(cns, acs)
            key = (tuple(execution["expected_schedule"]), execution["expected_cover_steps"])
            alias = {"cover_noise_strength": cns, "audio_cover_strength": acs}
            if key not in native:
                native[key] = {"arm": f"native_cns{cns:g}_acs{acs:g}", "method": "native",
                               **alias, **execution, "aliases": []}
            native[key]["aliases"].append(alias)
    result = list(native.values())
    for gate in gates:
        if not math.isfinite(gate) or not 0 <= gate <= 1:
            raise ValueError("Uniform gates must be in [0, 1]")
        result.append({"arm": f"uniform_g{gate:g}", "method": "uniform", "gate": gate})
    if checkpoint:
        for scale in scales:
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("Learned gate scales must be finite and positive")
            result.append({"arm": f"learned_s{scale:g}", "method": "learned", "scale": scale,
                           "checkpoint": str(checkpoint.resolve())})
    for config in result:
        if config["method"] != "native":
            config.update(cover_noise_strength=0.0, audio_cover_strength=1.0,
                          **native_execution(0.0, 1.0))
    return result


def parser():
    """Define a small diagnostic and an optional recovered controller."""
    result = argparse.ArgumentParser()
    result.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    result.add_argument("--manifest", type=Path,
                        default=ACE / "experiments/data/covers80_dynamic/manifest_asr.json")
    result.add_argument("--songs", default="Time,The_Boxer,We_Can_Work_It_Out")
    result.add_argument("--genres", default="jazz,rock")
    result.add_argument("--seeds", default="20261125,20261126")
    result.add_argument("--cns", default="0,0.2,0.4,0.6")
    result.add_argument("--acs", default="0,0.25,0.5,1")
    result.add_argument("--uniform-gates", default="0.1,0.2,0.3")
    result.add_argument("--learned-scales", default="0.5,0.75,1")
    result.add_argument("--checkpoint", type=Path)
    result.add_argument("--plan", type=Path, help="Prepared DD plan; overrides sweep configuration")
    result.add_argument("--reference", choices=("source", "none"), default="source")
    result.add_argument("--gpu", type=int, default=0)
    result.add_argument("--shard-index", type=int, default=0)
    result.add_argument("--shard-count", type=int, default=1)
    result.add_argument("--run", action="store_true")
    return result


def build_plan(args):
    """Validate actual paths and retain hashes before any model is loaded."""
    if not 0 <= args.shard_index < args.shard_count or args.gpu < 0:
        raise ValueError("Invalid shard or GPU index")
    checkpoint_hash = None
    if args.checkpoint:
        checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    configs = configurations(csv_values(args.cns, float), csv_values(args.acs, float),
                             csv_values(args.uniform_gates, float),
                             csv_values(args.learned_scales, float), args.checkpoint)
    records = {p["song"]: p for p in json.loads(args.manifest.read_text())["pairs"]}
    seeds, genres = csv_values(args.seeds, int), csv_values(args.genres, str)
    if any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be explicit nonnegative integers")
    rows = []
    for song in csv_values(args.songs, str):
        record = records[song]
        source = ACE / record["version_a"]
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        for genre in genres:
            for seed in seeds:
                for config in configs:
                    row = {**config, "song": song, "genre": genre, "seed": seed,
                           "source": str(source), "source_sha256": source_hash,
                           "lyrics": record["transcript_a"], "caption": CAPTIONS[genre],
                           "reference_audio": str(source) if args.reference == "source" else None,
                           "dcw_enabled": False, "steps": 8, "shift": 3.0,
                           "duration_requested": 20.0, "checkpoint_sha256": checkpoint_hash}
                    row["job_id"] = hashlib.sha256(
                        json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
                    rows.append(row)
    return {"protocol": "native_cover_tradeoff_v1", "rows": rows,
            "outputs_planned": len(rows), "checkpoint_loaded": False,
            "learned_arm_planned": bool(args.checkpoint),
            "limitations": ["Historical automatic lyrics are not human ground truth.",
                            "This is a new common runtime, not exact old-checkpoint reproduction.",
                            "Native truncation changes NFE; do not call this equal-NFE.",
                            "Scaled learned gates are inference-only, not retrained budgets.",
                            "Without recovered weights no learned-method conclusion is possible."]}
