"""Convert validated semantics to the existing audited ACE runner."""

import hashlib
import json
from pathlib import Path
import sys

from schema import fingerprint, validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNNER_DIR = HERE.parent / "dual_path_dd"
sys.path.insert(0, str(RUNNER_DIR))
from sweep_plan import native_execution

PROFILES = {"source_weak": 0.5, "source_medium": 0.8, "source_strong": 1.0}
INITIALIZED_PROFILES = {"original_start_17pct": 0.2, "original_start_36pct": 0.4,
                        "original_start_50pct": 0.6}
PROFILES.update({name: 1.0 for name in INITIALIZED_PROFILES})


def caption_for(requirements, extra_caption=""):
    """Keep preferences literal rather than inventing genre-specific instrumentation."""
    validate(requirements)
    if requirements["action"] != "edit":
        raise ValueError("Resolve clarification before generating")
    parts = [requirements["target_style"] + " cover"]
    for key in ("style_attributes", "instrument_preferences", "rhythm_preferences"):
        parts.extend(text.replace("_", " ") for text in requirements[key])
    parts.extend("avoid " + text.replace("_", " ") for text in requirements["avoid"])
    if "lyrics" in requirements["preserve"]:
        parts.append("retain original lyrics and their order")
    if "main_melody" in requirements["preserve"]:
        parts.append("retain the main vocal melody")
    if extra_caption:
        parts.append(extra_caption)
    return ", ".join(parts)


def make_row(requirements, song_record, seed, profile="source_medium", extra_caption="",
             target_caption=None, execution_backend="legacy"):
    """Fix seed and source, and audit actual discrete source-conditioning steps."""
    validate(requirements)
    if execution_backend not in {"legacy", "official"}:
        raise ValueError("Unsupported execution backend")
    if profile not in PROFILES:
        raise ValueError("Unsupported source-conditioning profile")
    caption = caption_for(requirements, extra_caption)
    if target_caption is not None:
        if not isinstance(target_caption, str) or not 0 < len(target_caption.strip()) <= 512:
            raise ValueError("Invalid target caption")
        caption = target_caption
        if extra_caption:
            caption += ", " + extra_caption
        if len(caption) > 512:
            raise ValueError("Corrected target caption exceeds supported length")
    source = ROOT / "ACE-Step-1.5" / song_record["version_a"]
    if not source.is_file():
        raise FileNotFoundError(source)
    acs = PROFILES[profile]
    cns = INITIALIZED_PROFILES.get(profile, 0.0)
    runner = RUNNER_DIR / "run_sweep_dual.py"
    row = {"song": song_record["song"], "genre": requirements["target_style"],
           "method": "native", "arm": profile, "source": str(source),
           "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
           "lyrics": song_record["transcript_a"], "caption": caption,
           "vocal_language": "en", "asr_language": "English", "reference_audio": str(source),
           "duration_requested": 20.0, "steps": 8, "shift": 3.0, "dcw_enabled": False,
           "cover_noise_strength": cns, "audio_cover_strength": acs, "seed": seed,
           "requirements": requirements, "requirements_sha256": fingerprint(requirements),
           "execution_profile": profile,
           "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
           **native_execution(cns, acs)}
    if execution_backend == "official":
        # This is the pinned upstream API-default baseline. Discrete schedules
        # are traced by the official runner, rather than copied from legacy shift=3.
        for key in native_execution(cns, acs):
            row.pop(key, None)
        runner = HERE / "run_official_baseline.py"
        row.update(method="official", execution_backend="official", reference_audio=None,
                   shift=1.0, dcw_enabled=None,
                   runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest())
    row["job_id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
    return row
