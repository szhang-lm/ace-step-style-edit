"""Bind source-audio observations to the actual file and expose unknown features."""

import hashlib
import json
import math
from pathlib import Path

FEATURES = {"style", "instruments", "rhythm", "vocals", "arrangement", "lyrics", "main_melody"}
OBSERVATION_STATUSES = {"observed", "uncertain", "not_analyzed"}


def audio_hash(path):
    """Fingerprint the actual audio bytes, not its filename or cached caption."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inspect_file(path):
    """Read real file metadata; this does not establish musical understanding."""
    import soundfile as sf
    path = Path(path).resolve(strict=True)
    info = sf.info(path)
    if info.frames < 1 or info.samplerate < 1:
        raise ValueError("Source audio is empty or has an invalid sample rate")
    return {"schema_version": "source_audio_report_v1", "source_path": str(path),
            "source_sha256": audio_hash(path), "duration_seconds": info.duration,
            "sample_rate": info.samplerate, "channels": info.channels,
            "analysis_status": "metadata_only",
            "analyzer": {"name": "soundfile_metadata", "method": "file_metadata",
                         "audio_input_used": False},
            "features": {key: {"status": "not_analyzed", "value": None,
                               "evidence": None} for key in sorted(FEATURES)},
            "segments": []}


def validate_source_report(report, source=None, require_understanding=False):
    """Validate provenance and uncertainty without asserting observation correctness."""
    if not isinstance(report, dict) or report.get("schema_version") != "source_audio_report_v1":
        raise ValueError("Invalid source-audio report version")
    if report.get("accepted_for_planning") is False:
        raise ValueError("Source report was explicitly rejected for planning")
    path = Path(report["source_path"]).resolve(strict=True)
    if source is not None and path != Path(source).resolve(strict=True):
        raise ValueError("Source report refers to another audio file")
    if report["source_sha256"] != audio_hash(path):
        raise ValueError("Source audio changed after analysis")
    duration = report["duration_seconds"]
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("Invalid audio duration")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid audio duration")
    if set(report["features"]) != FEATURES:
        raise ValueError("Source report must explicitly cover all features, including unknowns")
    for feature in report["features"].values():
        status = feature["status"]
        if status not in OBSERVATION_STATUSES:
            raise ValueError("Invalid observation status")
        if status == "not_analyzed" and (feature["value"] is not None or feature["evidence"] is not None):
            raise ValueError("Unanalyzed features must not contain invented observations")
        if status in {"observed", "uncertain"} and not feature["evidence"]:
            raise ValueError("Audio observations need evidence")
        evidence = feature["evidence"]
        basis = evidence.get("audible_basis") if isinstance(evidence, dict) else evidence
        if isinstance(basis, str) and basis.strip().lower() in {
                "audible basis", "short english description"}:
            raise ValueError("Audio evidence contains a copied prompt placeholder")
        if isinstance(evidence, dict) and evidence.get("audio_sha256", report["source_sha256"]) != report["source_sha256"]:
            raise ValueError("Observation evidence refers to another audio file")
        if status == "observed" and feature["value"] is None:
            raise ValueError("Observed feature needs a value")
    for segment in report["segments"]:
        start, end = segment["start_seconds"], segment["end_seconds"]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in (start, end)):
            raise ValueError("Invalid segment timestamps")
        if not 0 <= start < end <= duration or not segment.get("evidence"):
            raise ValueError("Segment needs evidence and valid bounds")
    if report["analysis_status"] not in {"metadata_only", "audio_understanding_report"}:
        raise ValueError("Invalid source analysis status")
    if require_understanding:
        analyzer = report["analyzer"]
        if report["analysis_status"] != "audio_understanding_report":
            raise ValueError("Only file metadata is available; source audio has not been understood")
        if analyzer.get("audio_input_used") is not True:
            raise ValueError("Analyzer must actually receive the source audio")
        if analyzer.get("method") not in {"audio_model", "human_listening", "audio_model_and_tools"}:
            raise ValueError("Need an audio model or human listening, not a filename-based description")
        if not analyzer.get("name") or not any(
                feature["status"] == "observed" for feature in report["features"].values()):
            raise ValueError("No observed musical feature in the source report")
    return report


def report_fingerprint(report):
    """Track the exact analysis version used by the planning and feedback model."""
    raw = json.dumps(report, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()
