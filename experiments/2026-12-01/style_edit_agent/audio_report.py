"""Build a complete checklist from actual measurements and optional reviewed judgements."""

from feedback import validate_report
from schema import fingerprint
from source_audio import audio_hash


def build_report(row, acoustic, lyrics, reviewed=None):
    """Keep uncalibrated proxies as evidence, not automatic success labels."""
    requirements = row["requirements"]
    checks = [
        {"id": "target_style", "status": "insufficient_evidence",
         "evidence": {"clap_genre_scores": acoustic["genre_scores"],
                      "genre_margin": acoustic["genre_margin"], "genre_gain": acoustic["genre_gain"],
                      "note": "CLAP threshold has not been human-calibrated."}}]
    if "lyrics" in requirements["preserve"]:
        checks.append({"id": "lyrics", "status": "insufficient_evidence",
            "evidence": {"asr_text": lyrics["text"], "reference": row["lyrics"],
                         "coverage": lyrics["coverage"],
                         "note": "Reference lyrics and singing ASR need manual validation."}})
    if "main_melody" in requirements["preserve"]:
        checks.append({"id": "main_melody", "status": "insufficient_evidence",
            "evidence": {"chroma_similarity": acoustic["chroma_similarity"],
                         "note": "Mixed-audio chroma does not establish main-vocal melody retention."}})
    for field in ("style_attributes", "instrument_preferences", "rhythm_preferences", "avoid"):
        for i, text in enumerate(requirements[field]):
            key = f"{field}:{i}"
            checks.append({"id": key, "status": "insufficient_evidence",
                "evidence": {"requested": text, "clap_score": acoustic["attribute_scores"][key],
                             "note": "Requires calibrated audio judgement or human review."}})
    report = {"job_id": row["job_id"], "audio_path": row["wav"],
              "audio_sha256": audio_hash(row["wav"]),
              "requirements_sha256": fingerprint(requirements), "checks": checks}
    if reviewed:
        if reviewed["job_id"] != row["job_id"] or reviewed["audio_path"] != row["wav"]:
            raise ValueError("Reviewed judgements refer to another audio")
        if reviewed["requirements_sha256"] != report["requirements_sha256"]:
            raise ValueError("Reviewed requirements do not match")
        if {c["id"] for c in reviewed["checks"]} != {c["id"] for c in checks}:
            raise ValueError("Review skipped a requirement")
        report["checks"] = reviewed["checks"]
    return validate_report(requirements, report)
