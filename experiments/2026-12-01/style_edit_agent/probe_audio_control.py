"""Check whether the real audio model hallucinates singing on a noise control."""

import argparse
import json
from pathlib import Path

from audio_understanding import AudioUnderstanding
from source_audio import audio_hash, validate_source_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    report = json.loads(args.source_report.read_text())
    validate_source_report(report, require_understanding=True)
    if args.output_dir.exists():
        raise FileExistsError("Use a new control directory")
    args.output_dir.mkdir(parents=True)
    import numpy as np
    import soundfile as sf
    samples, rate = sf.read(report["source_path"], dtype="float32", always_2d=True)
    source_rms = float(np.sqrt(np.mean(samples.astype("float64") ** 2)))
    random = np.random.default_rng(20261201)
    noise = random.normal(size=samples.shape).astype("float32")
    noise *= source_rms / float(np.sqrt(np.mean(noise.astype("float64") ** 2)))
    noise_path = args.output_dir / "white_noise.wav"
    sf.write(noise_path, noise, rate, subtype="FLOAT")
    protocol = {"purpose": "real_audio_dependence_negative_control_not_a_song_edit",
                "source_report": str(args.source_report.resolve()),
                "source_sha256": report["source_sha256"],
                "noise_path": str(noise_path.resolve()), "noise_sha256": audio_hash(noise_path),
                "seed": 20261201, "source_rms": source_rms,
                "expected_content": "white noise; no vocals, melody or instruments",
                "review_status": "unreviewed", "new_edited_audio_outputs": 0}
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    analyzer = AudioUnderstanding(device=args.device, max_new_tokens=160)
    # Keep the exact same caption prompt as the source. Do not tell the model it is noise.
    try:
        result = analyzer.describe(noise_path)
    except (ValueError, TypeError, KeyError, RuntimeError) as error:
        result = {"error": str(error), "model_response": getattr(analyzer, "last_response", None)}
    (args.output_dir / "noise_response.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir), "response": result.get("model_response", {}).get("raw_output"),
                      "review_status": "unreviewed"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
