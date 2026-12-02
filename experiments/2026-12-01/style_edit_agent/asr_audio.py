"""Run the existing singing ASR environment and preserve unprompted transcripts."""

import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--reference")
    parser.add_argument("--language", default="English", choices=("English", "Chinese"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new ASR evidence output")
    import torch
    from qwen_asr import Qwen3ASRModel
    torch.set_num_threads(4)
    model_path = "/cfs/cfs-h80qwxi5/kkszhang/FunASR/models/qwen3/Qwen/Qwen3-ASR-1___7B"
    started = time.monotonic()
    model = Qwen3ASRModel.from_pretrained(model_path, device_map=args.device,
                                        torch_dtype=torch.bfloat16, max_new_tokens=1024)
    transcription = model.transcribe(audio=[str(args.audio.resolve())],
                    language=args.language, return_time_stamps=False)[0].text.strip()
    from source_audio import audio_hash
    result = {"audio_path": str(args.audio.resolve()), "audio_sha256": audio_hash(args.audio),
              "text": transcription, "language": args.language,
              "model_path": model_path, "method": "unprompted_asr",
              "duration_seconds": time.monotonic() - started,
              "measurement_status": "singing_asr_needs_review"}
    if args.reference:
        import sys
        from executor import ROOT
        sys.path.insert(0, str(ROOT / "ACE-Step-1.5/experiments"))
        if args.language == "Chinese":
            from evaluate_nonuniform_noise import lyric_coverage
            result.update(lyric_coverage(args.reference, transcription, "zh"))
        else:
            from score_covers80_style_lyrics import _coverage, _tokens
            result.update(reference_tokens=len(_tokens(args.reference)),
                          coverage=_coverage(_tokens(args.reference), _tokens(transcription)))
        result["reference"] = args.reference
        result["reference_status"] = "provided_reference_needs_review"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({"output": str(args.output), "text": transcription}, ensure_ascii=False))


if __name__ == "__main__":
    main()
