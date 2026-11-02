"""Test whether target-cover tokens or a conflicting source-style prompt dominates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from acestep.handler import AceStepHandler

from run_token_oracle import DATA_ROOT, REPO_ROOT, SONGS, code_count, generate_arm


def parse_args() -> argparse.Namespace:
    """Parse token-versus-prompt conflict options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--songs", nargs="+", choices=SONGS, default=list(SONGS))
    parser.add_argument(
        "--output-dir", type=Path, default=DATA_ROOT / "token_oracle"
    )
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--device", default="mps")
    return parser.parse_args()


def main() -> None:
    """Generate target-token covers under deliberately conflicting prompts."""
    args = parse_args()
    handler = AceStepHandler()
    status, initialized = handler.initialize_service(
        project_root=str(REPO_ROOT),
        config_path="acestep-v15-turbo",
        device=args.device,
        use_flash_attention=False,
        compile_model=False,
        offload_to_cpu=False,
        offload_dit_to_cpu=False,
        quantization=None,
        use_mlx_dit=False,
    )
    if not initialized:
        raise RuntimeError(status)

    result = {
        "design": {
            "seed": args.seed,
            "steps": args.steps,
            "token_condition": "real-cover target tokens",
            "text_condition": "source-style prompt",
            "cover_noise_strength": 0.0,
        },
        "songs": {},
    }
    for song in args.songs:
        real_cover = DATA_ROOT / song / "cover.wav"
        target_codes = handler.convert_src_audio_to_codes(str(real_cover))
        if target_codes.startswith("❌"):
            raise RuntimeError(f"Token extraction failed for {song}")
        arm = generate_arm(
            handler=handler,
            source=None,
            codes=target_codes,
            caption=SONGS[song]["source_style"],
            output_dir=args.output_dir / song / "target_tokens_source_prompt",
            seed=args.seed,
            steps=args.steps,
        )
        result["songs"][song] = {
            "real_cover": str(real_cover),
            "target_code_count": code_count(target_codes),
            "source_style_prompt": SONGS[song]["source_style"],
            "target_style_prompt": SONGS[song]["caption"],
            "arm": arm,
        }
        (args.output_dir / "conflict_manifest.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"completed {song}", flush=True)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
