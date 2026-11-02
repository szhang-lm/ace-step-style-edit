"""Compare source-song and real-cover semantic tokens under one target prompt."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from acestep.handler import AceStepHandler
from acestep.inference import GenerationConfig, GenerationParams, generate_music
from acestep.llm_inference import LLMHandler


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "experiments" / "data" / "covers80_probe"
SONGS = {
    "faith": {
        "caption": (
            "aggressive alternative metal and rap rock with distorted electric "
            "guitars, heavy drums and forceful male vocals"
        ),
        "source_style": "upbeat pop funk with acoustic guitar and clean male vocals",
    },
    "my_heart_will_go_on": {
        "caption": (
            "energetic pop punk with distorted electric guitars, fast live drums "
            "and youthful male punk vocals"
        ),
        "source_style": (
            "dramatic adult contemporary pop ballad with orchestral arrangement "
            "and powerful female vocals"
        ),
    },
    "enjoy_the_silence": {
        "caption": (
            "sparse alternative piano ballad with intimate female vocals and a "
            "dark art pop atmosphere"
        ),
        "source_style": (
            "dark synth pop with electronic drums, layered synthesizers and "
            "restrained male vocals"
        ),
    },
}
def parse_args() -> argparse.Namespace:
    """Parse token-oracle experiment options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--songs", nargs="+", choices=SONGS, default=list(SONGS))
    parser.add_argument(
        "--output-dir", type=Path, default=DATA_ROOT / "token_oracle"
    )
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--device", default="mps")
    return parser.parse_args()


def code_count(codes: str) -> int:
    """Count serialized 5 Hz semantic tokens."""
    return codes.count("<|audio_code_")


def generate_arm(
    handler: AceStepHandler,
    source: Path | None,
    codes: str,
    caption: str,
    output_dir: Path,
    seed: int,
    steps: int,
) -> dict:
    """Generate one controlled cover arm and return its saved metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    params = GenerationParams(
        task_type="cover",
        src_audio=str(source) if source is not None else None,
        audio_codes=codes,
        caption=caption,
        lyrics="",
        instrumental=False,
        vocal_language="en",
        audio_cover_strength=1.0,
        cover_noise_strength=0.0,
        inference_steps=steps,
        guidance_scale=1.0,
        thinking=False,
        use_cot_metas=False,
        use_cot_caption=False,
        use_cot_language=False,
        seed=seed,
    )
    config = GenerationConfig(
        batch_size=1,
        use_random_seed=False,
        seeds=[seed],
        audio_format="wav",
    )
    started = time.time()
    result = generate_music(
        dit_handler=handler,
        llm_handler=LLMHandler(),
        params=params,
        config=config,
        save_dir=str(output_dir),
    )
    if not result.success:
        raise RuntimeError(result.error or result.status_message)
    generated_paths = [
        str(item.get("path")) if isinstance(item, dict) else str(item)
        for item in result.audios
    ]
    return {
        "source_audio": str(source) if source is not None else None,
        "code_count": code_count(codes),
        "generated_audio": generated_paths,
        "elapsed_seconds": time.time() - started,
    }


def main() -> None:
    """Run normal-cover, source-token, and target-token oracle arms."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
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

    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "design": {
                "seed": args.seed,
                "steps": args.steps,
                "audio_cover_strength": 1.0,
                "cover_noise_strength": 0.0,
                "note": "Diagnostic oracle; target-cover tokens are unavailable at deployment.",
            },
            "songs": {},
        }
    for song in args.songs:
        song_root = DATA_ROOT / song
        source = song_root / "source.wav"
        cover = song_root / "cover.wav"
        source_codes = handler.convert_src_audio_to_codes(str(source))
        target_codes = handler.convert_src_audio_to_codes(str(cover))
        if source_codes.startswith("❌") or target_codes.startswith("❌"):
            raise RuntimeError(f"Token extraction failed for {song}")

        output = args.output_dir / song
        arms = {
            "normal_source_audio": generate_arm(
                handler, source, "", SONGS[song]["caption"],
                output / "normal_source_audio", args.seed, args.steps,
            ),
            "explicit_source_tokens": generate_arm(
                handler, None, source_codes, SONGS[song]["caption"],
                output / "explicit_source_tokens", args.seed, args.steps,
            ),
            "target_tokens_oracle": generate_arm(
                handler, None, target_codes, SONGS[song]["caption"],
                output / "target_tokens_oracle", args.seed, args.steps,
            ),
        }
        manifest["songs"][song] = {
            "source": str(source),
            "real_cover": str(cover),
            "source_style": SONGS[song]["source_style"],
            "target_style": SONGS[song]["caption"],
            "source_code_count": code_count(source_codes),
            "target_code_count": code_count(target_codes),
            "arms": arms,
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"completed {song}", flush=True)

    print(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
