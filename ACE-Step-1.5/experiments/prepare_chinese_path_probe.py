"""Prepare aligned 20-second Mandarin clips for a controlled path probe."""

from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf


THESIS = Path(__file__).resolve().parents[2]
SOURCE = THESIS / "experiments/cover_test_kit/sources/chinese_female_120s.wav"
TARGET = THESIS / "experiments/nonuniform_noise/outputs/onset_sweep/onset_025/2bb7a5e8-af39-74f0-dadd-342dad39c99d.wav"
OUTPUT = Path(__file__).resolve().parent / "data/chinese_path_probe"
START_SECONDS = 38.0
DURATION_SECONDS = 20.0


def clip(source: Path, destination: Path) -> None:
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    start = int(round(START_SECONDS * rate))
    stop = start + int(round(DURATION_SECONDS * rate))
    sf.write(destination, audio[start:stop], rate, subtype="PCM_16")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    clip(SOURCE, OUTPUT / "source.wav")
    clip(TARGET, OUTPUT / "target_jazz.wav")
    lyrics = """[Verse]
夜晚的灯照亮旧的站台，离别的音写进温柔节拍。
等下一场花在春天盛开。
远方的云慢慢向前走，像我们曾经许下的以后。
"""
    (OUTPUT / "lyrics.txt").write_text(lyrics, encoding="utf-8")
    manifest = {
        "source": str(SOURCE),
        "target": str(TARGET),
        "start_seconds": START_SECONDS,
        "duration_seconds": DURATION_SECONDS,
        "source_caption": "modern Mandarin pop ballad, clear female vocal, warm piano, acoustic guitar and soft drums",
        "target_caption": "smooth vocal jazz, upright piano, brushed drums, double bass, warm saxophone, expressive natural female singing",
        "target_kind": "controlled pseudo-cover generated with onset-only content protection",
        "limitation": "not a real human cover; used only to isolate language and recording-quality confounds",
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
