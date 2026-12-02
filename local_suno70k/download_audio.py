"""Acquire screened songs with the existing resumable downloader and record audio checks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.error import HTTPError
from urllib.parse import urlparse
import zipfile

HERE = Path(__file__).resolve().parent
from transfer import download


def acquire(row, output):
    """Download a complete MP3; decoding never implies verified lyrics or genre."""
    record = dict(row)
    name = row["id"] + ".mp3"
    folder = output / "audio" / row["genre"]
    record.update(audio_path=str((folder / name).resolve()), audio_verified=False,
                  training_ready=False)
    try:
        url = urlparse(row["audio_url"])
        if url.scheme != "https" or url.netloc != "cdn1.suno.ai" or url.path != "/" + name:
            raise ValueError("Unexpected audio URL")
        # Existing downloader accepts a repository prefix. CDN acquisition uses its
        # transfer/checksum implementation with an explicitly supplied URL instead.
        result = download({"rfilename": name, "source_url": row["audio_url"]}, "",
                          folder, model_id="")
        audio = folder / name
        with audio.open("rb") as handle:
            digest = result["sha256"] or hashlib.file_digest(handle, "sha256").hexdigest()
        record.update(bytes=result["size"], sha256=digest, download_complete=True)
        audio.with_suffix(".lyrics.txt").write_text(row["lyrics"], encoding="utf-8")
        audio.with_suffix(".caption.txt").write_text(row["caption"], encoding="utf-8")
        if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
            record["audio_check"] = "ffprobe_or_ffmpeg_unavailable"
            return record
        probe = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration:stream=codec_type,sample_rate,channels",
            "-of", "json", str(audio)], capture_output=True, text=True, check=True, timeout=30)
        details = json.loads(probe.stdout)
        seconds = float(details["format"]["duration"])
        streams = [s for s in details["streams"] if s.get("codec_type") == "audio"]
        if not streams or abs(seconds - row["duration"]) > 3:
            record["audio_check"] = "duration_or_stream_mismatch"
            return record
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(audio),
                        "-f", "null", "-"], capture_output=True, check=True, timeout=90)
        record.update(audio_verified=True, decoded_seconds=seconds,
                      audio_streams=streams, audio_check="decoded_complete")
    except Exception as exc:
        # Proxy error messages can contain credentials; record only safe categories.
        record.update(error_type=type(exc).__name__,
                      http_code=exc.code if isinstance(exc, HTTPError) else None)
    return record


def main():
    """Write a restartable acquisition log; do not export unverified training inputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=HERE / "acquisition_pilot.json")
    parser.add_argument("--output", type=Path, default=HERE / "acquired")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pack", type=Path, help="Pack acquired files for server handoff")
    parser.add_argument("--pack-only", action="store_true", help="Pack existing results without downloads")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if args.pack_only:
        if not args.pack:
            parser.error("--pack-only requires --pack")
        pack_results(args.output, args.pack, args.manifest)
        return
    plan = json.loads(args.manifest.read_text())
    rows = plan["samples"][:args.limit] if args.limit else plan["samples"]
    args.output.mkdir(parents=True, exist_ok=True)
    logfile = args.output / "acquisition_log.jsonl"
    with ThreadPoolExecutor(max_workers=args.workers) as pool, logfile.open("a") as log:
        results = []
        for row in pool.map(lambda row: acquire(row, args.output), rows):
            results.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(row["id"], row.get("audio_check", row.get("error_type")), flush=True)
    verified = [r for r in results if r["audio_verified"]]
    summary = {"attempted": len(rows), "download_complete": sum(bool(r.get("download_complete")) for r in results),
               "audio_verified": len(verified), "audio_verified_hours": sum(r["decoded_seconds"] for r in verified) / 3600,
               "training_ready": 0, "source_revision": plan["source_revision"],
               "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}
    (args.output / "acquisition_summary.json").write_text(json.dumps(summary, indent=2))
    (args.output / "audio_candidates.json").write_text(json.dumps(
        {"samples": results, "status": "awaiting_lyrics_and_style_checks"}, ensure_ascii=False, indent=2))
    print(json.dumps(summary, indent=2))
    if args.pack:
        pack_results(args.output, args.pack, args.manifest)


def pack_results(output, destination, manifest):
    """Include only registered complete files and acquisition evidence."""
    data = json.loads((output / "audio_candidates.json").read_text())
    complete = [r for r in data["samples"] if r.get("download_complete")]
    if not complete:
        raise ValueError("No complete audio files to pack")
    root = output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for row in complete:
            audio = Path(row["audio_path"]).resolve()
            audio.relative_to(root)
            if not audio.is_file() or audio.is_symlink():
                raise ValueError("Registered audio missing")
            with audio.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError("Audio changed since acquisition")
            for file in (audio, audio.with_suffix(".lyrics.txt"), audio.with_suffix(".caption.txt")):
                if file.is_file():
                    archive.write(file, "suno70k/" + file.relative_to(root).as_posix())
        for name in ("audio_candidates.json", "acquisition_summary.json", "acquisition_log.jsonl"):
            archive.write(output / name, "suno70k/" + name)
        archive.write(manifest, "suno70k/acquisition_manifest.json")
    partial.replace(destination)
    print("PACKED", destination, len(complete), flush=True)


if __name__ == "__main__":
    main()
