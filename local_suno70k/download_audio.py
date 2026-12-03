"""Download the full published corpus by default; leave song selection to the server."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlparse
import zipfile

HERE = Path(__file__).resolve().parent
from transfer import download


def acquire(row, output, decode=True):
    """Download a complete MP3; decoding never implies verified lyrics or genre."""
    record = {k: v for k, v in row.items() if k not in ("lyrics", "caption", "original_tags")}
    name = row["id"] + ".mp3"
    folder = output / "audio" / row["genre"]
    record.update(audio_path=str((folder / name).resolve()), audio_verified=False,
                  training_ready=False)
    try:
        url = urlparse(row["audio_url"])
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]) or url.scheme != "https"
                or url.netloc != "cdn1.suno.ai" or url.path != "/" + name):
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
        if not decode:
            record["audio_check"] = "downloaded_decode_deferred_to_server"
            return record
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
    parser.add_argument("--manifest", type=Path, default=HERE / "full_manifest.jsonl")
    parser.add_argument("--output", type=Path, default=HERE / "acquired_full")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--decode", action="store_true", help="Also decode all audio locally; default is server-side checking")
    parser.add_argument("--retries", type=int, default=2, help="Extra transfer attempts for temporary failures")
    parser.add_argument("--pack", type=Path, help="Pack acquired files for server handoff")
    parser.add_argument("--pack-only", action="store_true", help="Pack existing results without downloads")
    args = parser.parse_args()
    if args.workers < 1 or args.retries < 0 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if args.pack_only:
        if not args.pack:
            parser.error("--pack-only requires --pack")
        pack_results(args.output, args.pack, args.manifest)
        return
    if args.manifest.suffix == ".jsonl":
        from full_dataset import load_full_dataset
        plan = load_full_dataset(args.output, args.manifest)
    else:
        plan = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = plan["samples"][:args.limit] if args.limit else plan["samples"]
    args.output.mkdir(parents=True, exist_ok=True)
    logfile = args.output / "acquisition_log.jsonl"
    previous = {}
    if logfile.exists():
        with logfile.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                    previous[record["id"]] = record
                except json.JSONDecodeError:
                    continue
    pending = []
    for row in rows:
        record = previous.get(row["id"], {})
        path = Path(record.get("audio_path", "__missing__"))
        if (record.get("download_complete") and path.is_file()
                and path.stat().st_size == record.get("bytes")
                and (not args.decode or record.get("audio_verified"))):
            continue
        pending.append(row)

    def fetch(row):
        for attempt in range(args.retries + 1):
            result = acquire(row, args.output, decode=args.decode)
            if result.get("download_complete") or result.get("http_code") in (403, 404) or attempt == args.retries:
                return result
            time.sleep(min(2 ** attempt, 10))

    completed = 0
    print("TOTAL", len(plan["samples"]), "SELECTED", len(rows), "PENDING", len(pending), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool, logfile.open("a", encoding="utf-8") as log:
        for start in range(0, len(pending), args.workers * 4):
            futures = [pool.submit(fetch, row) for row in pending[start:start + args.workers * 4]]
            for future in as_completed(futures):
                result = future.result()
                previous[result["id"]] = result
                log.write(json.dumps(result, ensure_ascii=False) + "\n")
                log.flush()
                completed += 1
                if completed % 20 == 0 or completed == len(pending):
                    print("PROGRESS", completed, "/", len(pending), flush=True)
    results = [previous[r["id"]] for r in plan["samples"] if r["id"] in previous]
    verified = [r for r in results if r["audio_verified"]]
    summary = {"dataset_total": len(plan["samples"]), "selected_this_run": len(rows),
               "attempted_this_run": len(pending),
               "download_complete": sum(bool(r.get("download_complete")) for r in results),
               "failed_ids": [r["id"] for r in results if not r.get("download_complete")],
               "not_attempted": len(plan["samples"]) - len(results),
               "full_dataset_complete": len(results) == len(plan["samples"]) and all(r.get("download_complete") for r in results),
               "audio_verified": len(verified), "audio_verified_hours": sum(r["decoded_seconds"] for r in verified) / 3600,
               "training_ready": 0, "source_revision": plan["source_revision"],
               "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}
    (args.output / "acquisition_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output / "audio_candidates.json").write_text(json.dumps(
        {"samples": results, "status": "awaiting_lyrics_and_style_checks"}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({**summary, "failed_ids": len(summary["failed_ids"])}, indent=2))
    if args.pack:
        pack_results(args.output, args.pack, args.manifest)


def pack_results(output, destination, manifest):
    """Include only registered complete files and acquisition evidence."""
    data = json.loads((output / "audio_candidates.json").read_text(encoding="utf-8"))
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
        archive.write(manifest, "suno70k/acquisition_manifest" + manifest.suffix)
        for file in sorted((output / "metadata").glob("*")):
            if file.is_file() and not file.name.endswith(".partial"):
                archive.write(file, "suno70k/metadata/" + file.name)
    partial.replace(destination)
    print("PACKED", destination, len(complete), flush=True)


if __name__ == "__main__":
    main()
