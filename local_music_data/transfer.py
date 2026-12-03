"""Reuse the existing resumable transfer helper for local public-song downloads."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent


def download(record, revision, destination, model_id="Qwen/Qwen2.5-3B-Instruct"):
    """Keep incomplete downloads separate from usable model files."""
    name = record["rfilename"]
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Invalid model file path")
    final = destination / name
    partial = destination / (name + ".partial")
    final.parent.mkdir(parents=True, exist_ok=True)
    expected = record.get("size")
    digest = record.get("lfs", {}).get("sha256") if record.get("lfs") else None
    if final.is_file():
        if expected is not None and final.stat().st_size != expected:
            raise ValueError(f"Wrong existing size: {name}")
        if digest:
            with final.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                    raise ValueError(f"Wrong existing hash: {name}")
        return {"file": name, "size": final.stat().st_size, "sha256": digest}
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0", "Range": f"bytes={offset}-"}
    url = record.get("source_url") or f"https://huggingface.co/{model_id}/resolve/{revision}/{name}"
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        if offset and response.status != 206:
            offset = 0
        response_headers = getattr(response, "headers", {})
        length = response_headers.get("Content-Length")
        range_header = response_headers.get("Content-Range")
        transferred = 0
        if range_header and not range_header.startswith(f"bytes {offset}-"):
            raise ValueError("Unexpected response range")
        with partial.open("ab" if offset else "wb") as handle:
            while block := response.read(4 * 1024 * 1024):
                handle.write(block)
                transferred += len(block)
        if length is not None and transferred != int(length):
            raise ValueError("Incomplete HTTP transfer")
        if range_header and "/" in range_header and range_header.split("/")[-1].isdigit():
            if partial.stat().st_size != int(range_header.split("/")[-1]):
                raise ValueError("Incomplete ranged download")
    if expected is not None and partial.stat().st_size != expected:
        raise ValueError(f"Incomplete model file: {name}")
    with partial.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest and actual != digest:
        raise ValueError(f"Hash mismatch: {name}")
    partial.replace(final)
    print(f"verified {name} {final.stat().st_size}", flush=True)
    return {"file": name, "size": final.stat().st_size, "sha256": actual}
