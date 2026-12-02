"""Download a pinned model into CFS, resuming large shards and checking hashes."""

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
    url = f"https://huggingface.co/{model_id}/resolve/{revision}/{name}"
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        if offset and response.status != 206:
            offset = 0
        with partial.open("ab" if offset else "wb") as handle:
            while block := response.read(4 * 1024 * 1024):
                handle.write(block)
    if expected is not None and partial.stat().st_size != expected:
        raise ValueError(f"Incomplete model file: {name}")
    with partial.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest and actual != digest:
        raise ValueError(f"Hash mismatch: {name}")
    partial.replace(final)
    print(f"verified {name} {final.stat().st_size}", flush=True)
    return {"file": name, "size": final.stat().st_size, "sha256": actual}


def main():
    """Write the completion marker only after every required file is verified."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-info", type=Path, default=HERE / "sources/qwen_model_info.json")
    parser.add_argument("--destination", type=Path, default=HERE / "models/Qwen2.5-3B-Instruct")
    args = parser.parse_args()
    info = json.loads(args.model_info.read_text())
    destination = args.destination
    destination.mkdir(parents=True, exist_ok=True)
    files = [row for row in info["siblings"]
             if row["rfilename"].endswith((".json", ".safetensors", ".txt", ".md"))]
    with ThreadPoolExecutor(max_workers=2) as pool:
        verified = list(pool.map(lambda row: download(row, info["sha"], destination, info["id"]), files))
    (destination / "download_verified.json").write_text(json.dumps(
        {"model_id": info["id"], "revision": info["sha"], "files": verified}, indent=2))
    print("MODEL_DOWNLOAD_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
