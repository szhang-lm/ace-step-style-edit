"""Test local download, resume and handoff packaging without contacting Suno."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from download_audio import acquire, pack_results, main
from full_dataset import load_full_dataset
from transfer import download


class DownloadTests(unittest.TestCase):
    """Check that downloads stay distinct from training approval and incomplete files."""

    def test_resume_range_keeps_correct_bytes(self):
        response = io.BytesIO(b"def")
        response.status = 206
        with tempfile.TemporaryDirectory() as tmp, patch("transfer.urlopen", return_value=response) as call:
            path = Path(tmp)
            (path / "x.mp3.partial").write_bytes(b"abc")
            result = download({"rfilename": "x.mp3", "source_url": "https://cdn1.suno.ai/x.mp3"},
                              "", path, "")
            self.assertEqual(call.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual((path / "x.mp3").read_bytes(), b"abcdef")
            self.assertEqual(result["size"], 6)

    def test_ignored_range_restarts_file(self):
        response = io.BytesIO(b"complete")
        response.status = 200
        with tempfile.TemporaryDirectory() as tmp, patch("transfer.urlopen", return_value=response):
            path = Path(tmp)
            (path / "x.mp3.partial").write_bytes(b"old")
            download({"rfilename": "x.mp3", "source_url": "https://cdn1.suno.ai/x.mp3"}, "", path, "")
            self.assertEqual((path / "x.mp3").read_bytes(), b"complete")

    def test_hash_failure_preserves_partial(self):
        response = io.BytesIO(b"bad")
        response.status = 200
        with tempfile.TemporaryDirectory() as tmp, patch("transfer.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                download({"rfilename": "x.mp3", "lfs": {"sha256": "incorrect"}}, "pin", Path(tmp))
            self.assertFalse((Path(tmp) / "x.mp3").exists())

    def test_download_without_ffmpeg_can_pack(self):
        response = io.BytesIO(b"audio example")
        response.status = 200
        row = {"id": "x", "genre": "jazz", "audio_url": "https://cdn1.suno.ai/x.mp3",
               "duration": 100, "lyrics": "example lyric", "caption": "jazz, male vocal"}
        with tempfile.TemporaryDirectory() as tmp, patch("transfer.urlopen", return_value=response), \
                patch("download_audio.shutil.which", return_value=None):
            root = Path(tmp) / "acquired"
            record = acquire(row, root)
            self.assertTrue(record["download_complete"])
            self.assertFalse(record["audio_verified"])
            self.assertFalse(record["training_ready"])
            (root / "audio_candidates.json").write_text(json.dumps({"samples": [record]}))
            (root / "acquisition_summary.json").write_text("{}")
            (root / "acquisition_log.jsonl").write_text("{}\n")
            (root / "unrelated.txt").write_text("do not include")
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text("{}")
            destination = Path(tmp) / "songs.zip"
            pack_results(root, destination, manifest)
            with zipfile.ZipFile(destination) as archive:
                self.assertIn("suno70k/audio/jazz/x.mp3", archive.namelist())
                self.assertIn("suno70k/audio/jazz/x.lyrics.txt", archive.namelist())
                self.assertFalse(any("unrelated" in n for n in archive.namelist()))
            Path(record["audio_path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                pack_results(root, Path(tmp) / "changed.zip", manifest)

    def test_invalid_source_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = acquire({"id": "x", "genre": "jazz", "audio_url": "https://other.example/x.mp3"}, Path(tmp))
            self.assertFalse(result["audio_verified"])
            self.assertEqual(result["error_type"], "ValueError")

    def test_incomplete_http_body_not_complete(self):
        response = io.BytesIO(b"short")
        response.status = 200
        response.headers = {"Content-Length": "20"}
        with tempfile.TemporaryDirectory() as tmp, patch("transfer.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "Incomplete HTTP"):
                download({"rfilename": "x.mp3", "source_url": "https://cdn1.suno.ai/x.mp3"}, "", Path(tmp), "")
            self.assertFalse((Path(tmp) / "x.mp3").exists())

    def test_full_loader_keeps_missing_lyrics_and_other_genres(self):
        with tempfile.TemporaryDirectory() as tmp, patch("full_dataset.download"):
            output = Path(tmp)
            metadata = output / "metadata"
            metadata.mkdir()
            raw = [{"id": "x", "audio_url": "https://cdn1.suno.ai/x.mp3",
                    "metadata": {"tags": "classical", "prompt": "", "duration": 10}},
                   {"id": "y", "audio_url": "https://cdn1.suno.ai/y.mp3",
                    "metadata": {"tags": "jazz", "prompt": "words", "duration": 200}}]
            (metadata / "suno70k_metadata.jsonl").write_text("\n".join(json.dumps(r) for r in raw))
            (metadata / "qwen2_caption_postprocess.json").write_text(json.dumps(
                [{"path": "/original/y.mp3", "Qwen_caption": "jazz"}]))
            manifest = output / "manifest.jsonl"
            manifest.write_text("\n".join(json.dumps({"id": r["id"], "audio_url": r["audio_url"]}) for r in raw))
            plan = load_full_dataset(output, manifest)
            self.assertEqual(len(plan["samples"]), 2)
            self.assertEqual(plan["samples"][0]["lyrics"], "")
            self.assertEqual(plan["samples"][0]["caption"], "")
            self.assertEqual(plan["samples"][0]["original_tags"], "classical")
            manifest.write_text(json.dumps({"id": "x", "audio_url": raw[0]["audio_url"]}))
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_full_dataset(output, manifest)

    def test_rerun_preserves_prior_success_and_retries_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "data"
            output.mkdir()
            audio = output / "done.mp3"
            audio.write_bytes(b"downloaded")
            previous = [{"id": "x", "audio_path": str(audio), "bytes": 10,
                         "download_complete": True, "audio_verified": False},
                        {"id": "y", "download_complete": False, "audio_verified": False}]
            (output / "acquisition_log.jsonl").write_text("\n".join(json.dumps(r) for r in previous) + "\n")
            manifest = Path(tmp) / "plan.json"
            manifest.write_text(json.dumps({"source_revision": "test", "samples": [{"id": "x"}, {"id": "y"}]}))
            result = {"id": "y", "download_complete": True, "audio_verified": False}
            args = ["download_audio.py", "--manifest", str(manifest), "--output", str(output)]
            with patch("sys.argv", args), patch("download_audio.acquire", return_value=result) as call:
                main()
                self.assertEqual(call.call_count, 1)
                self.assertEqual(call.call_args.args[0]["id"], "y")
            summary = json.loads((output / "acquisition_summary.json").read_text())
            self.assertEqual(summary["download_complete"], 2)
            self.assertTrue(summary["full_dataset_complete"])


if __name__ == "__main__":
    unittest.main()
