"""Test local download, resume and handoff packaging without contacting Suno."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from download_audio import acquire, pack_results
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


if __name__ == "__main__":
    unittest.main()
