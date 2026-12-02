import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup"))
import stage_inputs as stage


class StageInputTests(unittest.TestCase):
    def test_windows_unsafe_archive_members_are_rejected(self):
        for name in ("root/../escape", "/absolute", "root/C:relative", "root/NUL.txt",
                     "root/ends-in-dot.", "root/a\\b", "root/.git/config"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                stage.portable_parts(name)

    def test_links_cannot_escape_unpacker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "input.tar.gz"
            with tarfile.open(archive, "w:gz") as writer:
                entry = tarfile.TarInfo("repo/redirect")
                entry.type = tarfile.SYMTYPE
                entry.linkname = "../outside"
                writer.addfile(entry)
            with self.assertRaises(ValueError):
                stage.unpack(archive, root / "tree")

    def test_unpack_preserves_source_bytes_and_checks_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "source.tar.gz"
            with tarfile.open(archive, "w:gz") as writer:
                entry = tarfile.TarInfo("repo/lib/worker.py")
                data = b"print('source')\n"
                entry.size = len(data)
                writer.addfile(entry, io.BytesIO(data))
            for name in ["before", "after"]:
                stage.unpack(archive, root / name)
            extra = root / "after/local-results.json"
            extra.write_text("existing data")
            self.assertTrue(stage.existing_matches(root / "before", root / "after"))
            (root / "after/lib/worker.py").write_text("different")
            self.assertFalse(stage.existing_matches(root / "before", root / "after"))
            self.assertEqual(extra.read_text(), "existing data")

    def test_offline_bundle_includes_only_pinned_inputs_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            source = cache / "source.tar.gz"
            source.write_bytes(b"fixture")
            (cache / "unrelated.txt").write_text("local configuration")
            item = stage.Source(source.name, "fixture", "org/repo", "commit", stage.checksum(source), 7, "github-api")
            output = root / "bundle.zip"
            with patch.object(stage, "SOURCES", [item]):
                stage.bundle(output, cache, offline=True)
                stage.bundle(output, cache, offline=True)
                with zipfile.ZipFile(output) as archive:
                    self.assertEqual(archive.namelist(), [item.name])
                stage.open_bundle(output, cache)
                source.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    stage.bundle(output, cache, offline=True)
                source.unlink()
                with self.assertRaisesRegex(FileNotFoundError, "offline"):
                    stage.bundle(output, cache, offline=True)


if __name__ == "__main__":
    unittest.main()
