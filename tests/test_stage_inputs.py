import hashlib
import io
import json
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
    def test_whydra_release_and_archive_must_both_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            version = root / "whydra/whydra/VERSION"
            version.parent.mkdir(parents=True)
            version.write_text("0.2.1")
            receipt = root / "input-provenance.json"
            sources = [vars(s).copy() for s in stage.SOURCES]
            receipt.write_text(json.dumps({"sources": sources}))
            empty = hashlib.sha256(b"{}").hexdigest()
            with patch.object(stage, "WHYDRA_SOURCE_HASH", empty):
                self.assertEqual(stage.whydra_identity(root)["version"], "0.2.1")
                (version.parent / "wrappers.py").write_text("# edited")
                with self.assertRaisesRegex(ValueError, "sources differ"):
                    stage.whydra_identity(root)
            version.write_text("0.2.0")
            with self.assertRaises(ValueError):
                stage.whydra_identity(root)
            version.write_text("0.2.1")
            next(s for s in sources if s["target"] == "whydra")["revision"] = "old"
            receipt.write_text(json.dumps({"sources": sources}))
            with self.assertRaises(ValueError):
                stage.whydra_identity(root)

    def test_cuda_binary_must_match_setup_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "whydra/whydra/algorithms/graph_core/rai.pyd"
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"original")
            receipt = root / "setup-receipts/whydra-build.json"
            receipt.parent.mkdir()
            pin = {"version": "0.2.1"}
            extensions = {binary.name: stage.checksum(binary)}
            receipt.write_text(json.dumps({"whydra": pin, "extensions": extensions}))
            with patch.object(stage, "whydra_identity", return_value=pin):
                self.assertEqual(stage.whydra_run_identity(root)["extensions"], extensions)
                binary.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "binaries differ"):
                    stage.whydra_run_identity(root)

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
