"""Source packaging guards, using synthetic tar exports rather than Git operations."""

import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile


SPEC = importlib.util.spec_from_file_location(
    "package_submission", Path(__file__).resolve().parents[1] / "scripts/package_submission.py")
packager = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(packager)
REVISION = "a" * 40


class SubmissionPackagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.tar"

    def archive(self, entries=None, revision=REVISION):
        entries = entries or [("README.md", b"Source instructions\n")]
        headers = {"comment": revision + "\n"} if revision is not None else {}
        with tarfile.open(self.source, "w", format=tarfile.PAX_FORMAT, pax_headers=headers) as tar:
            for name, content in entries:
                if isinstance(name, tarfile.TarInfo):
                    info = name
                else:
                    info = tarfile.TarInfo(name)
                    info.size = len(content)
                tar.addfile(info, io.BytesIO(content) if content is not None else None)
        return self.source

    def build(self, destination="package", **kwargs):
        return packager.package_submission(self.source, self.root / destination, REVISION, **kwargs)

    def assert_rejected(self, entries, message=None):
        self.archive(entries)
        with self.assertRaises(ValueError) as raised:
            self.build()
        if message:
            self.assertIn(message, str(raised.exception))
        self.assertFalse((self.root / "package").exists())
        self.assertEqual(list(self.root.glob(".submission-*")), [])

    def test_reproducible_archive_and_verified_receipt(self):
        script = tarfile.TarInfo("scripts/check.sh")
        script.mode, script.size = 0o755, 9
        self.archive([("README.md", b"Read me\n"), ("configs/model.json", b"{}\n"),
                      (script, b"echo ok\n\n")])
        source_before = self.source.read_bytes()
        first, second = self.build("one"), self.build("two")
        self.assertEqual(first, second)
        one, two = self.root / "one", self.root / "two"
        self.assertEqual((one / packager.ARCHIVE_NAME).read_bytes(), (two / packager.ARCHIVE_NAME).read_bytes())
        self.assertEqual(self.source.read_bytes(), source_before)
        self.assertEqual(first["file_count"], 3)
        self.assertFalse(first["repository_content_independently_verified"])
        self.assertEqual(first["status"], "source_only_candidate_not_release_signoff")
        self.assertGreater(len(first["pending_release_evidence"]), 0)
        self.assertEqual(json.loads((one / "receipt.json").read_text()), first)
        with zipfile.ZipFile(one / packager.ARCHIVE_NAME) as zipped:
            self.assertEqual(zipped.namelist(), ["README.md", "configs/model.json", "scripts/check.sh"])
            self.assertEqual(zipped.read("configs/model.json"), b"{}\n")
            self.assertEqual(zipped.getinfo("scripts/check.sh").external_attr >> 16 & 0o777, 0o755)
            for item in first["files"]:
                self.assertEqual(packager.hashlib.sha256(zipped.read(item["path"])).hexdigest(), item["sha256"])

    def test_refuses_missing_or_mismatched_revision(self):
        for declared in (None, "b" * 40):
            with self.subTest(declared=declared):
                self.archive(revision=declared)
                with self.assertRaisesRegex(ValueError, "declaration"):
                    self.build()
        self.archive()
        with self.assertRaisesRegex(ValueError, "full"):
            packager.package_submission(self.source, self.root / "out", "abcdef")

    def test_existing_destination_preserved(self):
        self.archive()
        output = self.root / "package"
        output.mkdir()
        sentinel = output / "important.txt"
        sentinel.write_text("keep")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.build()
        self.assertEqual(sentinel.read_text(), "keep")

    def test_path_traversal_and_nonportable_names_rejected(self):
        for name in ("../escape.py", "/absolute.py", "a/../b.py", "a//b.py", "./a.py",
                     "a\\b.py", "C:/a.py", "a\nb.py", "a /b.py", "AUX.txt"):
            with self.subTest(name=name):
                self.assert_rejected([(name, b"safe")])
        self.assertFalse((self.root.parent / "escape.py").exists())

    def test_symlinks_hardlinks_and_special_members_rejected(self):
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE):
            with self.subTest(kind=kind):
                info = tarfile.TarInfo("link.py")
                info.type, info.linkname = kind, "../outside"
                self.assert_rejected([(info, None)], "ordinary")

    def test_duplicate_case_collision_and_file_parent_rejected(self):
        for names in (("a.py", "a.py"), ("a.py", "A.py"), ("a.py", "a.py/b.py")):
            with self.subTest(names=names):
                self.assert_rejected([(name, b"x") for name in names])

    def test_generated_artifacts_and_secret_filenames_rejected(self):
        for name in ("artifacts/report.json", "DATA/manifest.json", ".git/config",
                     "selected_model.pt", "m.safetensors", "cache/pixels.uint8", "raw.npy",
                     "nested/.env", "id_rsa", ".aws/config", "clearml.conf", "credentials.json",
                     "source.zip", "app.unknown"):
            with self.subTest(name=name):
                self.assert_rejected([(name, b"x")])

    def test_safe_environment_template_allowed(self):
        self.archive([(".env.example", b"CHECKPOINT_PATH=\n")])
        self.assertEqual(self.build()["file_count"], 1)

    def test_known_credential_contents_rejected_without_exposing_value(self):
        for secret in (b"ghp_" + b"a" * 40, b"AKIA" + b"A" * 16,
                       b"-----BEGIN " + b"PRIVATE KEY-----"):
            with self.subTest(kind=secret[:4]):
                self.archive([("settings.json", b'{"value": "' + secret + b'"}')])
                with self.assertRaisesRegex(ValueError, "Possible credential") as raised:
                    self.build()
                self.assertNotIn(secret.decode(), str(raised.exception))

    def test_secret_across_chunk_boundary_is_rejected(self):
        content = b" " * (1024 * 1024 - 3) + b"ghp_" + b"a" * 40 + b"\n"
        self.assert_rejected([("README.md", content)], "Possible credential")

    def test_content_and_zip_overhead_limits(self):
        self.archive([("README.md", b"x" * 10)])
        for limit in (5, 20):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "byte limit"):
                    self.build(max_bytes=limit)
                self.assertFalse((self.root / "package").exists())
        with self.assertRaisesRegex(ValueError, "positive"):
            self.build(max_bytes=0)

    def test_empty_and_non_tar_inputs_rejected(self):
        with tarfile.open(self.source, "w", format=tarfile.PAX_FORMAT,
                          pax_headers={"comment": REVISION}) as tar:
            directory = tarfile.TarInfo("empty")
            directory.type = tarfile.DIRTYPE
            tar.addfile(directory)
        with self.assertRaisesRegex(ValueError, "no files"):
            self.build()
        self.source.write_bytes(b"not an archive")
        with self.assertRaises(tarfile.TarError):
            self.build()
        self.assertFalse((self.root / "package").exists())


if __name__ == "__main__":
    unittest.main()
