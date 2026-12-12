"""Adversarial metadata checks; no real images, inference or test scoring."""

import copy
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import tempfile
import unittest
from unittest import mock
import zipfile

from tests import test_research_protocol as fixtures
from plant_disease_cnn.research.portable_handoff import (
    _Bundle, _documentary_exclusion, _identity_links, _validate_structure,
    archive_data_handoff, build_data_handoff, verify_data_handoff,
    DIRECTIVE_PARENT, DIRECTIVE_SHA256,
)


class PortableHandoffTests(unittest.TestCase):
    def setUp(self):
        # Existing fixtures materialize a small synthetic A protocol. Its sparse
        # dummy pixel file is removed before exercising any handoff code.
        fixture = fixtures.ResearchProtocolTests("test_explicit_research_contract_accepts_unknown_identity_without_certifying_it")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root = fixture.root
        for pixel in self.root.rglob("pixels.uint8"):
            pixel.unlink()
        self.manifest = "research/manifest.json"
        self.metadata = json.loads((self.root / self.manifest).read_text())
        self.digest = hashlib.sha256((self.root / self.manifest).read_bytes()).hexdigest()
        config = {key: self.metadata[key] for key in ("class_names", "preprocessing", "dataset_revision")}
        config.update(manifest_sha256=self.digest, checkpoint_sha256="a" * 64, model_config={"num_classes": 39})
        (self.root / "config.json").write_text(json.dumps(config))
        self.config_digest = hashlib.sha256((self.root / "config.json").read_bytes()).hexdigest()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.bundle = Path(temp.name) / "moved-bundle"
        self.report = build_data_handoff(self.root, self.bundle,
                                        manifest_path=self.manifest, config_path="config.json")

    def edit_index(self, callback):
        path = self.bundle / "HANDOFF_INDEX.json"
        index = json.loads(path.read_text())
        callback(index)
        path.write_text(json.dumps(index))

    def test_relocated_verification_never_reads_source_or_pixels(self):
        before = (self.root / self.manifest).read_bytes()
        self.assertEqual(before, (self.bundle / self.manifest).read_bytes())
        original_read = Path.read_bytes

        def read_only_bundle(path):
            self.assertTrue(path.resolve().is_relative_to(self.bundle.resolve()), str(path))
            self.assertIn(path.suffix, (".json", ".csv"))
            return original_read(path)

        shutil.rmtree(self.root)
        with mock.patch.object(Path, "read_bytes", read_only_bundle):
            result = verify_data_handoff(self.bundle, expected_manifest_sha256=self.digest,
                                         expected_config_sha256=self.config_digest)
        self.assertEqual(result["status"], "metadata_verified_only")
        self.assertEqual(result["split_counts"], {"train": 780, "validation": 390, "test": 78})
        self.assertFalse(result["complete_physical_leaf_independence_certified"])
        self.assertIn("Image/pixel reads or cache validation", result["not_performed"])

    def test_changed_provenance_bytes_are_rejected(self):
        (self.bundle / "decision.json").write_text('{"performance_used":true}')
        with self.assertRaisesRegex(ValueError, "hash/size mismatch"):
            verify_data_handoff(self.bundle)

    def test_missing_source_does_not_fall_back_to_original(self):
        (self.bundle / "lineage.json").unlink()
        self.assertTrue((self.root / "lineage.json").exists())
        with self.assertRaises(FileNotFoundError):
            verify_data_handoff(self.bundle)

    def test_external_pin_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Trusted root"):
            verify_data_handoff(self.bundle, expected_manifest_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "Trusted root"):
            verify_data_handoff(self.bundle, expected_config_sha256="0" * 64)

    def test_selected_model_manifest_pin_is_checked(self):
        path = self.bundle / "config.json"
        config = json.loads(path.read_text())
        config["manifest_sha256"] = "0" * 64
        path.write_text(json.dumps(config))
        raw = path.read_bytes()
        self.edit_index(lambda index: next(e for e in index["files"] if e["relative_path"] == "config.json").update(
            sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw)))
        with self.assertRaisesRegex(ValueError, "different manifest"):
            verify_data_handoff(self.bundle)

    def test_path_traversal_and_duplicate_entries_are_rejected(self):
        original = (self.bundle / "HANDOFF_INDEX.json").read_bytes()
        for path in ("../outside.json", "/tmp/outside.json", "a/../outside.json", "a\\outside.json", "C:outside.json"):
            (self.bundle / "HANDOFF_INDEX.json").write_bytes(original)
            self.edit_index(lambda index: index["files"][0].update(relative_path=path))
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify_data_handoff(self.bundle)
        (self.bundle / "HANDOFF_INDEX.json").write_bytes(original)
        self.edit_index(lambda index: index["files"].append(index["files"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify_data_handoff(self.bundle)

    def test_frozen_origins_are_posix_identifiers_even_on_windows(self):
        origin = "/Users/source/project/manifest.json"
        self.assertFalse(PureWindowsPath(origin).is_absolute())
        self.assertTrue(PurePosixPath(origin).is_absolute())
        # Only source keys change, never the portable destination paths. A
        # Windows Path.is_absolute implementation must not decide their form.
        from plant_disease_cnn.research import portable_handoff
        with mock.patch.object(portable_handoff.Path, "is_absolute", return_value=False):
            self.assertEqual(len(_Bundle(self.bundle).entries), self.report["metadata_file_count"])

    def test_symlink_to_original_is_rejected(self):
        path = self.bundle / "lineage.json"
        path.unlink()
        path.symlink_to(self.root / "lineage.json")
        with self.assertRaisesRegex(ValueError, "Symlinks"):
            verify_data_handoff(self.bundle)

    def test_undeclared_exclusion_cannot_hide_a_missing_reference(self):
        self.edit_index(lambda index: index["excluded_references"].append({"path": "anything"}))
        with self.assertRaisesRegex(ValueError, "exclusions"):
            verify_data_handoff(self.bundle)

    def test_only_exact_documentary_directive_is_exempt(self):
        path = "/source/private/documentary-input.txt"
        spec = {"path": path, "sha256": DIRECTIVE_SHA256}
        path_digest = hashlib.sha256(path.encode("utf-8")).hexdigest()
        with mock.patch("plant_disease_cnn.research.portable_handoff.DIRECTIVE_PATH_SHA256", path_digest):
            self.assertTrue(_documentary_exclusion(DIRECTIVE_PARENT, "/directive", spec))
            self.assertFalse(_documentary_exclusion(DIRECTIVE_PARENT, "/acceptance", spec))
            self.assertFalse(_documentary_exclusion("other.json", "/directive", spec))
            self.assertFalse(_documentary_exclusion(DIRECTIVE_PARENT, "/directive", {**spec, "sha256": "a" * 64}))
            self.assertFalse(_documentary_exclusion(DIRECTIVE_PARENT, "/directive", {**spec, "path": "/tmp/private.json"}))

    def test_builder_refuses_external_required_provenance(self):
        metadata = copy.deepcopy(self.metadata)
        metadata["provenance"]["lineage"]["path"] = "/tmp/unapproved-lineage.json"
        (self.root / self.manifest).write_text(json.dumps(metadata))
        destination = self.bundle.parent / "bad"
        with self.assertRaisesRegex(ValueError, "outside the project"):
            build_data_handoff(self.root, destination, manifest_path=self.manifest, config_path="config.json")
        self.assertFalse(destination.exists())

    def test_overwrite_is_refused(self):
        with self.assertRaises(FileExistsError):
            build_data_handoff(self.root, self.bundle, manifest_path=self.manifest, config_path="config.json")

    def test_identity_edges_prevent_arbitrary_renaming_of_duplicate_groups(self):
        bundle = _Bundle(self.bundle)
        lineage = copy.deepcopy(bundle.read(self.metadata["provenance"]["lineage"]))
        lineage["records"][780]["author_leaf_ids"] = lineage["records"][1]["author_leaf_ids"]
        with self.assertRaisesRegex(ValueError, "identity link"):
            _identity_links(self.metadata, lineage, bundle)

    def test_invalid_partitions_fail_even_with_changed_draft(self):
        for change, error in (
            (lambda m: m["splits"]["validation"].append(m["splits"]["train"][0]), "Overlapping rows"),
            (lambda m: m["splits"]["test"].reverse(), "Reserved test changed"),
            (lambda m: m["group_ids"].__setitem__(780, m["group_ids"][0]), "Group crosses"),
            (lambda m: m["splits"]["validation"].append(m["splits"]["validation"][0]), "Repeated rows"),
        ):
            bundle = _Bundle(self.bundle)
            metadata = copy.deepcopy(self.metadata)
            change(metadata)
            draft = bundle.read(metadata["provenance"]["draft"])
            for key in ("splits", "group_ids", "quarantined_row_ids"):
                draft[key] = copy.deepcopy(metadata[key])
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                _validate_structure(metadata, bundle)

    def test_archive_is_deterministic_and_ignores_incidental_binary(self):
        (self.bundle / "do-not-share.pt").write_bytes(b"not a checkpoint")
        first, second = self.bundle.parent / "a.zip", self.bundle.parent / "b.zip"
        a, b = archive_data_handoff(self.bundle, first), archive_data_handoff(self.bundle, second)
        self.assertEqual(a["sha256"], b["sha256"])
        with zipfile.ZipFile(first) as archive:
            self.assertNotIn("do-not-share.pt", archive.namelist())
            self.assertIsNone(archive.testzip())
        with self.assertRaises(FileExistsError):
            archive_data_handoff(self.bundle, first)

    def test_stale_receipt_cannot_be_packaged(self):
        path = self.bundle / "VERIFY_REPORT.json"
        value = json.loads(path.read_text())
        value["complete_physical_leaf_independence_certified"] = True
        path.write_text(json.dumps(value))
        output = self.bundle.parent / "bad.zip"
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            archive_data_handoff(self.bundle, output)
        self.assertFalse(output.exists())

    def test_failed_zip_leaves_no_partial_archive(self):
        (self.bundle / "README.txt").unlink()
        output = self.bundle.parent / "bad.zip"
        with self.assertRaises(FileNotFoundError):
            archive_data_handoff(self.bundle, output)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
