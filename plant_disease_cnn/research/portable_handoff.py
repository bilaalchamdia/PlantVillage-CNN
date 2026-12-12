"""Portable, metadata-only verification of the frozen qualified research split.

Frozen JSON/CSV bytes are copied without rewriting absolute provenance paths.
An explicit relocation index resolves those paths *only* inside the bundle.
The metadata checks mirror data.py/protocols.py; pixel size, pixel contents and
the parent's ``samefile`` cache constraint are deliberately not evaluated here.
"""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
import zipfile

from ..coursework import COURSEWORK_CLASS_NAMES, COURSEWORK_DATASET_REVISION
from .independence import (
    AUTHOR_ID_STATUSES, RESEARCH_MANIFEST_SCHEMA, reconcile_namespace,
    validate_group_split,
)
from .protocols import EXPLORATORY_E_ID, LIMITATIONS, PROTOCOL_ID, describe, fingerprint

SCHEMA = "plantvillage-portable-metadata-v1"
DEFAULT_MANIFEST = "artifacts/phase6/E/cache/manifest.json"
DEFAULT_CONFIG = "configs/selected_model.json"
FROZEN_E_MANIFEST_SHA256 = "b862a2c623ed5965b4ab23bfa160d438471d90953deb882be510ad37bfa04fde"
# This is a documentary user instruction, not an input read by the frozen
# acceptance validators. No other missing/external reference is silently waived.
DIRECTIVE_PARENT = "artifacts/phase6/preregistration.json"
DIRECTIVE_SHA256 = "b4ea47cd34cf78ef4f5781b20dde43ebf3d0095542cf3ebb169126a0a1a59687"
# Pin the exact historical reference without publishing a personal filesystem path.
DIRECTIVE_PATH_SHA256 = "a906c12494a75035d3666935e3a5239ea0a24ac614314e384adbfb0baf991bd8"
DIRECTIVE_REASON = (
    "Personal instruction attachment outside the repository; documentary only. "
    "The frozen acceptance validators read and hash the preregistration itself, "
    "not this attachment. Its contents are excluded and were not verified."
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json(raw: bytes):
    """Reject duplicate keys rather than accepting an ambiguous manifest."""
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs)


def _digest(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _relative(value: str) -> str:
    if not isinstance(value, str) or "\\" in value or ":" in value or "\x00" in value:
        raise ValueError("Invalid relative bundle path")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(p in (".", "..") for p in value.split("/")):
        raise ValueError("Unsafe relative bundle path")
    if path.as_posix() != value:
        raise ValueError("Noncanonical bundle path")
    return value


def _inside(root: Path, relative: str) -> Path:
    relative = _relative(relative)
    path = root / relative
    for part in (path, *path.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError("Symlinks are not permitted in metadata bundles")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Bundle path escapes root")
    return path


def _references(value, location=""):
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            if not isinstance(value["path"], str) or not _digest(value["sha256"]):
                raise ValueError("Malformed provenance reference")
            yield location, value
        for key, child in value.items():
            yield from _references(child, location + "/" + key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _references(child, location + "/" + str(index))


def _documentary_exclusion(parent: str, location: str, spec: dict) -> bool:
    return (parent == DIRECTIVE_PARENT and location == "/directive"
            and spec["sha256"] == DIRECTIVE_SHA256
            and _sha(spec["path"].encode("utf-8")) == DIRECTIVE_PATH_SHA256)


class _Bundle:
    """Hash-checked metadata reader with no fallback to the source machine."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        index_path = _inside(self.root, "HANDOFF_INDEX.json")
        self.index = _json(index_path.read_bytes())
        if self.index.get("schema") != SCHEMA:
            raise ValueError("Unsupported metadata bundle schema")
        self.entries = {}
        self.relative_entries = {}
        self.raw = {}
        self.documents = {}
        for entry in self.index["files"]:
            original = entry["original_path"]
            relative = _relative(entry["relative_path"])
            # These are frozen POSIX identifiers, not paths on the recipient's
            # machine (which may be Windows). They are never opened directly.
            if (not isinstance(original, str) or not PurePosixPath(original).is_absolute()
                    or original in self.entries or relative in self.relative_entries):
                raise ValueError("Duplicate or invalid relocation entry")
            if Path(relative).suffix not in (".json", ".csv"):
                raise ValueError("Only JSON/CSV metadata may enter this bundle")
            if not _digest(entry["sha256"]) or type(entry["size_bytes"]) is not int:
                raise ValueError("Invalid indexed hash/size")
            raw = _inside(self.root, relative).read_bytes()
            if len(raw) != entry["size_bytes"] or _sha(raw) != entry["sha256"]:
                raise ValueError(f"Metadata hash/size mismatch: {relative}")
            self.entries[original] = entry
            self.relative_entries[relative] = entry
            self.raw[original] = raw
        for original, entry in self.entries.items():
            if entry["relative_path"].endswith(".json"):
                self.documents[original] = _json(self.raw[original])

    def read(self, spec: dict):
        entry = self.entries.get(spec["path"])
        if entry is None or entry["sha256"] != spec["sha256"]:
            raise ValueError("Missing or mismatched relocated provenance")
        if spec["path"] not in self.documents:
            raise ValueError("Expected JSON provenance")
        return self.documents[spec["path"]]

    def read_text(self, spec: dict) -> str:
        entry = self.entries.get(spec["path"])
        if entry is None or entry["sha256"] != spec["sha256"]:
            raise ValueError("Missing or mismatched relocated provenance")
        return self.raw[spec["path"]].decode("utf-8")

    def spec(self, relative: str) -> dict:
        entry = self.relative_entries.get(_relative(relative))
        if entry is None:
            raise ValueError("Root artifact missing from index")
        return {"path": entry["original_path"], "sha256": entry["sha256"]}

    def check_closure(self):
        excluded = []
        references = 0
        visited = set()

        def visit(spec):
            nonlocal references
            entry = self.entries.get(spec["path"])
            if entry is None or entry["sha256"] != spec["sha256"]:
                raise ValueError("Missing or mismatched relocated provenance")
            if spec["path"] in visited:
                return
            visited.add(spec["path"])
            for location, child in _references(self.documents.get(spec["path"])):
                if _documentary_exclusion(entry["relative_path"], location, child):
                    excluded.append({"parent": entry["relative_path"], "location": location,
                                     **child, "reason": DIRECTIVE_REASON})
                    continue
                references += 1
                visit(child)

        visit(self.spec(self.index["manifest"]))
        visit(self.spec(self.index["selected_config"]))
        if visited != set(self.entries):
            raise ValueError("Index contains unreferenced artifacts")
        if excluded != self.index.get("excluded_references", []):
            raise ValueError("Documentary exclusions differ from frozen graph")
        return references, excluded


def _identity_links(metadata: dict, lineage: dict, bundle: _Bundle) -> list[int]:
    records, groups = metadata["records"], metadata["group_ids"]
    if (len(lineage["records"]) != len(records) or not lineage.get("lineage_valid")
            or lineage.get("decode_errors") or lineage.get("class_conflicts")):
        raise ValueError("Invalid lineage coverage or source-reading errors")
    proof = lineage.get("namespace_reconciliation")
    reconciled = any(r["status"] == "author_namespace_reconciled" for r in lineage["records"])
    if proof is None and reconciled:
        raise ValueError("Reconciled identities lack source proof")
    if proof is not None:
        base, mapping = bundle.read(proof["base_lineage"]), bundle.read(proof["author_map"])
        if not base.get("lineage_valid") or base.get("decode_errors") or base.get("class_conflicts"):
            raise ValueError("Invalid namespace source lineage")
        rows = list(csv.DictReader(io.StringIO(bundle.read_text(proof["author_csv"]))))
        expected, summary = reconcile_namespace(base["records"], mapping, rows, proof["rule"])
        if (lineage["manifest_sha256"] != base["manifest_sha256"]
                or lineage["records"] != expected or proof["summary"] != summary):
            raise ValueError("Namespace reconciliation does not reproduce its source proof")
    linked, resolved = {}, []
    for row, (record, identity) in enumerate(zip(records, lineage["records"])):
        if identity["row"] != row or identity["label"] != record["label"]:
            raise ValueError("Lineage row/label mismatch")
        ids = identity["author_leaf_ids"]
        if identity["status"] in AUTHOR_ID_STATUSES:
            if len(ids) != 1:
                raise ValueError("Ambiguous author identity marked resolved")
            resolved.append(row)
        keys = [("pixel", record["pixel_sha256"])] + [("author", leaf) for leaf in ids]
        for source in identity["sources"]:
            frame = source["camera_key"]
            keys.append(("frame", record["label"], frame))
            token = re.search(r"\bleaf\s*([0-9]+(?:\.[0-9]+)?)", frame)
            if token:
                keys.append(("named_leaf", record["label"], frame[:token.start()].strip(), token.group(1)))
        for key in keys:
            if key in linked and linked[key] != groups[row]:
                raise ValueError("Known identity link was split into different groups")
            linked[key] = groups[row]
    return resolved


def _validate_structure(metadata: dict, bundle: _Bundle):
    if tuple(metadata["class_names"]) != COURSEWORK_CLASS_NAMES:
        raise ValueError("Official label order mismatch")
    if metadata["dataset_revision"] != COURSEWORK_DATASET_REVISION:
        raise ValueError("Dataset revision mismatch")
    expected = {"mode": "RGB", "resize": [128, 128], "interpolation": "Pillow bilinear",
                "scale": "/255", "augmentation": None}
    if any(metadata["preprocessing"].get(k) != v for k, v in expected.items()):
        raise ValueError("Cache preprocessing mismatch")
    labels, records = metadata["labels"], metadata["records"]
    if len(labels) != len(records) or any(type(y) is not int or not 0 <= y < 39 for y in labels):
        raise ValueError("Invalid labels/record count")
    if any(type(r["label"]) is not int or r["label"] != y for r, y in zip(records, labels)):
        raise ValueError("Record/label disagreement")
    if any(not isinstance(r["pixel_sha256"], str) or not r["pixel_sha256"] for r in records):
        raise ValueError("Invalid recorded pixel hash")
    provenance = metadata["provenance"]
    parent, draft, lineage = (bundle.read(provenance[k]) for k in ("parent", "draft", "lineage"))
    parent_sha = provenance["parent"]["sha256"]
    if draft["parent_manifest_sha256"] != parent_sha or lineage["manifest_sha256"] != parent_sha:
        raise ValueError("Grouped protocol source mismatch")
    for key in ("records", "labels", "class_names", "dataset_revision", "preprocessing"):
        if metadata[key] != parent[key]:
            raise ValueError("Grouped protocol changed source records or transforms")
    for key in ("splits", "quarantined_row_ids", "group_ids", "author_resolved_row_ids"):
        if metadata[key] != draft[key]:
            raise ValueError("Grouped protocol differs from its audited draft")
    validate_group_split(metadata["splits"], metadata["quarantined_row_ids"], metadata["group_ids"],
                         parent["splits"]["test"], len(labels))
    resolved = _identity_links(metadata, lineage, bundle)
    if metadata["author_resolved_row_ids"] != resolved:
        raise ValueError("Author identity coverage is not supported by lineage")
    known = set(resolved)
    validation = metadata["splits"]["validation"]
    cohorts = {"author_resolved_validation": [i for i in validation if i in known],
               "unresolved_validation": [i for i in validation if i not in known]}
    if metadata["cohorts"] != cohorts:
        raise ValueError("Incorrect identity-cohort membership")
    hashes = {}
    for split, ids in metadata["splits"].items():
        if {labels[i] for i in ids} != set(range(39)):
            raise ValueError(f"Missing classes in {split}")
        hashes[split] = {records[i]["pixel_sha256"] for i in ids}
    if any(hashes[a] & hashes[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Exact decoded-pixel hash leakage")


def _validate_acceptance(metadata: dict, bundle: _Bundle, seen=None):
    """Portable counterpart of frozen protocols.validate_research_acceptance.

    Only A and E are supported; CV/native-resolution records must not silently
    pass as the selected coursework protocol.
    """
    seen = set() if seen is None else seen
    if metadata.get("schema") != RESEARCH_MANIFEST_SCHEMA:
        raise ValueError("Missing qualified research schema")
    protocol = metadata["research_protocol"]
    identifier = protocol["identifier"]
    if identifier in seen or identifier not in (PROTOCOL_ID, EXPLORATORY_E_ID):
        raise ValueError("Unsupported or cyclic research protocol")
    seen.add(identifier)
    _validate_structure(metadata, bundle)
    source, acceptance = bundle.read(protocol["source_grouped_view"]), bundle.read(protocol["acceptance"])
    comparison, decision = bundle.read(acceptance["comparison"]), bundle.read(acceptance["decision_rule"])
    selected = "A" if identifier == PROTOCOL_ID else "E"
    if (comparison["selected"] != selected
            or comparison["candidates"][selected]["summary"] != acceptance["selected_summary"]
            or comparison["decision_rule"] != decision or decision.get("performance_used") is not False):
        raise ValueError("Research split selection evidence differs")
    if any(key != "schema" and metadata.get(key) != value for key, value in source.items()):
        raise ValueError("Research protocol changed its audited source view")
    if metadata.get("training_ready") is not False or metadata.get("complete_physical_leaf_independence_certified") is not False:
        raise ValueError("Research acceptance must not promote full certification")
    if any(metadata.get(k) is not True for k in ("structurally_valid", "research_training_ready", "known_identity_disjoint")):
        raise ValueError("Research acceptance conditions are not explicit")
    if acceptance["selected_protocol"] != identifier or protocol["limitations"] != LIMITATIONS:
        raise ValueError("Unknown research protocol or missing limitations")
    if acceptance["source_grouped_manifest_sha256"] != protocol["source_grouped_view"]["sha256"]:
        raise ValueError("Research acceptance refers to another source view")
    if acceptance["split_fingerprint_sha256"] != fingerprint(metadata):
        raise ValueError("Research split differs from its pretraining freeze")
    validate_group_split(metadata["splits"], metadata["quarantined_row_ids"], metadata["group_ids"],
                         source["splits"]["test"], len(metadata["labels"]))
    summary = describe(metadata)
    if summary != acceptance["selected_summary"]:
        raise ValueError("Research acceptance support/coverage differs")
    if (summary["classes_present"]["train"] != 39 or summary["classes_present"]["validation"] != 39
            or summary["minimum_support"]["train"] < 20 or summary["minimum_support"]["validation"] < 10
            or any(summary["cross_partition_component_overlaps"].values())):
        raise ValueError("Research structural/support safeguards failed")
    if acceptance.get("performance_used_for_split_selection") is not False:
        raise ValueError("Split selection must precede performance evaluation")
    if identifier == PROTOCOL_ID:
        return
    if acceptance.get("post_hoc_exploratory") is not True or protocol.get("post_hoc_exploratory") is not True:
        raise ValueError("Phase 6 must remain explicitly post-hoc exploratory")
    bundle.read(acceptance["preregistration"])
    anchor = bundle.read(acceptance["phase5_reference"])
    if anchor["research_protocol"]["identifier"] != PROTOCOL_ID:
        raise ValueError("Phase 6 requires the preserved A reference")
    _validate_acceptance(anchor, bundle, seen)
    for key in ("labels", "records", "class_names", "group_ids", "author_resolved_row_ids",
                "dataset_revision", "preprocessing", "quarantined_row_ids"):
        if metadata[key] != anchor[key]:
            raise ValueError("Exploratory protocol changed source/group/quarantine evidence")
    if metadata["splits"]["test"] != anchor["splits"]["test"]:
        raise ValueError("Exploratory protocol changed the reserved test")
    label = metadata["class_names"].index("Cherry___Powdery_mildew")
    for split in ("train", "validation"):
        actual = [i for i in metadata["splits"][split] if metadata["labels"][i] != label]
        original = [i for i in anchor["splits"][split] if anchor["labels"][i] != label]
        if actual != original:
            raise ValueError("Non-Cherry allocation must remain fixed")
    groups = {s: {metadata["group_ids"][i] for i in metadata["splits"][s] if metadata["labels"][i] == label}
              for s in ("train", "validation")}
    available = {anchor["group_ids"][i] for s in ("train", "validation") for i in anchor["splits"][s]
                 if anchor["labels"][i] == label}
    if groups["train"] | groups["validation"] != available or groups["train"] & groups["validation"]:
        raise ValueError("Incomplete Cherry group allocation")
    evidence = bundle.read(acceptance["allocation_evidence"])
    if evidence["source_manifest_sha256"] != acceptance["phase5_reference"]["sha256"]:
        raise ValueError("E allocation refers to another A manifest")
    allocation = evidence["candidates"]["train_diversity_E"]
    if groups["train"] != set(allocation["training_group_ids"]) or groups["validation"] != set(allocation["validation_group_ids"]):
        raise ValueError("E group allocation differs from fixed evidence")
    if len(groups["train"]) < 5 or len(groups["validation"]) < 3:
        raise ValueError("Insufficient exploratory group support")


def verify_data_handoff(bundle_root: Path, *, expected_manifest_sha256: str | None = None,
                        expected_config_sha256: str | None = None) -> dict:
    """Verify metadata only. Expected digests should arrive via a trusted channel."""
    bundle = _Bundle(Path(bundle_root))
    references, exclusions = bundle.check_closure()
    manifest_spec = bundle.spec(bundle.index["manifest"])
    config_spec = bundle.spec(bundle.index["selected_config"])
    for expected, actual in ((expected_manifest_sha256, manifest_spec["sha256"]),
                             (expected_config_sha256, config_spec["sha256"])):
        if expected is not None and (not _digest(expected) or expected != actual):
            raise ValueError("Trusted root digest mismatch")
    metadata, config = bundle.read(manifest_spec), bundle.read(config_spec)
    if config["manifest_sha256"] != manifest_spec["sha256"]:
        raise ValueError("Selected model refers to a different manifest")
    for key in ("class_names", "dataset_revision", "preprocessing"):
        if config[key] != metadata[key]:
            raise ValueError("Selected model/manifest contract mismatch")
    if config["model_config"]["num_classes"] != 39 or not _digest(config["checkpoint_sha256"]):
        raise ValueError("Invalid selected checkpoint contract")
    _validate_acceptance(metadata, bundle)
    summary = describe(metadata)
    cherry = metadata["class_names"].index("Cherry___Powdery_mildew")
    cherry_groups = {}
    for split in ("train", "validation"):
        counts = Counter(metadata["group_ids"][i] for i in metadata["splits"][split] if metadata["labels"][i] == cherry)
        cherry_groups[split] = {str(k): v for k, v in sorted(counts.items(), key=lambda item: str(item[0]))}
    return {
        "schema": SCHEMA, "status": "metadata_verified_only",
        "manifest_sha256": manifest_spec["sha256"], "selected_config_sha256": config_spec["sha256"],
        "expected_checkpoint_sha256": config["checkpoint_sha256"],
        "external_digest_checks": {"manifest": expected_manifest_sha256 is not None,
                                   "selected_config": expected_config_sha256 is not None},
        "protocol": metadata["research_protocol"]["identifier"],
        "dataset_revision": metadata["dataset_revision"], "class_count": len(metadata["class_names"]),
        "total_rows": len(metadata["labels"]), **summary,
        "metadata_file_count": len(bundle.entries), "verified_reference_count": references,
        "metadata_bytes": sum(e["size_bytes"] for e in bundle.entries.values()),
        "cherry_group_photo_counts": cherry_groups,
        "excluded_references": exclusions,
        "checks": {"immutable_provenance_hashes": True, "namespace_source_proof": True,
                   "known_identity_edges": True, "recorded_pixel_hash_separation": True,
                   "row_accounting_and_partition_separation": True,
                   "reserved_test_membership_and_order_preserved": True,
                   "frozen_research_acceptance": True, "selected_config_contract": True},
        "not_performed": ["Image/pixel reads or cache validation", "Checkpoint loading or inference",
                          "Sealed-test scoring", "Independent physical-leaf/acquisition certification"],
        "complete_physical_leaf_independence_certified": False,
        "limitations": list(LIMITATIONS),
    }


def build_data_handoff(project_root: Path, output_dir: Path, *, manifest_path: str = DEFAULT_MANIFEST,
                       config_path: str = DEFAULT_CONFIG) -> dict:
    """Create a new bundle, refusing overwrite and unexpected external references."""
    project_root, output_dir = Path(project_root).resolve(), Path(output_dir).absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    manifest_path, config_path = _relative(manifest_path), _relative(config_path)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    entries, exclusions = {}, []
    with tempfile.TemporaryDirectory(prefix=".metadata-build-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()

        def copy_metadata(path: Path, expected: str | None = None):
            # Only explicit metadata references are followed. Pixels, images,
            # arbitrary directory contents and model binaries are never opened.
            if not path.is_absolute() or not path.is_relative_to(project_root):
                raise ValueError("Provenance path is outside the project")
            relative = path.relative_to(project_root).as_posix()
            source = _inside(project_root, relative)
            if source.suffix not in (".json", ".csv"):
                raise ValueError("Only JSON/CSV metadata may enter this bundle")
            if str(path) in entries:
                if expected is not None and entries[str(path)]["sha256"] != expected:
                    raise ValueError("Conflicting provenance digests")
                return
            raw = source.read_bytes()
            digest = _sha(raw)
            if expected is not None and digest != expected:
                raise ValueError(f"Provenance hash mismatch: {relative}")
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
            entries[str(path)] = {"original_path": str(path), "relative_path": relative,
                                  "sha256": digest, "size_bytes": len(raw)}
            if source.suffix == ".json":
                for location, spec in _references(_json(raw)):
                    if _documentary_exclusion(relative, location, spec):
                        exclusions.append({"parent": relative, "location": location, **spec,
                                           "reason": DIRECTIVE_REASON})
                    else:
                        copy_metadata(Path(spec["path"]), spec["sha256"])

        copy_metadata(project_root / manifest_path)
        copy_metadata(project_root / config_path)
        index = {"schema": SCHEMA, "manifest": manifest_path, "selected_config": config_path,
                 "files": list(entries.values()), "excluded_references": exclusions}
        (staging / "HANDOFF_INDEX.json").write_text(json.dumps(index, indent=2) + "\n")
        report = verify_data_handoff(staging)
        (staging / "VERIFY_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
        (staging / "README.txt").write_text(
            "Protocol E portable metadata handoff\n\n"
            "Original JSON/CSV bytes are preserved. HANDOFF_INDEX.json relocates references; "
            "do not rewrite the frozen manifest. Verify using the companion project's "
            "scripts/verify_data_handoff.py --bundle PATH with trusted manifest/config hashes.\n"
            "This bundle contains no photographs, pixel cache or model weights. Metadata-only "
            "verification does not authorize sealed-test scoring, validate pixel contents, "
            "or certify complete physical-leaf/acquisition independence.\n"
            "One personal instruction attachment is deliberately excluded; its exact hash "
            "and documentary-only role are recorded in the index and report.\n"
            "The original inspect_manifest/cache loader still expects its original paths and "
            "shared pixel file. This bundle is a QA metadata handoff, not a replacement loader.\n"
        )
        staging.rename(output_dir)
    return report


def archive_data_handoff(bundle_root: Path, archive_path: Path) -> dict:
    """Package an already verified bundle; never include incidental local files."""
    bundle_root, archive_path = Path(bundle_root), Path(archive_path)
    report = verify_data_handoff(bundle_root)
    index = _json((bundle_root / "HANDOFF_INDEX.json").read_bytes())
    paths = [e["relative_path"] for e in index["files"]] + ["HANDOFF_INDEX.json", "VERIFY_REPORT.json", "README.txt"]
    stored_report = _json(_inside(bundle_root.resolve(), "VERIFY_REPORT.json").read_bytes())
    if stored_report != report:
        raise ValueError("Stored verification receipt differs from fresh metadata verification")
    created = False
    try:
        with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            created = True
            for relative in sorted(paths):
                info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, _inside(bundle_root.resolve(), relative).read_bytes())
    except BaseException:
        if created:
            archive_path.unlink(missing_ok=True)
        raise
    return {"archive": str(archive_path), "sha256": _sha(archive_path.read_bytes()),
            "size_bytes": archive_path.stat().st_size, "manifest_sha256": report["manifest_sha256"]}
