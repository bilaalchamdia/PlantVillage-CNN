#!/usr/bin/env python3
"""Build a source-only candidate from a manually exported, revision-pinned tar.

This command never invokes Git or contacts a remote. A git-archive PAX comment
is checked against the supplied revision; it is not a cryptographic attestation
that the archive actually came from that repository. Use a trusted local export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile


DEFAULT_MAX_BYTES = 500_000_000  # Provisional team target; confirm the official limit.
ARCHIVE_NAME = "PlantVillage-CNN-source.zip"
BLOCKED_PARTS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".cache", ".aws", ".ssh", ".secrets", ".hf", ".kaggle",
    "artifacts", "data", "datasets", "cache", "caches", "checkpoints", "models",
    "outputs", "runs", "clearml", "wandb", "build", "dist", "node_modules",
}
BLOCKED_SUFFIXES = {
    ".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".parquet", ".arrow",
    ".uint8", ".npy", ".npz", ".h5", ".hdf5", ".pkl", ".pickle", ".joblib",
    ".tflite", ".zip", ".tar", ".gz", ".7z", ".rar", ".log", ".pyc",
    ".pyo", ".pem", ".key", ".dylib", ".so", ".exe", ".bin", ".sqlite",
}
BLOCKED_NAMES = {
    "credentials.json", "clearml.conf", ".clearml.conf", ".git-credentials",
    ".netrc", ".pypirc", ".ds_store",
}
# Deliberately narrow: arbitrary files are not silently assumed to be source.
SOURCE_SUFFIXES = {
    ".py", ".md", ".rst", ".txt", ".toml", ".yaml", ".yml", ".json",
    ".csv", ".tex", ".bib", ".bst", ".sty", ".cls", ".clo", ".def", ".html", ".css", ".js",
    ".ts", ".tsx", ".jsx", ".sh", ".ini", ".cfg", ".ipynb", ".svg",
    ".png", ".ico", ".lock", ".in", ".cff", ".example",
}
SOURCE_NAMES = {
    "license", "licence", "copying", "notice", "makefile", "dockerfile",
    ".gitignore", ".gitattributes", ".editorconfig", ".dockerignore", ".coveragerc", ".python-version",
}
SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,255}|github_pat_[A-Za-z0-9_]{50,255})\b"),
    re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_name(name: str, *, directory: bool = False) -> str:
    """Validate archive names without extracting potentially hostile members."""
    name = name[:-1] if directory and name.endswith("/") else name
    if not name or name.startswith("/") or "\\" in name or ":" in name:
        raise ValueError("Unsafe archive path")
    parts = name.split("/")
    if any(part in ("", ".", "..") or any(ord(c) < 32 for c in part) for part in parts):
        raise ValueError("Unsafe archive path")
    if any(part != part.rstrip(" .") for part in parts):
        raise ValueError("Archive path is not portable")
    reserved = {"con", "prn", "aux", "nul"} | {f"{stem}{i}" for stem in ("com", "lpt") for i in range(1, 10)}
    if any(part.casefold().split(".")[0] in reserved for part in parts):
        raise ValueError("Archive path uses a reserved Windows name")
    lowered = [part.casefold() for part in parts]
    if any(part in BLOCKED_PARTS or part.endswith(".egg-info") for part in lowered):
        raise ValueError(f"Excluded generated/data directory: {name}")
    leaf = lowered[-1]
    if (leaf in BLOCKED_NAMES or leaf.startswith(("id_rsa", "id_ed25519", "secrets."))
            or (leaf == ".env" or leaf.startswith(".env.")) and leaf != ".env.example"):
        raise ValueError(f"Excluded credential/local file: {name}")
    if not directory:
        suffix = Path(leaf).suffix
        if suffix in BLOCKED_SUFFIXES:
            raise ValueError(f"Excluded binary/data artifact: {name}")
        if suffix not in SOURCE_SUFFIXES and leaf not in SOURCE_NAMES:
            raise ValueError(f"Unrecognised source-file type: {name}")
    return name


def package_submission(source_tar: Path, output_dir: Path, revision: str,
                       *, max_bytes: int = DEFAULT_MAX_BYTES) -> dict:
    """Create a new package directory, leaving the input and existing outputs intact."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", revision):
        raise ValueError("Supply the full 40- or 64-character source commit ID")
    revision = revision.lower()
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    source_tar, output_dir = Path(source_tar), Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError("Output directory already exists; use a fresh destination")
    if source_tar.stat().st_size > max_bytes + 20_000 * 1024 + 10_240:
        raise ValueError("Input tar exceeds the byte limit plus permitted header overhead")
    source_digest = sha256_file(source_tar)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".submission-", dir=output_dir.parent))
    try:
        files = []
        total = 0
        # Only plain .tar git exports: avoids decompression bombs and ambiguous ZIP roots.
        with tarfile.open(source_tar, "r:") as source:
            declared_revision = source.pax_headers.get("comment", "").strip().lower()
            if declared_revision != revision:
                raise ValueError("Git archive revision declaration is missing or mismatched")
            members = []
            seen = {}
            for member in source:
                if len(seen) >= 20_000:
                    raise ValueError("Too many archive entries for this source package")
                if not (member.isfile() or member.isdir()) or member.sparse is not None:
                    raise ValueError("Only ordinary files/directories are allowed; no links or devices")
                name = checked_name(member.name, directory=member.isdir())
                key = name.casefold()
                if key in seen:
                    raise ValueError("Duplicate or case-colliding archive path")
                seen[key] = member.isdir()
                if member.isfile():
                    if member.size < 0:
                        raise ValueError("Negative archive member size")
                    total += member.size
                    if total > max_bytes:
                        raise ValueError("Source contents exceed the byte limit")
                    members.append((name, member))
            for key in seen:
                parts = key.split("/")
                if any(seen.get("/".join(parts[:i])) is False for i in range(1, len(parts))):
                    raise ValueError("A file is used as a parent directory")
            if not members:
                raise ValueError("Source archive has no files")
            archive_path = staging / ARCHIVE_NAME
            # Stored ZIP avoids compressor-version differences; source exports are small.
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as target:
                for name, member in sorted(members):
                    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                    info.create_system = 3
                    mode = 0o755 if member.mode & 0o111 else 0o644
                    info.external_attr = ((0o100000 | mode) << 16)
                    digest = hashlib.sha256()
                    written, tail = 0, b""
                    with source.extractfile(member) as reader, target.open(info, "w") as writer:
                        for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                            if any(pattern.search(tail + chunk) for pattern in SECRET_PATTERNS):
                                raise ValueError(f"Possible credential content detected in {name}; review locally")
                            tail = chunk[-512:]
                            digest.update(chunk)
                            written += len(chunk)
                            writer.write(chunk)
                    if written != member.size:
                        raise ValueError("Truncated source member")
                    files.append({"path": name, "bytes": written, "sha256": digest.hexdigest(),
                                  "mode": oct(mode)})
        if sha256_file(source_tar) != source_digest:
            raise ValueError("Input archive changed during packaging")
        archive_bytes = archive_path.stat().st_size
        if archive_bytes > max_bytes:
            raise ValueError("ZIP including archive overhead exceeds the byte limit")
        # Reopen the finished ZIP and hash decompressed content; no extraction or execution.
        with zipfile.ZipFile(archive_path) as finished:
            for item in files:
                if hashlib.sha256(finished.read(item["path"])).hexdigest() != item["sha256"]:
                    raise ValueError("Packaged content verification failed")
        receipt = {
            "schema": "plantvillage-source-package-v1",
            "status": "source_only_candidate_not_release_signoff",
            "source_revision": revision,
            "revision_evidence": "git_archive_pax_comment_matches_supplied_revision",
            "repository_content_independently_verified": False,
            "source_tar_sha256": source_digest,
            "archive": {"path": ARCHIVE_NAME, "bytes": archive_bytes,
                        "sha256": sha256_file(archive_path)},
            "file_count": len(files), "source_bytes": total, "files": files,
            "byte_limit": max_bytes,
            "byte_limit_status": "operator_supplied_target_not_confirmation_of_coursework_rules",
            "checks": {"safe_archive_paths": True, "no_links_or_devices": True,
                       "filename_exclusion_policy": True, "known_credential_pattern_scan": True,
                       "packaged_file_hashes_verified": True},
            "limitations": [
                "A PAX commit comment can be forged; the source export must be trusted.",
                "Filename and known credential-pattern checks do not prove absence of all sensitive data.",
                "Files are packaged, not installed, executed, or assessed for predictive accuracy.",
            ],
            "pending_release_evidence": [
                "Integrated candidate revision and human review",
                "Clean installation, software test, JUnit/coverage and checkpoint smoke evidence",
                "Final report source/PDF, confirmed page and size rules, reviewed contributions/disclosures",
                "Public demo/Space URL, deployment revision and signed-out checks",
                "Checkpoint retrieval instructions/digest and experiment/ClearML records",
                "Required final submission contents and submission confirmation",
            ],
        }
        (staging / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        # Exclusive mkdir prevents replacement of even an empty existing destination.
        output_dir.mkdir()
        try:
            for child in staging.iterdir():
                os.rename(child, output_dir / child.name)
        except OSError:
            shutil.rmtree(output_dir)
            raise
        return receipt
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tar", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Full commit ID declared by git archive")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    args = parser.parse_args()
    try:
        report = package_submission(args.source_tar, args.output, args.revision, max_bytes=args.max_bytes)
    except (ValueError, OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(f"Packaging failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": report["status"], "file_count": report["file_count"],
                      "archive": report["archive"], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
