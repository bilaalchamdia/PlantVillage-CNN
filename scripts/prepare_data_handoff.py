"""Build a new metadata-only Protocol E bundle without touching frozen inputs."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plant_disease_cnn.research.portable_handoff import build_data_handoff, archive_data_handoff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True, help="New directory; overwrite is refused")
    parser.add_argument("--zip", type=Path, help="Optional new ZIP path; contains metadata only")
    args = parser.parse_args()
    if args.zip and (args.zip.exists() or args.zip.is_symlink()):
        parser.error("Refusing to overwrite existing ZIP")
    try:
        report = build_data_handoff(args.project_root, args.output)
        result = {"bundle": str(args.output), "status": report["status"],
                  "manifest_sha256": report["manifest_sha256"],
                  "selected_config_sha256": report["selected_config_sha256"],
                  "metadata_files": report["metadata_file_count"], "split_counts": report["split_counts"],
                  "quarantined": report["quarantined"], "excluded_references": len(report["excluded_references"])}
        if args.zip:
            result["archive"] = archive_data_handoff(args.output, args.zip)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Metadata handoff failed: {exc}\n")


if __name__ == "__main__":
    main()
