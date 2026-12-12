"""Verify a relocated metadata bundle, without loading pixels or model weights."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plant_disease_cnn.research.portable_handoff import verify_data_handoff, FROZEN_E_MANIFEST_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Extracted metadata bundle root")
    parser.add_argument("--manifest-sha256", default=FROZEN_E_MANIFEST_SHA256,
                        help="Expected manifest digest; defaults to the frozen coursework Protocol E")
    parser.add_argument("--config-sha256", help="Expected selected-model configuration digest")
    parser.add_argument("--report", type=Path, help="Optional new JSON receipt; overwrite is refused")
    args = parser.parse_args()
    try:
        report = verify_data_handoff(args.bundle, expected_manifest_sha256=args.manifest_sha256,
                                     expected_config_sha256=args.config_sha256)
        if args.report:
            with args.report.open("x") as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
        print(json.dumps({k: report[k] for k in ("status", "manifest_sha256", "selected_config_sha256",
            "external_digest_checks", "total_rows", "split_counts", "quarantined", "metadata_file_count",
            "unresolved_counts", "complete_physical_leaf_independence_certified", "not_performed")}, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Metadata verification failed: {exc}\n")


if __name__ == "__main__":
    main()
