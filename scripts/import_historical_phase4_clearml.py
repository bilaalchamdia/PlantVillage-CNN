
"""Retrospectively import documented Phase 4 comparison results into ClearML.

This imports aggregate results from the original Markdown report.
It does not recreate training histories or execute model training.
"""

import argparse
import json
from pathlib import Path

from clearml import Task


CONFIG_FILES = [
    "phase4_avgpool.json",
    "phase4_noise005.json",
    "phase4_plateau.json",
    "phase4_plateau_seed7.json",
    "phase4_repeat_protocol.json",
]

REPORT_FILES = [
    "phase4.md",
    "phase4_analysis.md",
    "phase4_measured.md",
    "phase4_overfitting_diagnosis.md",
    "phase4_seed_check.md",
]


def parse_markdown_table(path, expected_headers):
    """Read a Markdown table by matching its exact header."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()

    for index, line in enumerate(lines):
        if not line.strip().startswith("|"):
            continue

        headers = [cell.strip() for cell in line.strip().strip("|").split("|")]

        if headers != expected_headers:
            continue

        rows = []

        for data_line in lines[index + 1:]:
            data_line = data_line.strip()

            if not data_line.startswith("|"):
                break

            cells = [
                cell.strip()
                for cell in data_line.strip().strip("|").split("|")
            ]

            if all(set(cell) <= {"-", ":", " "} for cell in cells):
                continue

            if len(cells) != len(headers):
                raise ValueError(f"Unexpected table row: {data_line}")

            rows.append(dict(zip(headers, cells)))

        return rows

    raise ValueError(f"Could not find table with headers: {expected_headers}")


def number(value):
    """Convert a documented numeric value into a float."""
    return float(value.replace(",", "").replace("%", "").strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="PlantVillage-CNN repository root",
    )
    args = parser.parse_args()

    root = args.repo.resolve()
    docs = root / "docs"
    configs = root / "configs"

    measured_report = docs / "phase4_measured.md"

    required_files = [
        measured_report,
        *[configs / name for name in CONFIG_FILES],
        *[docs / name for name in REPORT_FILES],
    ]

    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing Phase 4 files:\n" + "\n".join(missing)
        )

    comparison = parse_markdown_table(
        measured_report,
        [
            "Model", "Accuracy", "Macro-F1", "CE", "ECE",
            "Noise .05 F1", "Blur F1", "Errors",
        ],
    )

    efficiency = parse_markdown_table(
        measured_report,
        [
            "Model", "Epoch", "Source training min",
            "Batch-1 median ms", "Batch-64 images/s", "Inference MiB",
        ],
    )

    if len(comparison) != 15 or len(efficiency) != 15:
        raise ValueError(
            "Expected 15 comparison rows and 15 efficiency rows. "
            f"Found {len(comparison)} and {len(efficiency)}."
        )

    comparison_by_model = {row["Model"]: row for row in comparison}
    efficiency_by_model = {row["Model"]: row for row in efficiency}

    if comparison_by_model.keys() != efficiency_by_model.keys():
        raise ValueError("The comparison and efficiency model names differ.")

    loaded_configs = {}

    for filename in CONFIG_FILES:
        path = configs / filename
        loaded_configs[filename] = json.loads(
            path.read_text(encoding="utf-8")
        )

    task = Task.init(
        project_name="PlantVillage-CNN",
        task_name="retrospective-phase4-model-comparison",
        task_type=Task.TaskTypes.testing,
        reuse_last_task_id=False,
        tags=[
            "retrospective-import",
            "historical-results",
            "phase4",
            "aggregate-comparison",
        ],
    )

    try:
        task.set_comment(
            "Retrospective import of the documented Phase 4 model "
            "comparison. This task records aggregate results from "
            "docs/phase4_measured.md; it did not execute training or "
            "inference. No epoch-level histories have been reconstructed. "
            "The 15 variants include raw models and post-training "
            "batch-normalisation buffer comparisons. All comparison "
            "scores use the historical validation partition. The report "
            "documents shared-leaf overlap and other evaluation limitations. "
            "The held-out test set was not evaluated in this comparison."
        )

        task.connect(
            {
                "phase": "Phase 4",
                "import_type": "retrospective aggregate comparison",
                "number_of_variants": len(comparison),
                "validation_records": 8317,
                "test_records": 8319,
                "test_evaluated": False,
                "hardware": "Apple M4 Pro",
                "device": "MPS",
                "torch_version": "2.11.0",
                "dataset_revision":
                    "5ce680f815ea9fab7b6f8346ae4c71e7099696a5",
                "manifest_sha256":
                    "ff7d6cdc4b7fc522be5b75722d13b86870a28f9fb52e6da25d240b1fb3ccd914",
                "validation_leaf_overlap": "6074 / 8317",
                "best_clean_validation_variant": "plateau_cma",
            },
            name="historical_phase4_metadata",
        )

        # Preserve each original configuration separately.
        for filename, config in loaded_configs.items():
            task.connect(
                config,
                name=f"original_{Path(filename).stem}",
            )

        logger = task.get_logger()

        for model, row in comparison_by_model.items():
            values = {
                "Accuracy": number(row["Accuracy"]) / 100.0,
                "Macro F1": number(row["Macro-F1"]),
                "Cross Entropy": number(row["CE"]),
                "ECE": number(row["ECE"]),
                "Noise 0.05 F1": number(row["Noise .05 F1"]),
                "Blur F1": number(row["Blur F1"]),
                "Classification Errors": number(row["Errors"]),
            }

            for title, value in values.items():
                logger.report_scalar(
                    title=title,
                    series=model,
                    value=value,
                    iteration=0,
                )

        for model, row in efficiency_by_model.items():
            values = {
                "Source Training Epochs": number(row["Epoch"]),
                "Source Training Duration (min)":
                    number(row["Source training min"]),
                "Batch-1 Median Latency (ms)":
                    number(row["Batch-1 median ms"]),
                "Batch-64 Throughput (images/s)":
                    number(row["Batch-64 images/s"]),
                "Inference Memory (MiB)":
                    number(row["Inference MiB"]),
            }

            for title, value in values.items():
                logger.report_scalar(
                    title=title,
                    series=model,
                    value=value,
                    iteration=0,
                )

        artifacts = {
            f"original_config_{Path(name).stem}": configs / name
            for name in CONFIG_FILES
        }

        artifacts.update({
            f"original_report_{Path(name).stem}": docs / name
            for name in REPORT_FILES
        })

        for name, path in artifacts.items():
            print(f"Uploading {name}")
            task.upload_artifact(
                name=name,
                artifact_object=str(path),
            )

        print("\nPhase 4 retrospective import submitted.")
        print(f"Comparison variants: {len(comparison)}")
        print(f"Efficiency records: {len(efficiency)}")
        print("Best documented clean macro-F1 variant: plateau_cma")

    finally:
        task.close()


if __name__ == "__main__":
    main()
