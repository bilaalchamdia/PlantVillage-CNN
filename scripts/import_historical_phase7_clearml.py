
"""Retrospectively import the completed Phase 7 experiment into ClearML.

This script does not train or evaluate a model.
It imports documented aggregate results and original source documents.
"""

import argparse
from pathlib import Path

from clearml import Task


PROJECT = "PlantVillage-CNN"
TASK_NAME = "retrospective-phase7-capped-cherry-seed42"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()

    root = args.repo.resolve()
    protocol_path = root / "docs" / "phase7_protocol.md"
    results_path = root / "docs" / "phase7_results.md"

    for path in (protocol_path, results_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing source document: {path}")

    protocol = protocol_path.read_text(encoding="utf-8-sig")
    results = results_path.read_text(encoding="utf-8-sig")

    if not protocol.strip() or not results.strip():
        raise ValueError("A Phase 7 source document is empty.")

    required_results = [
        "98.786%",
        ".97566",
        ".04802",
        "5/11",
        "5.363",
        "23.51",
    ]

    for term in required_results:
        if term not in results:
            raise ValueError(
                f"Expected Phase 7 result not found in source document: {term}"
            )

    existing_tasks = Task.get_tasks(project_name=PROJECT)
    duplicates = [
        existing.id
        for existing in existing_tasks
        if existing.name == TASK_NAME
    ]

    if duplicates:
        raise RuntimeError(
            f"{TASK_NAME} already exists. Existing ID(s): {duplicates}. "
            "Refusing to create a duplicate."
        )

    task = Task.init(
        project_name=PROJECT,
        task_name=TASK_NAME,
        task_type=Task.TaskTypes.training,
        reuse_last_task_id=False,
        tags=[
            "retrospective-import",
            "historical-results",
            "phase7",
            "seed42",
            "capped-cherry-group-sampler",
            "aggregate-results",
            "no-original-epoch-history",
            "no-original-checkpoint",
        ],
    )

    try:
        task.set_comment(
            "Retrospective import of the single completed Phase 7 "
            "capped Cherry group-sampler experiment. The original "
            "training occurred outside ClearML. Metrics are imported "
            "from the Phase 7 results document; no epoch history or "
            "checkpoint was available in the local repository. The "
            "Phase 6 E class-aware sampler result is included only as "
            "the documented control reference, not as a new run. "
            "The experiment did not improve Cherry validation recall "
            "or equal-group recall, and therefore failed its "
            "prospective Cherry-repair criterion. The reserved test "
            "set remained sealed and unscored. No further training "
            "or deployment approval was recommended."
        )

        metadata = {
            "phase": 7,
            "experiment": "Capped 3x Cherry group sampler",
            "seed": 42,
            "protocol": "Exploratory Protocol E",
            "import_type": "retrospective aggregate import",
            "original_execution": "outside ClearML",
            "epoch_history_available": False,
            "original_checkpoint_available": False,
            "test_evaluated": False,
            "architecture": "V1 unchanged",
            "parameter_count": 1183239,
            "training_images": 22186,
            "validation_images": 4776,
            "reserved_test_images": 8319,
            "number_of_classes": 39,
            "manifest_sha256": (
                "b862a2c623ed5965b4ab23bfa160d438"
                "471d90953deb882be510ad37bfa04fde"
            ),
            "sampling_policy": "Conditional Cherry group exposure capped at 3x",
            "expected_cherry_draws_per_epoch": 182.0215,
            "observed_cherry_draws_per_epoch": 181.37,
            "completed_epochs": 30,
            "selected_epoch": 26,
            "training_time_minutes": 23.51,
            "physical_leaf_independence_certified": False,
            "deployment_approved": False,
            "cherry_repair_criterion_passed": False,
        }

        task.connect(metadata, name="historical_phase7_metadata")

        logger = task.get_logger()

        comparisons = {
            "Accuracy": {
                "Phase 6 control": 0.98618,
                "Phase 7 capped sampler": 0.98786,
            },
            "Macro F1": {
                "Phase 6 control": 0.97264,
                "Phase 7 capped sampler": 0.97566,
            },
            "Validation CE": {
                "Phase 6 control": 0.05029,
                "Phase 7 capped sampler": 0.04802,
            },
            "Cherry Validation Recall": {
                "Phase 6 control": 5 / 11,
                "Phase 7 capped sampler": 5 / 11,
            },
            "Equal-Group Cherry Recall": {
                "Phase 6 control": 0.75,
                "Phase 7 capped sampler": 0.75,
            },
            "Cherry F1": {
                "Phase 6 control": 0.625,
                "Phase 7 capped sampler": 0.625,
            },
            "Cherry Validation CE": {
                "Phase 6 control": 5.116,
                "Phase 7 capped sampler": 5.363,
            },
            "False Healthy Errors": {
                "Phase 6 control": 3,
                "Phase 7 capped sampler": 4,
            },
            "Selected Epoch": {
                "Phase 6 control": 22,
                "Phase 7 capped sampler": 26,
            },
            "Completed Epochs": {
                "Phase 6 control": 24,
                "Phase 7 capped sampler": 30,
            },
            "Training Time (minutes)": {
                "Phase 6 control": 18.99,
                "Phase 7 capped sampler": 23.51,
            },
        }

        for metric, series_values in comparisons.items():
            for series, value in series_values.items():
                logger.report_scalar(
                    title=metric,
                    series=series,
                    value=value,
                    iteration=0,
                )

        audit_metrics = {
            "Expected Cherry Draws Per Epoch": 182.0215,
            "Observed Cherry Draws Per Epoch": 181.37,
            "Largest Photo Repeats Per Epoch": 20,
            "Global ECE": 0.00382,
            "Conditional Cherry ECE": 0.3170,
        }

        for metric, value in audit_metrics.items():
            logger.report_scalar(
                title=metric,
                series="Phase 7 capped sampler",
                value=value,
                iteration=0,
            )

        task.upload_artifact(
            name="original_phase7_protocol",
            artifact_object=str(protocol_path),
        )
        task.upload_artifact(
            name="original_phase7_results",
            artifact_object=str(results_path),
        )

        print("\nPhase 7 retrospective import submitted.")
        print(f"Task: {TASK_NAME}")
        print(f"Task ID: {task.id}")
        print("One completed experiment recorded.")
        print("Phase 6 control recorded for comparison only.")
        print("No training or test evaluation was performed.")

    finally:
        task.close()


if __name__ == "__main__":
    main()
