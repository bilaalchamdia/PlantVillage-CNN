
"""Retrospectively import documented Phase 5 initial V1 results into ClearML.

This script records documented historical evidence. It does NOT train
or evaluate a model, or reconstruct missing epoch histories.
"""

import argparse
from pathlib import Path

from clearml import Task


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

    protocol_path = docs / "phase5_protocol.md"
    findings_path = docs / "phase5_content_findings.md"

    required_files = [protocol_path, findings_path]
    missing = [str(path) for path in required_files if not path.is_file()]

    if missing:
        raise FileNotFoundError(
            "Missing Phase 5 source documents:\n" + "\n".join(missing)
        )

    protocol = protocol_path.read_text(encoding="utf-8-sig")
    findings = findings_path.read_text(encoding="utf-8-sig")

    # Basic source validation before creating a ClearML task.
    required_protocol_terms = [
        "phase5-A-group-aware-qualified-v1",
        "22,187",
        "4,775",
        "8,319",
    ]

    for term in required_protocol_terms:
        if term not in protocol:
            raise ValueError(
                f"Expected protocol evidence not found: {term}"
            )

    required_finding_terms = [
        "98.47%",
        "2/10",
    ]

    for term in required_finding_terms:
        if term not in findings:
            raise ValueError(
                f"Expected measured finding not found: {term}"
            )

        task_name = "retrospective-phase5-initial-v1-seed42"

    existing_tasks = Task.get_tasks(
        project_name="PlantVillage-CNN"
    )

    duplicates = [
        existing for existing in existing_tasks
        if existing.name == task_name
    ]

    if duplicates:
        existing_ids = [existing.id for existing in duplicates]
        raise RuntimeError(
            f"Task already exists: {task_name}. "
            f"Existing ID(s): {existing_ids}. "
            "Refusing to create a duplicate."
        )
    
    task = Task.init(
        project_name="PlantVillage-CNN",
        task_name=task_name,
        task_type=Task.TaskTypes.training,
        reuse_last_task_id=False,
        tags=[
            "retrospective-import",
            "historical-results",
            "phase5",
            "seed42",
            "aggregate-results",
            "no-checkpoint",
        ],
    )

    try:
        task.set_comment(
            "Retrospective import of the documented initial Phase 5 V1 "
            "seed-42 experiment. This task did not execute training or "
            "inference. Results are imported from the original Phase 5 "
            "protocol and content findings documents. No original "
            "epoch-level training history or checkpoint is available "
            "in the local repository. The initial V1 result recorded "
            "98.47% overall accuracy and Cherry powdery mildew recall "
            "of 2/10. The reserved test set was not scored. Follow-up "
            "experiments described as planned or under way are not "
            "represented as completed runs. Full physical-leaf "
            "independence was not certified."
        )

        task.connect(
            {
                "phase": "Phase 5",
                "protocol": "phase5-A-group-aware-qualified-v1",
                "experiment": "Initial V1",
                "seed": 42,
                "import_type": "retrospective aggregate results",
                "original_execution": "outside ClearML",
                "epoch_history_available": False,
                "original_checkpoint_available": False,
                "test_evaluated": False,
                "train_images": 22187,
                "validation_images": 4775,
                "reserved_test_images": 8319,
                "number_of_classes": 39,
                "baseline_parameters": 98279,
                "v1_parameters": 1183239,
                "known_identity_component_disjoint": True,
                "physical_leaf_independence_certified": False,
                "cherry_training_images": 50,
                "cherry_source_author_components": 3,
            },
            name="historical_phase5_metadata",
        )

        logger = task.get_logger()

        # Aggregate measurements only. No epoch history is reconstructed.
        metrics = {
            "Accuracy": 0.9847,
            "Cherry Powdery Mildew Recall": 0.2,
            "Cherry Powdery Mildew Correct Images": 2,
            "Cherry Powdery Mildew Missed Images": 8,
            "Overall ECE": 0.00416,
            "Conditional Cherry ECE": 0.80868,
        }

        for title, value in metrics.items():
            logger.report_scalar(
                title=title,
                series="Initial V1 Seed 42",
                value=value,
                iteration=0,
            )

        artifacts = {
            "original_phase5_protocol": protocol_path,
            "original_phase5_content_findings": findings_path,
        }

        for name, path in artifacts.items():
            print(f"Uploading {name}: {path}")
            task.upload_artifact(
                name=name,
                artifact_object=str(path),
            )

        print("\nPhase 5 retrospective import submitted.")
        print("Experiment: Initial V1, seed 42")
        print("Accuracy: 98.47%")
        print("Cherry recall: 2/10")
        print("No original checkpoint or epoch history imported.")

    finally:
        task.close()


if __name__ == "__main__":
    main()

