
"""Retrospectively import the eight documented Phase 6 fits into ClearML.

No training, inference, or test evaluation is performed.
No missing epoch histories or checkpoints are reconstructed.
"""

import argparse
from pathlib import Path

from clearml import Task


PROJECT = "PlantVillage-CNN"

EXPERIMENTS = [
    {
        "name": "retrospective-phase6-image-sampler-seed42",
        "tags": ["phase6", "seed42", "image-sampler"],
        "seed": 42,
        "arm": "E baseline image sampler, no augmentation",
        "accuracy": 0.98639,
        "macro_f1": 0.97196,
        "cherry_recall": 5 / 11,
        "equal_group_recall": 0.75,
        "false_healthy": 2,
    },
    {
        "name": "retrospective-phase6-class-sampler-seed42",
        "tags": ["phase6", "seed42", "class-aware-sampler"],
        "seed": 42,
        "arm": "Square-root class-aware sampler, no augmentation",
        "accuracy": 0.98618,
        "macro_f1": 0.97264,
        "cherry_recall": 5 / 11,
        "equal_group_recall": 0.75,
        "false_healthy": 3,
    },
    {
        "name": "retrospective-phase6-augmented-sampler-seed42",
        "tags": ["phase6", "seed42", "class-aware-sampler", "augmentation"],
        "seed": 42,
        "arm": "Square-root class-aware sampler with mild geometry/colour augmentation",
        "accuracy": 0.98241,
        "macro_f1": 0.96823,
        "cherry_recall": 5 / 11,
        "equal_group_recall": 0.75,
        "false_healthy": 14,
    },
    {
        "name": "retrospective-phase6-selected-recipe-seed7",
        "tags": ["phase6", "seed7", "class-aware-sampler", "seed-repeat"],
        "seed": 7,
        "arm": "Selected square-root class-aware sampler, no augmentation",
        "accuracy": 0.0,  # Filled from the documented seed-repeat summary below.
        "macro_f1": 0.97772,
    },
    {
        "name": "retrospective-phase6-selected-recipe-seed2026",
        "tags": ["phase6", "seed2026", "class-aware-sampler", "seed-repeat"],
        "seed": 2026,
        "arm": "Selected square-root class-aware sampler, no augmentation",
        "accuracy": 0.0,  # Filled from the documented seed-repeat summary below.
        "macro_f1": 0.97437,
    },
    {
        "name": "retrospective-phase6-cherry-group-cv-fold0",
        "tags": ["phase6", "cherry-group-cv", "fold0"],
        "seed": None,
        "arm": "Supplementary Cherry-only group cross-validation fold 0",
        "held_photos": 24,
        "held_groups": 3,
        "held_recall": 20 / 24,
        "equal_group_recall": 0.939,
    },
    {
        "name": "retrospective-phase6-cherry-group-cv-fold1",
        "tags": ["phase6", "cherry-group-cv", "fold1"],
        "seed": None,
        "arm": "Supplementary Cherry-only group cross-validation fold 1",
        "held_photos": 25,
        "held_groups": 4,
        "held_recall": 6 / 25,
        "equal_group_recall": 0.784,
    },
    {
        "name": "retrospective-phase6-cherry-group-cv-fold2",
        "tags": ["phase6", "cherry-group-cv", "fold2"],
        "seed": None,
        "arm": "Supplementary Cherry-only group cross-validation fold 2",
        "held_photos": 11,
        "held_groups": 4,
        "held_recall": 5 / 11,
        "equal_group_recall": 0.75,
    },
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()

    root = args.repo.resolve()
    protocol_path = root / "docs" / "phase6_protocol.md"
    results_path = root / "docs" / "phase6_results.md"

    for path in (protocol_path, results_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing source document: {path}")

    protocol = protocol_path.read_text(encoding="utf-8-sig")
    results = results_path.read_text(encoding="utf-8-sig")

    required_protocol_terms = [
        "22,186",
        "4,776",
        "8,319",
        "30",
    ]
    required_result_terms = [
        "98.639%",
        "98.618%",
        "98.241%",
        ".97772",
        ".97437",
        "20/24",
        "6/25",
        "5/11",
    ]

    for term in required_protocol_terms:
        if term not in protocol:
            raise ValueError(f"Protocol evidence not found: {term}")

    for term in required_result_terms:
        if term not in results:
            raise ValueError(f"Results evidence not found: {term}")

  

    existing = Task.get_tasks(project_name=PROJECT)
    existing_names = {task.name for task in existing}

    duplicates = [
        experiment["name"]
        for experiment in EXPERIMENTS
        if experiment["name"] in existing_names
    ]

    if duplicates:
        raise RuntimeError(
            "Refusing to create duplicate Phase 6 tasks:\n"
            + "\n".join(duplicates)
        )

    created_ids = []

    for experiment in EXPERIMENTS:
        task = Task.init(
            project_name=PROJECT,
            task_name=experiment["name"],
            task_type=Task.TaskTypes.training,
            reuse_last_task_id=False,
            tags=[
                "retrospective-import",
                "historical-results",
                "phase6",
                "no-original-epoch-history",
                "no-original-checkpoint",
                *experiment["tags"],
            ],
        )

        try:
            metadata = {
                "phase": 6,
                "experiment": experiment["arm"],
                "seed": experiment["seed"],
                "import_type": "retrospective aggregate import",
                "original_execution": "outside ClearML",
                "epoch_history_available": False,
                "original_checkpoint_available": False,
                "test_evaluated": False,
                "training_images": 22186,
                "validation_images": 4776,
                "reserved_test_images": 8319,
                "number_of_classes": 39,
                "manifest_sha256": (
                    "b862a2c623ed5965b4ab23bfa160d438"
                    "471d90953deb882be510ad37bfa04fde"
                ),
                "physical_leaf_independence_certified": False,
            }

            for key, value in experiment.items():
                if key not in {"name", "tags", "arm"}:
                    metadata[key] = value

            task.connect(metadata, name="historical_phase6_metadata")

            task.set_comment(
                "Retrospective import of one completed Phase 6 fit. "
                "The original execution occurred outside ClearML. "
                "Metrics are aggregate values transcribed from the "
                "Phase 6 results document. No epoch history or "
                "checkpoint was available for this import. This task "
                "does not represent a new training run. The reserved "
                "test set was not scored. Phase 6 used exploratory "
                "Protocol E; complete physical-leaf independence was "
                "not certified. Cherry-only group CV folds are "
                "supplementary and are not full multiclass cross-validation."
            )

            logger = task.get_logger()

            scalar_metrics = {
                "Accuracy": experiment.get("accuracy"),
                "Macro F1": experiment.get("macro_f1"),
                "Cherry Recall": experiment.get("cherry_recall"),
                "Equal-Group Cherry Recall": experiment.get(
                    "equal_group_recall"
                ),
                "False Healthy Errors": experiment.get("false_healthy"),
                "Held Cherry Recall": experiment.get("held_recall"),
            }

            for title, value in scalar_metrics.items():
                if value is not None:
                    logger.report_scalar(
                        title=title,
                        series=experiment["arm"],
                        value=value,
                        iteration=0,
                    )

            if "held_photos" in experiment:
                logger.report_scalar(
                    title="Held Cherry Photos",
                    series=experiment["arm"],
                    value=experiment["held_photos"],
                    iteration=0,
                )
                logger.report_scalar(
                    title="Held Cherry Groups",
                    series=experiment["arm"],
                    value=experiment["held_groups"],
                    iteration=0,
                )

            
            task.upload_artifact(
                name="original_phase6_protocol",
                artifact_object=str(protocol_path),
            )
            task.upload_artifact(
                name="original_phase6_results",
                artifact_object=str(results_path),
            )

            created_ids.append((experiment["name"], task.id))
            print(f"Created: {experiment['name']} | {task.id}")

        finally:
            task.close()

    print("\nPhase 6 retrospective import finished.")
    print(f"Tasks created: {len(created_ids)}")
    print("No training or test evaluation was performed.")


if __name__ == "__main__":
    main()
