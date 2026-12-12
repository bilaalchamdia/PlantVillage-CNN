
"""Retrospectively import the original Phase 10 training run into ClearML.

This script records existing training outputs. It does NOT train a model.
"""

import argparse
import csv
import json
from pathlib import Path

from clearml import Task


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        required=True,
        help="Extracted PlantVillage-V1-Original-Training-Run directory",
    )
    args = parser.parse_args()

    root = args.archive.resolve()
    run_dir = root / "species_seed42"

    csv_path = root / "epoch_history.csv"
    report_path = run_dir / "report.json"
    config_path = run_dir / "configuration.json"

    required = [
        csv_path,
        report_path,
        config_path,
        run_dir / "best.pt",
        run_dir / "last.pt",
    ]

    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing original training files:\n" + "\n".join(missing)
        )

    report = load_json(report_path)
    configuration = load_json(config_path)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    history = report["history"]
    best_epoch = int(report["best_epoch"])

    if len(rows) != len(history):
        raise ValueError(
            f"CSV has {len(rows)} epochs but report has {len(history)}."
        )

    if len(rows) != 28:
        raise ValueError(
            f"Expected 28 historical epochs, found {len(rows)}."
        )

    selected_rows = [
        row for row in rows
        if int(float(row["selected_checkpoint"])) == 1
    ]

    if len(selected_rows) != 1:
        raise ValueError(
            "Expected exactly one selected checkpoint in epoch_history.csv."
        )

    if int(selected_rows[0]["epoch"]) != best_epoch:
        raise ValueError(
            "Selected checkpoint epoch does not match report.json."
        )

    task = Task.init(
        project_name="PlantVillage-CNN",
        task_name="retrospective-phase10-species-seed42",
        task_type=Task.TaskTypes.training,
        reuse_last_task_id=False,
        tags=[
            "retrospective-import",
            "historical-run",
            "phase10",
            "seed42",
        ],
    )

    try:
        task.set_comment(
            "Retrospective import of the original Phase 10 training run. "
            "Training was executed outside ClearML on Apple MPS. "
            "The metrics and artifacts were recovered from saved original "
            "training records; this ClearML task did not execute training. "
            "The selected checkpoint is epoch 26. Test evaluation was not "
            "performed in this training run."
        )

        task.connect(
            configuration,
            name="original_training_configuration",
        )

        task.connect(
            {
                "best_epoch": best_epoch,
                "epochs_completed": len(rows),
                "completed": report["completed"],
                "early_stopped": report["early_stopped"],
                "test_evaluated": report["test_evaluated"],
                "checkpoint_restoration_verified":
                    report["checkpoint_restoration_verified"],
                "original_device": configuration["training"]["device"],
                "original_torch_version": configuration["torch_version"],
                "import_type": "retrospective",
            },
            name="historical_run_metadata",
        )

        logger = task.get_logger()

        for row in rows:
            epoch = int(row["epoch"])

            metrics = [
                ("Loss", "Training (evaluation)",
                 "train_cross_entropy"),
                ("Loss", "Validation",
                 "validation_cross_entropy"),
                ("Accuracy", "Training (evaluation)",
                 "train_accuracy"),
                ("Accuracy", "Validation",
                 "validation_accuracy"),
                ("Macro F1", "Training (evaluation)",
                 "train_macro_f1"),
                ("Macro F1", "Validation",
                 "validation_macro_f1"),
                ("Learning Rate", "Training",
                 "learning_rate"),
                ("Epoch Duration", "Seconds",
                 "duration_seconds"),
            ]

            for title, series, column in metrics:
                logger.report_scalar(
                    title=title,
                    series=series,
                    value=float(row[column]),
                    iteration=epoch,
                )

        artifacts = {
            "original_best_checkpoint_species_head": run_dir / "best.pt",
            "original_last_checkpoint": run_dir / "last.pt",
            "original_training_report": report_path,
            "original_epoch_history": csv_path,
            "original_training_configuration": config_path,
            "original_environment": run_dir / "environment.json",
            "original_sampling_policy": run_dir / "sampling_policy.json",
            "original_source_hashes": run_dir / "source_hashes.json",
            "original_training_log": root / "training.log",
            "original_launch_profile": root / "profile.json",
            "original_file_hash_manifest":
                root / "original-files-sha256.json",
            "selected_model_metadata":
                root / "configs" / "selected_model.json",
        }

        for name, path in artifacts.items():
            if path.is_file():
                print(f"Uploading {name}: {path}")
                task.upload_artifact(
                    name=name,
                    artifact_object=str(path),
                )
            else:
                print(f"Optional artifact not found, skipping: {path}")

        print("\nHistorical metrics and artifacts submitted to ClearML.")
        print(f"Best epoch: {best_epoch}")
        print(f"Epochs imported: {len(rows)}")
        print(f"Original test evaluated: {report['test_evaluated']}")

    finally:
        task.close()


if __name__ == "__main__":
    main()
