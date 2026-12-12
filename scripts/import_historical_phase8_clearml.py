
from pathlib import Path

from clearml import Task


PROJECT = "PlantVillage-CNN"
TASK_NAME = "retrospective-phase8-native256-seed42"


def main():
    repo = Path(__file__).resolve().parents[1]

    protocol = repo / "docs" / "phase8_protocol.md"
    termination = repo / "docs" / "phase8_termination.md"

    missing = [str(path) for path in (protocol, termination) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required Phase 8 source documents are missing:\n"
            + "\n".join(missing)
        )

    existing_tasks = Task.get_tasks(project_name=PROJECT)
    for existing in existing_tasks:
        if existing.name == TASK_NAME:
            raise RuntimeError(
                f"Task '{TASK_NAME}' already exists. "
                "Not creating a duplicate."
            )

    task = Task.init(
        project_name=PROJECT,
        task_name=TASK_NAME,
        task_type=Task.TaskTypes.training,
        reuse_last_task_id=False,
        tags=[
            "retrospective-import",
            "historical-results",
            "phase8",
            "seed42",
            "native-resolution",
            "interrupted-run",
        ],
    )

    try:
        task.set_comment(
            "Retrospective import of the Phase 8 native-resolution experiment. "
            "Training was performed outside ClearML and was user-terminated "
            "after 24 completed epochs, during the next epoch. This was not "
            "a completed 30-epoch run. Aggregate results are imported from "
            "the original Phase 8 protocol and termination documents. "
            "No epoch-level history is reconstructed. The source documents "
            "report that best.pt and last.pt were preserved at termination, "
            "but their files and preservation receipt were not available "
            "locally during this import. No test evaluation was performed."
        )

        configuration = {
            "phase": 8,
            "seed": 42,
            "resolution": "256x256",
            "architecture": "V1",
            "parameters": 1183239,
            "raw_logits": 39,
            "max_epochs": 30,
            "completed_epochs": 24,
            "selected_epoch": 24,
            "user_terminated": True,
            "run_completed": False,
            "batch_size": 64,
            "optimizer": "AdamW",
            "learning_rate": 0.001,
            "weight_decay": 0.01,
            "scheduler": "ReduceLROnPlateau",
            "scheduler_patience": 2,
            "scheduler_factor": 0.5,
            "early_stopping": "Cross-entropy patience 6",
            "augmentation": "None",
            "sampler": "Phase 7 capped group sampler unchanged",
            "training_rows": 22186,
            "validation_rows": 4776,
            "sealed_test_rows": 8319,
            "test_evaluated": False,
            "epoch_history_available_locally": False,
            "report_json_available_locally": False,
            "checkpoint_files_available_locally": False,
            "checkpoint_preservation_receipt_available_locally": False,
            "checkpoint_preservation_reported_in_source_document": True,
            "clearml_executed_original_training": False,
        }

        task.connect(configuration, name="Phase 8 configuration")

        logger = task.get_logger()

        comparisons = {
            "Accuracy": {
                "Phase 7 control": 0.987856,
                "Phase 8 native 256": 0.985553,
            },
            "Macro-F1": {
                "Phase 7 control": 0.975659,
                "Phase 8 native 256": 0.972657,
            },
            "Validation cross-entropy": {
                "Phase 7 control": 0.048019,
                "Phase 8 native 256": 0.050277,
            },
            "Cherry recall": {
                "Phase 7 control": 5 / 11,
                "Phase 8 native 256": 5 / 11,
            },
            "Cherry precision": {
                "Phase 7 control": 1.0000,
                "Phase 8 native 256": 0.8333,
            },
            "Cherry F1": {
                "Phase 7 control": 0.6250,
                "Phase 8 native 256": 0.5882,
            },
            "False healthy errors": {
                "Phase 7 control": 4,
                "Phase 8 native 256": 3,
            },
            "Completed epoch minutes": {
                "Phase 7 control": 23.51,
                "Phase 8 native 256": 72.91,
            },
        }

        for metric, series_values in comparisons.items():
            for series, value in series_values.items():
                logger.report_scalar(
                    title=metric,
                    series=series,
                    value=float(value),
                    iteration=0,
                )

        logger.report_scalar(
            title="Selected checkpoint",
            series="Selected epoch",
            value=24,
            iteration=0,
        )

        task.upload_artifact(
            name="phase8_protocol",
            artifact_object=str(protocol),
        )
        task.upload_artifact(
            name="phase8_termination",
            artifact_object=str(termination),
        )

        print(f"Created retrospective task: {TASK_NAME}")
        print("Logged aggregate Phase 7 vs Phase 8 comparison.")
        print("Attached both original Phase 8 source documents.")
        print("No training, evaluation or checkpoint reconstruction performed.")

    finally:
        task.close()


if __name__ == "__main__":
    main()

