
"""Optional ClearML experiment tracking utilities."""

from pathlib import Path
from typing import Any


class ClearMLTracker:
    """A ClearML wrapper that allows training without ClearML."""

    def __init__(
        self,
        project_name: str = "PlantVillage-CNN",
        task_name: str = "experiment",
        enabled: bool = True,
    ) -> None:
        self.task = None
        self.logger = None

        if not enabled:
            print("ClearML tracking disabled. Running locally.")
            return

        try:
            from clearml import Task

            self.task = Task.init(
                project_name=project_name,
                task_name=task_name,
                reuse_last_task_id=False,
            )
            self.logger = self.task.get_logger()


        except Exception as exc:
            if self.task is not None:
                try:
                    self.task.close()
                except Exception:
                    pass

            self.task = None
            self.logger = None

            print(f"WARNING: ClearML initialisation failed: {exc}")
            print("Continuing without ClearML tracking.")

    @property
    def active(self) -> bool:
        return self.task is not None

    def connect(
        self,
        config: dict[str, Any],
        name: str = "experiment_config",
    ) -> None:
        if not self.active:
            return

        try:
            self.task.connect(config, name=name)
        except Exception as exc:
            print(f"WARNING: Could not log configuration: {exc}")

    def report_scalar(
        self,
        title: str,
        series: str,
        value: float,
        iteration: int,
    ) -> None:
        if self.logger is None:
            return

        try:
            self.logger.report_scalar(
                title=title,
                series=series,
                value=value,
                iteration=iteration,
            )
        except Exception as exc:
            print(f"WARNING: Could not log metric {title}/{series}: {exc}")

    def upload_artifact(
        self,
        name: str,
        artifact_object: str | Path,
    ) -> None:
        if not self.active:
            return

        try:
            self.task.upload_artifact(
                name=name,
                artifact_object=str(artifact_object),
            )
        except Exception as exc:
            print(f"WARNING: Could not upload artifact {name}: {exc}")

    def close(self) -> None:
        if not self.active:
            return

        try:
            self.task.close()
        except Exception as exc:
            print(f"WARNING: Could not close ClearML task: {exc}")
        finally:
            self.task = None
            self.logger = None
