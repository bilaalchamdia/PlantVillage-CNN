"""Record the saved Protocol E evaluation as a ClearML task.

Reads the JSON files written by scripts/evaluate_protocol_e.py and
scripts/protocol_e_identity_split.py. Nothing is re-scored: the reserved test
split was evaluated once and this only uploads those saved results.

Needs ClearML credentials (run `clearml-init` once) and `pip install -e ".[tracking]"`.
Unlike the optional training tracker, this script fails loudly if ClearML is
unavailable, because its only purpose is to create the record.
"""

import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/protocol_e"


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--project", default="PlantVillage-CNN")
    parser.add_argument("--task-name", default="protocol-e-test-evaluation")
    args = parser.parse_args()

    test = json.loads((args.results_dir / "test_results.json").read_text())
    validation = json.loads((args.results_dir / "validation_check.json").read_text())
    identity = json.loads((args.results_dir / "test_identity_split.json").read_text())
    if test["split"] != "test" or validation["split"] != "validation":
        raise SystemExit("Unexpected results files")

    from clearml import Task
    import pandas as pd

    task = Task.init(project_name=args.project, task_name=args.task_name, task_type=Task.TaskTypes.testing,
                     reuse_last_task_id=False, auto_connect_frameworks=False)
    task.add_tags(["protocol-e", "sealed-test", "v1-selected", "evaluation"])
    task.connect({
        "split": "Protocol E reserved test (scored once)",
        "test_rows": test["rows"],
        "validation_rows": validation["rows"],
        "inputs": test["provenance"]["inputs"],
        "manifest_sha256": test["provenance"]["manifest_sha256"],
        "checkpoint_sha256": test["provenance"]["checkpoint_sha256"],
        "config_sha256": test["provenance"]["config_sha256"],
        "dataset_revision": test["provenance"]["dataset_revision"],
        "evaluation_code_commit": git_commit(),
        "versions": test["provenance"]["versions"],
    }, name="evaluation")
    logger = task.get_logger()

    for split, result in (("test", test), ("validation", validation)):
        m = result["metrics"]
        for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall", "top3_accuracy", "top5_accuracy", "ece"):
            logger.report_single_value(f"{split}/{key}", m[key])
        logger.report_single_value(f"{split}/loss", result["loss"])
        logger.report_single_value(f"{split}/errors", m["total"] - m["correct"])
    status = test["metrics"]["disease_status"]
    logger.report_single_value("test/false_healthy", status["false_healthy_count"])
    logger.report_single_value("test/errors_prob_ge_0.9", sum(e["probability"] >= .9 for e in test["errors"]))
    for cohort in ("resolved", "unresolved"):
        logger.report_single_value(f"identity/{cohort}_accuracy", identity[cohort]["accuracy"])
        logger.report_single_value(f"identity/{cohort}_rows", identity[cohort]["rows"])

    per_class = pd.DataFrame(test["metrics"]["per_class"])[["name", "precision", "recall", "f1", "support"]]
    logger.report_table("Per-class (test)", "metrics", table_plot=per_class.sort_values("f1"))
    names = [c["name"] for c in test["metrics"]["per_class"]]
    logger.report_confusion_matrix("Confusion matrix (test)", "counts", matrix=test["metrics"]["confusion"],
                                   xaxis="Predicted", yaxis="True", xlabels=names, ylabels=names)
    logger.report_table("Errors (test)", "all", table_plot=pd.DataFrame(test["errors"]))

    for path in sorted(args.results_dir.glob("*.json")):
        task.upload_artifact(path.stem, artifact_object=str(path))
    url = task.get_output_log_web_page()
    task.close()
    print(f"ClearML task: {url}")


if __name__ == "__main__":
    main()
