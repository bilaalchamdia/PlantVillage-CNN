"""Compare saved Protocol E test results by leaf-identity status.

Uses the predictions already saved by scripts/evaluate_protocol_e.py; the test
split is not scored again. Rows in the manifest's author_resolved_row_ids have
a confirmed physical-leaf identity; the rest are unresolved, so leakage from
training cannot be ruled out for them.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plant_disease_cnn import COURSEWORK_CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]


def wilson(correct, total, z=1.96):
    """95% Wilson score interval for a proportion."""
    p = correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - half, centre + half


def cohort_metrics(targets, predictions):
    classes = len(COURSEWORK_CLASS_NAMES)
    confusion = torch.bincount(targets * classes + predictions, minlength=classes ** 2).reshape(classes, classes)
    tp = confusion.diag().float()
    support, predicted = confusion.sum(1), confusion.sum(0)
    present = support > 0
    f1 = 2 * tp / (support + predicted).clamp_min(1)
    correct = int((targets == predictions).sum())
    low, high = wilson(correct, len(targets))
    return {"rows": len(targets), "correct": correct, "accuracy": correct / len(targets),
            "accuracy_95ci": [low, high], "classes_present": int(present.sum()),
            "macro_f1_present_classes": f1[present].mean().item(),
            "per_class_recall": {COURSEWORK_CLASS_NAMES[i]: {"correct": int(tp[i]), "support": int(support[i])}
                                 for i in range(classes) if present[i]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "artifacts/protocol_e_eval/test_results.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/phase6/E/cache/manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; overwrite is refused")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")

    results = json.loads(args.results.read_text())
    manifest = json.loads(args.manifest.read_text())
    if results["split"] != "test" or results["provenance"]["manifest_sha256"] is None:
        raise SystemExit("Expected saved test results")
    ids = manifest["splits"]["test"]
    if len(ids) != results["rows"]:
        raise SystemExit("Saved results do not match the manifest test split")
    index = {name: i for i, name in enumerate(COURSEWORK_CLASS_NAMES)}
    wrong = {e["row_id"]: index[e["predicted"]] for e in results["errors"]}
    targets = torch.tensor([manifest["labels"][i] for i in ids])
    predictions = torch.tensor([wrong.get(i, manifest["labels"][i]) for i in ids])
    # Reconstructed predictions must reproduce the saved confusion matrix exactly.
    classes = len(COURSEWORK_CLASS_NAMES)
    rebuilt = torch.bincount(targets * classes + predictions, minlength=classes ** 2).reshape(classes, classes)
    if rebuilt.tolist() != results["metrics"]["confusion"]:
        raise SystemExit("Could not reconstruct predictions from saved results")

    resolved = set(manifest["author_resolved_row_ids"])
    mask = torch.tensor([i in resolved for i in ids])
    output = {
        "source_results_manifest_sha256": results["provenance"]["manifest_sha256"],
        "definition": "resolved = row id in manifest author_resolved_row_ids (confirmed physical-leaf identity)",
        "resolved": cohort_metrics(targets[mask], predictions[mask]),
        "unresolved": cohort_metrics(targets[~mask], predictions[~mask]),
        "note": "Macro-F1 averages only classes present in each cohort, so cohorts with different class mixes are not directly comparable on macro-F1.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    for name in ("resolved", "unresolved"):
        c = output[name]
        print(f"{name:10s} rows={c['rows']:5d} accuracy={c['accuracy']:.4f} "
              f"95%CI=[{c['accuracy_95ci'][0]:.4f}, {c['accuracy_95ci'][1]:.4f}] "
              f"macroF1={c['macro_f1_present_classes']:.4f} classes={c['classes_present']}")


if __name__ == "__main__":
    main()
