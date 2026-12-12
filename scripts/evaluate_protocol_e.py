"""Score the selected V1 checkpoint on a frozen Protocol E split.

Images are rebuilt from the pinned Hugging Face parquet files instead of the
original pixels.uint8 cache. Each source image is checked against the
manifest's pixel_sha256 before use, and preprocessing is the same as the cache
builder in scripts/train_official.py (RGB, 128x128 Pillow bilinear, /255).

Run on validation first: matching the validation metrics in
configs/selected_model.json shows the rebuilt inputs reproduce the original
cache. The reserved test split is scored once and needs --confirm-sealed-test.
Do not tune anything using test results.
"""

import argparse
from collections import defaultdict
from io import BytesIO
import hashlib
import json
from pathlib import Path
import platform
import sys

import PIL
from PIL import Image
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plant_disease_cnn import COURSEWORK_CLASS_NAMES, COURSEWORK_DATASET_REVISION
from plant_disease_cnn.inference import Predictor
from plant_disease_cnn.research.metrics import classification_metrics

ROOT = Path(__file__).resolve().parents[1]
# Git LFS SHA-256 of each parquet file at the pinned dataset revision.
PARQUET_SHA256 = {
    "train-00000-of-00002.parquet": "f67104be88e20292ccefb52574cc2c0d2111a3bacc015d58d14672f868a1b667",
    "train-00001-of-00002.parquet": "8703fad8151540d3ecdbd60063852288267d5e7d8e96460e2ae4c656dd9be713",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pixel_digest(image):
    """Same digest as scripts/train_official.py: original RGB size and bytes."""
    rgb = image.convert("RGB")
    return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def load_split_images(manifest, split, parquet_dir):
    """Return a uint8 (N,3,128,128) tensor and labels in manifest split order."""
    ids = manifest["splits"][split]
    records = manifest["records"]
    wanted = defaultdict(dict)  # file -> {local row: position in split}
    for position, row_id in enumerate(ids):
        record = records[row_id]
        wanted[record["file"]][record["row"]] = position
    pixels = torch.empty(len(ids), 3, 128, 128, dtype=torch.uint8)
    filled = torch.zeros(len(ids), dtype=torch.bool)
    for name, rows in wanted.items():
        local = 0
        for batch in pq.ParquetFile(parquet_dir / name).iter_batches(batch_size=256, columns=["image", "label"]):
            for item in batch.to_pylist():
                position = rows.get(local)
                if position is not None:
                    record = records[ids[position]]
                    if item["label"] != record["label"]:
                        raise ValueError(f"Label mismatch at {name} row {local}")
                    with Image.open(BytesIO(item["image"]["bytes"])) as image:
                        if pixel_digest(image) != record["pixel_sha256"]:
                            raise ValueError(f"Pixel hash mismatch at {name} row {local}")
                        resized = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
                    pixels[position] = torch.frombuffer(bytearray(resized.tobytes()), dtype=torch.uint8) \
                        .reshape(128, 128, 3).permute(2, 0, 1)
                    filled[position] = True
                local += 1
    if not filled.all():
        raise ValueError(f"{int((~filled).sum())} split rows were not found in the parquet files")
    labels = torch.tensor([records[i]["label"] for i in ids], dtype=torch.int64)
    if labels.tolist() != [manifest["labels"][i] for i in ids]:
        raise ValueError("Record/label disagreement in manifest")
    return pixels, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/phase6/E/cache/manifest.json")
    parser.add_argument("--parquet-dir", type=Path, default=ROOT / "artifacts/hf_plant_village")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/selected_model.json")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; overwrite is refused")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--confirm-sealed-test", action="store_true",
                        help="Required for --split test. Score the reserved test split once only.")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_sealed_test:
        parser.error("Scoring the reserved test split needs --confirm-sealed-test")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")

    config = json.loads(args.config.read_text())
    manifest_sha = sha256_file(args.manifest)
    if manifest_sha != config["manifest_sha256"]:
        raise SystemExit("Manifest SHA-256 does not match configs/selected_model.json")
    for name, expected in PARQUET_SHA256.items():
        if sha256_file(args.parquet_dir / name) != expected:
            raise SystemExit(f"{name} does not match the pinned dataset revision")
    manifest = json.loads(args.manifest.read_text())
    if manifest["dataset_revision"] != COURSEWORK_DATASET_REVISION or tuple(manifest["class_names"]) != COURSEWORK_CLASS_NAMES:
        raise SystemExit("Manifest dataset revision or class order differs from the coursework contract")

    checkpoint = ROOT / config["local_checkpoint"]
    predictor = Predictor(checkpoint, expected_sha256=config["checkpoint_sha256"])  # verifies hash, labels, preprocessing
    model = predictor.model.eval()

    print(f"Rebuilding {len(manifest['splits'][args.split])} {args.split} images from parquet...", flush=True)
    pixels, labels = load_split_images(manifest, args.split, args.parquet_dir)

    logits = []
    with torch.inference_mode():
        for start in range(0, len(pixels), args.batch_size):
            logits.append(model(pixels[start:start + args.batch_size].float().div(255)))
    logits = torch.cat(logits)
    if not torch.isfinite(logits).all():
        raise SystemExit("Non-finite model output")
    probabilities = logits.softmax(1)
    metrics = classification_metrics(probabilities, labels)
    confidence, predictions = probabilities.max(1)
    ids = manifest["splits"][args.split]
    errors = [{"row_id": ids[i], "source": manifest["records"][ids[i]]["file"] + f"#{manifest['records'][ids[i]]['row']}",
               "true": COURSEWORK_CLASS_NAMES[labels[i]], "predicted": COURSEWORK_CLASS_NAMES[predictions[i]],
               "probability": confidence[i].item()}
              for i in (predictions != labels).nonzero().flatten().tolist()]

    result = {
        "split": args.split,
        "rows": len(ids),
        "loss": F.cross_entropy(logits, labels).item(),
        "metrics": metrics,
        "errors": sorted(errors, key=lambda e: -e["probability"]),
        "provenance": {
            "manifest_sha256": manifest_sha,
            "checkpoint_sha256": config["checkpoint_sha256"],
            "config_sha256": sha256_file(args.config),
            "dataset_revision": COURSEWORK_DATASET_REVISION,
            "parquet_sha256": PARQUET_SHA256,
            "inputs": "rebuilt from parquet; every source image matched its manifest pixel_sha256",
            "versions": {"python": platform.python_version(), "torch": torch.__version__, "pillow": PIL.__version__},
        },
        "limitations": [
            "Physical-leaf independence is not certified; some rows have unresolved leaf identity",
            "Probabilities are uncalibrated softmax outputs",
        ],
    }
    if args.split == "validation":
        recorded = config["validation"]
        result["reproduces_recorded_validation"] = {
            "recorded_accuracy": recorded["accuracy"], "recorded_macro_f1": recorded["macro_f1"],
            "match": abs(metrics["accuracy"] - recorded["accuracy"]) < 1e-6 and abs(metrics["macro_f1"] - recorded["macro_f1"]) < 1e-6,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    summary = {k: metrics[k] for k in ("accuracy", "macro_f1", "top5_accuracy", "correct", "total")}
    summary["loss"] = result["loss"]
    if "reproduces_recorded_validation" in result:
        summary["reproduces_recorded_validation"] = result["reproduces_recorded_validation"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
