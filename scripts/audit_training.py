"""Replay unchanged development runs to recover missing per-epoch train metrics.

Original reports/checkpoints are read-only. Every replayed validation metric and
training update loss is checked against the original record before accepting it.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import time
from zipfile import ZipFile

from PIL import Image
import torch
from torch import nn

from plant_disease_cnn import CNNConfig, PlantDiseaseCNN
from scripts.diagnose_training import metrics, train_epoch
from scripts.real_data_sanity import decode_image


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=Path("artifacts/training_diagnosis"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/training_audit"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    source = json.loads((args.source / "report.json").read_text())
    if "elapsed_seconds" not in source:
        parser.error("The source experiment must finish before its audit replay")
    manifest = json.loads((args.source / "split_manifest.json").read_text())
    protected = {str(p): digest(p) for p in args.source.iterdir() if p.is_file()}
    args.output.mkdir(parents=True)
    torch.set_num_threads(2)
    started = time.monotonic()
    data, pixel_hashes, modes, sizes = {}, {}, Counter(), Counter()
    with ZipFile(args.archive) as archive:
        counts = Counter()
        for name in archive.namelist():
            p = PurePosixPath(name).parts
            if (len(p) == 4 and p[:2] == ("plantvillage dataset", "color")
                    and PurePosixPath(name).suffix.lower() in (".jpg", ".jpeg", ".png")):
                counts[p[2]] += 1
        assert sorted(counts) == manifest["class_names"]
        for split, records in manifest["selected"].items():
            images, labels, pixel_hashes[split] = [], [], set()
            for record in records:
                name, label = record["filename"], record["class_index"]
                assert manifest["class_names"][label] == PurePosixPath(name).parts[2]
                assert hashlib.sha256(archive.read(name)).hexdigest() == record["sha256"]
                with archive.open(name) as stream, Image.open(stream) as image:
                    modes[image.mode] += 1
                    sizes[str(image.size)] += 1
                    rgb = image.convert("RGB")
                    pixel_hashes[split].add(hashlib.sha256(
                        str(rgb.size).encode() + rgb.tobytes()).hexdigest())
                images.append(decode_image(archive, name, 128))
                labels.append(label)
            data[split] = torch.stack(images), torch.tensor(labels)
    train_x, train_y = data["train"]
    val_x, val_y = data["validation"]
    assert train_y.dtype == val_y.dtype == torch.int64
    assert train_y.min() == val_y.min() == 0 and train_y.max() == val_y.max() == 37
    assert not (pixel_hashes["train"] & pixel_hashes["validation"])
    prior = json.loads(Path("artifacts/real_data_sanity/report.json").read_text())
    prior_files = {r["filename"] for r in prior["sample_records"]}
    report = {
        "purpose": "Unchanged replay; per-epoch train eval metrics were absent from original logs",
        "original_file_sha256": protected, "source": str(args.source.resolve()),
        "environment": {"torch": str(torch.__version__), "threads": 2, "device": "cpu"},
        "data_audit": {
            "class_names": manifest["class_names"], "archive_class_counts": dict(sorted(counts.items())),
            "source_modes": dict(modes), "source_sizes": dict(sizes),
            "train_count": len(train_y), "val_count": len(val_y),
            "train_class_counts": torch.bincount(train_y).tolist(),
            "val_class_counts": torch.bincount(val_y).tolist(),
            "train_pixel_range": [train_x.min().item(), train_x.max().item()],
            "val_pixel_range": [val_x.min().item(), val_x.max().item()],
            "exact_decoded_pixel_overlap": 0,
            "prior_smoke_overlap_full": {k:len(set(v)&prior_files) for k,v in manifest["full_splits"].items()},
            "prior_smoke_overlap_selected": {k:len({r['filename'] for r in v}&prior_files)
                                              for k,v in manifest["selected"].items()},
        }, "runs": {},
    }

    def save():
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        rows = []
        for name, run in report["runs"].items():
            for row in run["history"]:
                rows.append({"run": name, "epoch": row["epoch"], "training_update_loss": row["training_update_loss"],
                             "train_eval_loss": row["train"]["loss"], "train_eval_accuracy": row["train"]["accuracy"],
                             "validation_loss": row["validation"]["loss"],
                             "validation_accuracy": row["validation"]["accuracy"],
                             "validation_macro_f1": row["validation"]["macro_f1"]})
        if rows:
            with (args.output / "epochs.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    save()
    for name, original in source["development"]["runs"].items():
        torch.manual_seed(source["seed"])
        config = CNNConfig.from_dict(original["config"])
        model = PlantDiseaseCNN(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=source["development"]["learning_rate"])
        generator = torch.Generator().manual_seed(source["seed"])
        run = {"config": config.to_dict(), "optimizer_defaults": optimizer.defaults,
               "parameters": sum(p.numel() for p in model.parameters()), "history": []}
        report["runs"][name] = run
        for expected in original["history"]:
            loss = train_epoch(model, optimizer, train_x, train_y, 32, generator)
            validation = metrics(model, val_x, val_y)
            training = metrics(model, train_x, train_y)
            # Evaluation uses no randomness or buffer updates and must preserve the replay.
            assert math.isclose(loss, expected["training_mode_loss"], rel_tol=1e-6, abs_tol=1e-6)
            assert math.isclose(validation["loss"], expected["validation"]["loss"], rel_tol=1e-6, abs_tol=1e-6)
            assert validation["confusion"] == expected["validation"]["confusion"]
            assert sum(map(sum, validation["confusion"])) == len(val_y) == 380
            assert sum(map(sum, training["confusion"])) == len(train_y) == 1520
            run["history"].append({"epoch": expected["epoch"], "training_update_loss": loss,
                                   "train": training, "validation": validation, "replay_matches": True})
            save()
            print(name,expected['epoch'],'train',round(training['accuracy'],4),
                  'val',round(validation['accuracy'],4),'replay verified',flush=True)
        checkpoint = torch.load(args.source / f"{name}_best.pt", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        predictions, target_list, losses = [], [], []
        before = {k:v.clone() for k,v in model.state_dict().items()}
        with torch.inference_mode():
            # Independent aggregation with a different batch size and explicit denominators.
            for start in range(0, len(val_x), 17):
                target = val_y[start:start+17]
                logits = model(val_x[start:start+17])
                predictions.extend(logits.argmax(dim=1).tolist())
                target_list.extend(target.tolist())
                losses.extend(nn.functional.cross_entropy(logits,target,reduction="none").tolist())
        correct = sum(a==b for a,b in zip(predictions,target_list))
        reference = original["best_checkpoint_validation"]
        assert len(predictions) == len(target_list) == 380
        assert correct/380 == reference["accuracy"]
        assert math.isclose(sum(losses)/380, reference["loss"], rel_tol=1e-6, abs_tol=1e-6)
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value,before[key],rtol=0,atol=0)
        run["independent_validation_check"] = {"batch_size":17,"correct":correct,"total":380,
                                               "loss":sum(losses)/380,"buffers_unchanged":True}
        save()
    assert {name:digest(Path(name)) for name in protected} == protected
    report["original_files_preserved"] = True
    report["elapsed_seconds"] = time.monotonic()-started
    save()
    print('Audit complete:',args.output.resolve(),flush=True)


if __name__ == "__main__":
    main()
