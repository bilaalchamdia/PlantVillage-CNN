"""Reproduce low-score diagnostics and a bounded real-data validation run.

This is a development experiment, not final test evaluation. Images are split
by filename within each class; same-leaf/near-duplicate leakage is not ruled out.
"""

import argparse
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import time
from zipfile import ZipFile

import torch
from torch import nn

from plant_disease_cnn import CNNConfig, PlantDiseaseCNN
from scripts.real_data_sanity import decode_image, load_sample


def metrics(model, images, labels, batch_size=32):
    model.eval()
    confusion = torch.zeros(model.config.num_classes, model.config.num_classes, dtype=torch.long)
    total_loss = 0.0
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            targets = labels[start:start + batch_size]
            logits = model(images[start:start + batch_size])
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits")
            total_loss += nn.functional.cross_entropy(logits, targets, reduction="sum").item()
            ids = targets * len(confusion) + logits.argmax(1)
            confusion += torch.bincount(ids, minlength=confusion.numel()).reshape_as(confusion)
    tp = confusion.diag().float()
    f1 = 2 * tp / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    return {"loss": total_loss / len(images), "accuracy": tp.sum().item() / len(images),
            "macro_f1": f1.mean().item(), "confusion": confusion.tolist()}


def train_epoch(model, optimizer, images, labels, batch_size, generator):
    model.train()
    total = 0.0
    for ids in torch.randperm(len(images), generator=generator).split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(images[ids]), labels[ids])
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Invalid gradient: {name}")
        optimizer.step()
        total += loss.item() * len(ids)
    return total / len(images)


def recalibrate_bn(model, images, batch_size=16):
    """Diagnostic copy: refresh BN buffers from training data, without gradients."""
    result = copy.deepcopy(model).eval()
    for layer in result.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(123))
    with torch.no_grad():
        for ids in order.split(batch_size):
            result(images[ids])
    return result.eval()


def create_split(archive_path, train_count=40, val_count=10):
    """Create full 70/15/15 filename splits, then take bounded development subsets."""
    rng = random.Random(31415)
    with ZipFile(archive_path) as archive:
        folders = defaultdict(list)
        for name in archive.namelist():
            parts = PurePosixPath(name).parts
            if (len(parts) == 4 and parts[:2] == ("plantvillage dataset", "color")
                    and PurePosixPath(name).suffix.lower() in (".jpg", ".jpeg", ".png")):
                folders[parts[2]].append(name)
        names = sorted(folders)
        full = {split: [] for split in ("train", "validation", "test")}
        selected = {split: [] for split in ("train", "validation")}
        tensors = {split: [] for split in selected}
        labels = {split: [] for split in selected}
        digests = {split: set() for split in selected}
        for index, name in enumerate(names):
            members = sorted(folders[name])
            rng.shuffle(members)
            a, b = int(len(members) * .70), int(len(members) * .85)
            partitions = {"train": members[:a], "validation": members[a:b], "test": members[b:]}
            for split, files in partitions.items():
                full[split].extend(files)
                if split == "test":
                    continue
                count = train_count if split == "train" else val_count
                if len(files) < count:
                    raise ValueError(f"Insufficient images in {name}/{split}")
                for filename in files[:count]:
                    digest = hashlib.sha256(archive.read(filename)).hexdigest()
                    if digest in digests[split]:
                        raise ValueError("Duplicate file content in selected development subset")
                    digests[split].add(digest)
                    tensors[split].append(decode_image(archive, filename, 128))
                    labels[split].append(index)
                    selected[split].append({"filename": filename, "class_index": index,
                                            "sha256": digest})
        if digests["train"] & digests["validation"]:
            raise ValueError("Identical file content crosses the selected train/validation split")
    data = {k: (torch.stack(tensors[k]), torch.tensor(labels[k])) for k in tensors}
    return data, {"class_names": names, "full_splits": full, "selected": selected,
                  "split_seed": 31415, "exact_file_content_overlap": 0,
                  "limitation": "Related leaves and re-encoded/near-duplicate images not grouped"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/training_diagnosis"))
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Use positive epochs and a new output directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    started = time.monotonic()
    report = {"seed": 42, "device": "cpu", "epochs": args.epochs,
              "torch_version": str(torch.__version__), "data": "colour, RGB, 128 bilinear, /255"}

    def save():
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    # Isolate inference statistics in the original checkpoint; weights never change.
    original = torch.load("artifacts/real_data_sanity/sanity_checkpoint.pt", weights_only=True)
    model = PlantDiseaseCNN(CNNConfig.from_dict(original["model_config"]))
    model.load_state_dict(original["model_state_dict"])
    x, y, names, _, records = load_sample(args.archive, 2, 128, 42)
    if original["class_names"] != names:
        raise ValueError("Original checkpoint label mapping does not match archive")
    calibrated = recalibrate_bn(model, x)
    for a, b in zip(model.parameters(), calibrated.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    report["original_bn_diagnostic"] = {"saved_buffers": metrics(model, x, y),
                                         "training_only_recalibration": metrics(calibrated, x, y)}
    print('Original BN diagnostic:', {k:v['accuracy'] for k,v in report['original_bn_diagnostic'].items()}, flush=True)
    save()

    # An intentionally easy memorisation check: eight real images, no dropout.
    torch.manual_seed(42)
    ids = torch.arange(0, 16, 2)
    tiny_x, tiny_y = x[ids], y[ids]
    tiny = PlantDiseaseCNN(CNNConfig(num_classes=38, convs_per_block=2, batch_norm=True))
    optimizer = torch.optim.Adam(tiny.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(42)
    history = []
    for step in range(1, 201):
        loss = train_epoch(tiny, optimizer, tiny_x, tiny_y, 8, generator)
        if step % 25 == 0:
            result = metrics(tiny, tiny_x, tiny_y, 8)
            history.append({"step": step, "train_loss": loss, "eval": result})
            print('Memorisation:', step, result['accuracy'], result['loss'], flush=True)
            if result["accuracy"] == 1.0 and result["loss"] < .1:
                break
    report["memorisation"] = {"sample_records": [records[i] for i in ids.tolist()], "history": history,
                              "config": tiny.config.to_dict(), "optimizer": "Adam lr=0.001"}
    save()

    data, manifest = create_split(args.archive)
    prior_files = {record["filename"] for record in records}
    manifest["prior_smoke_overlap_by_partition"] = {
        split: len(set(files) & prior_files) for split, files in manifest["full_splits"].items()
    }
    manifest["prior_smoke_overlap_selected"] = {
        split: len({r["filename"] for r in members} & prior_files)
        for split, members in manifest["selected"].items()
    }
    manifest["test_status"] = (
        "Unused by the larger runs; not a pristine final test set because earlier smoke images overlap. "
        "Assign all previous development images outside the final test set before freezing it."
    )
    (args.output / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    train_x, train_y = data["train"]
    val_x, val_y = data["validation"]
    print('Development data:',len(train_x),'train,',len(val_x),'validation; no test evaluation',flush=True)
    report["development"] = {"train_size": len(train_x), "validation_size": len(val_x),
                             "learning_rate": .001, "batch_size": 32, "runs": {}}
    for run_name, config in (
        ("baseline", CNNConfig(num_classes=38)),
        ("two_conv_bn", CNNConfig(num_classes=38, convs_per_block=2, batch_norm=True, dropout=.2)),
    ):
        torch.manual_seed(42)
        model = PlantDiseaseCNN(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        generator = torch.Generator().manual_seed(42)
        run = {"config": config.to_dict(), "initial_validation": metrics(model, val_x, val_y),
               "history": [], "best_epoch": None, "best_validation_loss": float('inf')}
        report["development"]["runs"][run_name] = run
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, optimizer, train_x, train_y, 32, generator)
            validation = metrics(model, val_x, val_y)
            entry = {"epoch": epoch, "training_mode_loss": loss, "validation": validation}
            run["history"].append(entry)
            if validation["loss"] < run["best_validation_loss"]:
                run["best_validation_loss"] = validation["loss"]
                run["best_epoch"] = epoch
                torch.save({"model_config": config.to_dict(), "model_state_dict": model.state_dict(),
                            "class_names": manifest["class_names"], "epoch": epoch,
                            "preprocessing": original["preprocessing"]}, args.output / f"{run_name}_best.pt")
            save()
            print(run_name,epoch,'loss',round(validation['loss'],4),'accuracy',round(validation['accuracy'],4),flush=True)
        run["final_training_eval"] = metrics(model, train_x, train_y)
        saved = torch.load(args.output / f"{run_name}_best.pt", weights_only=True)
        model.load_state_dict(saved["model_state_dict"])
        run["best_checkpoint_validation"] = metrics(model, val_x, val_y)
        if config.batch_norm:
            run["best_checkpoint_recalibrated_validation"] = metrics(recalibrate_bn(model, train_x), val_x, val_y)
        save()
    report["elapsed_seconds"] = time.monotonic() - started
    save()
    print('Finished:',args.output.resolve(),flush=True)


if __name__ == "__main__":
    main()
