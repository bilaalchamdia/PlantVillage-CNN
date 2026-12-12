"""Train briefly on real ZIP images to check the architecture/data connection.

Run from the repository root with python -m scripts.real_data_sanity --help.
This deliberately has no test split: reported metrics describe the training
sample only, and cannot establish generalisation or select an architecture.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import platform
import random
import time
from zipfile import ZipFile

from PIL import Image, __version__ as pillow_version
import torch
from torch import Tensor, nn

from plant_disease_cnn import CNNConfig, PlantDiseaseCNN


def decode_image(archive: ZipFile, filename: str, size: int) -> Tensor:
    """Decode a real image, convert to RGB, resize and scale bytes to [0, 1]."""
    with archive.open(filename) as stream, Image.open(stream) as image:
        image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        return pixels.reshape(size, size, 3).permute(2, 0, 1).float().div_(255)


def load_sample(
    path: Path, per_class: int, size: int, seed: int,
) -> tuple[Tensor, Tensor, list[str], dict[str, int], list[dict[str, str | int]]]:
    """Select reproducible colour images; labels come from actual folder names."""
    rng = random.Random(seed)
    with ZipFile(path) as archive:
        folders: dict[str, list[str]] = defaultdict(list)
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if (
                not entry.is_dir() and len(parts) == 4
                and parts[:2] == ("plantvillage dataset", "color")
                and PurePosixPath(entry.filename).suffix.lower() in (".jpg", ".jpeg", ".png")
            ):
                folders[parts[2]].append(entry.filename)
        if not folders:
            raise ValueError("No class folders found under 'plantvillage dataset/color/'")
        class_names = sorted(folders)
        images, labels, records = [], [], []
        for index, class_name in enumerate(class_names):
            members = sorted(folders[class_name])
            if len(members) < per_class:
                raise ValueError(f"{class_name} has fewer than {per_class} images")
            for filename in rng.sample(members, per_class):
                images.append(decode_image(archive, filename, size))
                labels.append(index)
                info = archive.getinfo(filename)
                records.append({"filename": filename, "class_index": index,
                                "crc32": info.CRC, "uncompressed_bytes": info.file_size})
        counts = {name: len(folders[name]) for name in class_names}
    return torch.stack(images), torch.tensor(labels), class_names, counts, records


def evaluate_sample(model: nn.Module, images: Tensor, labels: Tensor, batch_size: int) -> dict:
    """Measure this same training sample in eval mode, not held-out accuracy."""
    model.eval()
    loss_sum, correct = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            targets = labels[start:start + batch_size]
            logits = model(images[start:start + batch_size])
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite real-image logits")
            loss_sum += nn.functional.cross_entropy(logits, targets, reduction="sum").item()
            correct += (logits.argmax(1) == targets).sum().item()
    return {"loss": loss_sum / len(images), "accuracy": correct / len(images)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/real_data_sanity"))
    parser.add_argument("--samples-per-class", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, choices=(128, 256), default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.samples_per_class, args.epochs, args.batch_size) < 1:
        parser.error("samples-per-class, epochs and batch-size must be positive")
    if args.output.exists():
        parser.error("Output already exists; choose a new --output directory to preserve results")

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    start_time = time.monotonic()
    images, labels, names, counts, records = load_sample(
        args.archive, args.samples_per_class, args.image_size, args.seed,
    )
    print(f"Decoded {len(images)} real colour images across {len(names)} classes", flush=True)
    config = CNNConfig(num_classes=len(names), convs_per_block=2, batch_norm=True, dropout=0.2)
    model = PlantDiseaseCNN(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    initial = evaluate_sample(model, images, labels, args.batch_size)
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    steps = 0
    for epoch in range(args.epochs):
        model.train()
        permutation = torch.randperm(len(images))
        total_loss = 0.0
        for start in range(0, len(images), args.batch_size):
            indices = permutation[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(images[indices])
            loss = nn.functional.cross_entropy(logits, labels[indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite real-image training loss")
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and (
                    parameter.grad is None or not torch.isfinite(parameter.grad).all()
                ):
                    raise RuntimeError(f"Missing or non-finite gradient: {name}")
            optimizer.step()
            total_loss += loss.item() * len(indices)
            steps += 1
        metrics = {"epoch": epoch + 1, "training_mode_loss": total_loss / len(images),
                   "training_sample_eval": evaluate_sample(model, images, labels, args.batch_size)}
        history.append(metrics)
        print(json.dumps(metrics), flush=True)

    preprocessing = {"variant": "color", "mode": "RGB", "resize": [args.image_size] * 2,
                     "interpolation": "Pillow bilinear", "pixel_scale": "divide by 255",
                     "normalisation": None, "augmentation": None}
    checkpoint_path = args.output / "sanity_checkpoint.pt"
    torch.save({"model_config": config.to_dict(), "model_state_dict": model.state_dict(),
                "class_names": names, "class_to_idx": {n: i for i, n in enumerate(names)},
                "preprocessing": preprocessing}, checkpoint_path)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    restored = PlantDiseaseCNN(CNNConfig.from_dict(saved["model_config"]))
    restored.load_state_dict(saved["model_state_dict"], strict=True)
    restored.eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored(images[:2]), model(images[:2]), rtol=0, atol=0)
        other_size = 256 if args.image_size == 128 else 128
        with ZipFile(args.archive) as archive:
            other_images = torch.stack([
                decode_image(archive, record["filename"], other_size) for record in records[:2]
            ])
        other_logits = restored(other_images)
        assert other_logits.shape == (2, len(names)) and torch.isfinite(other_logits).all()

    report = {
        "purpose": "Real-data architecture/training sanity check; no held-out evaluation",
        "archive": str(args.archive.resolve()), "archive_bytes": args.archive.stat().st_size,
        "variant_image_counts_by_class": counts, "class_names": names,
        "sample_records": records, "sample_size": len(images), "seed": args.seed,
        "model_config": config.to_dict(), "preprocessing": preprocessing,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "optimizer": {"name": "Adam", "lr": 1e-3, "batch_size": args.batch_size},
        "optimizer_steps": steps, "initial_training_sample_eval": initial, "history": history,
        "checks": {"finite_gradients_every_step": True, "checkpoint_logits_equal": True,
                   "real_image_resolutions": [args.image_size, other_size]},
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "pillow": pillow_version, "device": "cpu", "threads": 2},
        "elapsed_seconds": time.monotonic() - start_time,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved report and sanity checkpoint in {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
