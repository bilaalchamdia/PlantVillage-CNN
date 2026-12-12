"""Independently reproduce the saved prototype's train-only BN diagnostic."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import torch
from torch import nn

from plant_disease_cnn import CNNConfig, PlantDiseaseCNN
from scripts.diagnose_training import metrics
from scripts.real_data_sanity import decode_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=Path("artifacts/training_diagnosis"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/bn_verification"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(2)
    path = args.source / "two_conv_bn_best.pt"
    original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    manifest_path = args.source / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert checkpoint["class_names"] == manifest["class_names"]
    assert checkpoint["preprocessing"]["resize"] == [128, 128]
    datasets = {}
    with ZipFile(args.archive) as archive:
        for split in ("train", "validation"):
            records = manifest["selected"][split]
            images, targets = [], []
            for record in records:
                assert hashlib.sha256(archive.read(record["filename"])).hexdigest() == record["sha256"]
                images.append(decode_image(archive, record["filename"], 128))
                targets.append(record["class_index"])
            datasets[split] = torch.stack(images), torch.tensor(targets)
    config = CNNConfig.from_dict(checkpoint["model_config"])
    original, calibrated = PlantDiseaseCNN(config).eval(), PlantDiseaseCNN(config).eval()
    for model in (original, calibrated):
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, checkpoint["model_state_dict"][key], rtol=0, atol=0)
    train_x, _ = datasets["train"]
    val_x, val_y = datasets["validation"]
    before = metrics(original, val_x, val_y)
    before_state = {k:v.clone() for k,v in calibrated.state_dict().items()}
    # Explicitly keep dropout and other modules in eval mode. Only BN tracks inputs.
    norms = {name:module for name,module in calibrated.named_modules() if isinstance(module,nn.BatchNorm2d)}
    for module in norms.values():
        module.reset_running_stats()
        module.momentum = None
        module.train()
    indices = torch.randperm(len(train_x), generator=torch.Generator().manual_seed(123))
    with torch.no_grad():
        for batch in indices.split(16):
            calibrated(train_x[batch])
    calibrated.eval()
    for name, parameter in calibrated.named_parameters():
        torch.testing.assert_close(parameter, dict(original.named_parameters())[name], rtol=0, atol=0)
        assert parameter.grad is None
    after_state = {k:v.clone() for k,v in calibrated.state_dict().items()}
    after = metrics(calibrated, val_x, val_y)
    for key,value in calibrated.state_dict().items():
        torch.testing.assert_close(value,after_state[key],rtol=0,atol=0)
    layers = {}
    for name,module in norms.items():
        stats = {"original_momentum": 0.1, "calibration_momentum": None}
        for suffix in ("running_mean", "running_var", "num_batches_tracked"):
            key = f"{name}.{suffix}"
            a,b = before_state[key],after_state[key]
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            if suffix == "running_var":
                assert (a>=0).all() and (b>=0).all()
            stats[suffix] = {"before":a.tolist(),"after":b.tolist(),
                             "rms_change":(a.float()-b.float()).square().mean().sqrt().item()}
        layers[name] = stats
    saved = {**checkpoint, "model_state_dict": calibrated.state_dict(),
             "calibration": {"training_images":len(train_x),"batch_size":16,"shuffle_seed":123,
                             "gradient_updates":0,"source_sha256":original_hash,
                             "manifest_sha256":hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                             "scope":"38-class prototype, diagnostic only"}}
    output_checkpoint = args.output / "recalibrated_epoch9.pt"
    torch.save(saved, output_checkpoint)
    loaded = torch.load(output_checkpoint, map_location="cpu", weights_only=True)
    restored = PlantDiseaseCNN(CNNConfig.from_dict(loaded["model_config"])).eval()
    restored.load_state_dict(loaded["model_state_dict"],strict=True)
    with torch.inference_mode():
        torch.testing.assert_close(restored(val_x[:8]),calibrated(val_x[:8]),rtol=0,atol=0)
    reference = json.loads((args.source / "report.json").read_text())["development"]["runs"]["two_conv_bn"]
    for actual,expected in ((before,reference["best_checkpoint_validation"]),
                            (after,reference["best_checkpoint_recalibrated_validation"])):
        assert actual["confusion"] == expected["confusion"]
        assert math.isclose(actual["loss"],expected["loss"],rel_tol=1e-6,abs_tol=1e-6)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original_hash
    report = {"before":before,"after":after,"layers":layers,"training_images":len(train_x),
              "validation_images":len(val_x),"training_only":True,"parameters_identical":True,
              "original_buffers_restored_exactly":True,"recalibrated_checkpoint_roundtrip":True,
              "original_checkpoint_preserved":True,"source_sha256":original_hash}
    (args.output / "report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"before":{k:v for k,v in before.items() if k!='confusion'},
                      "after":{k:v for k,v in after.items() if k!='confusion'}},indent=2),flush=True)


if __name__ == "__main__":
    main()
