"""Validate the fresh official baseline on one real image from every class."""

import json
from pathlib import Path

import torch
from torch import nn

from plant_disease_cnn import (
    CNNConfig, COURSEWORK_BASELINE_CONFIG, COURSEWORK_CLASS_NAMES,
    COURSEWORK_DATASET_ID, COURSEWORK_DATASET_REVISION, PlantDiseaseCNN,
)


def main():
    output = Path("artifacts/coursework_baseline_check")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    sample = torch.load("artifacts/official_dataset/class_samples.pt", weights_only=True)
    assert tuple(sample["class_names"]) == COURSEWORK_CLASS_NAMES
    assert sample["dataset_revision"] == COURSEWORK_DATASET_REVISION
    assert sample["labels"].tolist() == list(range(39))
    model = PlantDiseaseCNN(COURSEWORK_BASELINE_CONFIG).train()
    initial = {k:v.clone() for k,v in model.state_dict().items()}
    for start in range(0,39,8):
        model.zero_grad(set_to_none=True)
        logits = model(sample["images"][start:start+8])
        targets = sample["labels"][start:start+8]
        assert logits.shape == (len(targets),39) and torch.isfinite(logits).all()
        loss = nn.CrossEntropyLoss()(logits,targets)
        assert torch.isfinite(loss)
        loss.backward()
        for name,parameter in model.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(),name
    # Backpropagation was checked; no optimiser updates or official training occurred.
    for key,value in model.state_dict().items():
        torch.testing.assert_close(value,initial[key],rtol=0,atol=0)
    model.eval()
    with torch.inference_mode():
        before = model(sample["images"][:2])
    checkpoint = {"model_config":model.config.to_dict(),"model_state_dict":model.state_dict(),
                  "class_names":list(COURSEWORK_CLASS_NAMES),"dataset":COURSEWORK_DATASET_ID,
                  "dataset_revision":COURSEWORK_DATASET_REVISION,"optimizer_updates":0,
                  "status":"initialised and checked, not trained"}
    path = output / "initialised_39_class_baseline.pt"
    torch.save(checkpoint,path)
    saved = torch.load(path,weights_only=True)
    restored = PlantDiseaseCNN(CNNConfig.from_dict(saved["model_config"])).eval()
    restored.load_state_dict(saved["model_state_dict"],strict=True)
    with torch.inference_mode():
        torch.testing.assert_close(restored(sample["images"][:2]),before,rtol=0,atol=0)
    report = {"real_classes_exercised":39,"labels":sample["labels"].tolist(),
              "model_config":model.config.to_dict(),"parameters":sum(p.numel() for p in model.parameters()),
              "finite_logits":True,"finite_gradients_all_parameters":True,
              "checkpoint_roundtrip":True,"optimizer_updates":0,
              "source_records":sample["records"],"dataset_revision":COURSEWORK_DATASET_REVISION}
    (output / "report.json").write_text(json.dumps(report,indent=2)+"\n")
    print('Official 39-class baseline: real-image forwards, backwards and checkpoint restoration passed.',flush=True)


if __name__ == "__main__":
    main()
