# Local model handoff — Phase12

Selected model: Phase10 seed42, epoch26, exported as the original V1 class-only
network. Phase7 .975659, Phase10 .976897, Phase11 .974201 macro-F1 on the same
Protocol E validation partition; Phase6 seed42 class sampler .97264. Phase8 is
user-terminated and has no completed selected-checkpoint evaluation. Fresh-seed
replications are not promoted retrospectively. Selection follows primary macro-F1,
not Cherry performance; this is a local research-demo selection, not certification.
Accuracy98.8275%, Cherry5/11, leaf63 0/6. Original sealed test remains unevaluated.

The auxiliary species head is removed from the inference export; original class
weights are unchanged. Exact logits match the original Phase10 checkpoint on
39training-only sentinels, one/class. Checkpoint hash and full label/preprocessing
contract: configs/selected_model.json. No training performed for this handoff.

## Run locally

From the project directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[inference]'
python -m unittest discover -s tests -q
python -m scripts.predict_image --image /absolute/path/to/leaf.jpg
```

Vivaan's existing .venv can be reused; do not recreate it unnecessarily.
The checkpoint exists locally at artifacts/phase12/selected_model.pt and is
intentionally excluded from Git. Teammates must receive this file through an
agreed authorised artifact channel, preserving its SHA256; no remote upload has
been performed. No model-hosting account or storage credentials are assumed.
A fresh clone will fail clearly until the checkpoint is supplied.

## Stable Python API for Adrian / application integration

```python
import json
from PIL import Image
from plant_disease_cnn.inference import Predictor

with open('configs/selected_model.json') as f:
    metadata = json.load(f)
predictor = Predictor('artifacts/phase12/selected_model.pt',
                      expected_sha256=metadata['checkpoint_sha256'])
with Image.open('/absolute/path/to/leaf.jpg') as image:
    result = predictor.predict(image, top_k=5)
print(result)
```

Load once per application process. `predict` accepts a Pillow image and returns
JSON-serialisable predicted_class and ranked class_id/label/probability entries.
This is a Python integration API, not a deployed HTTP service. The39class order
is immutable; background is an explicit label. RGB conversion, Pillow bilinear
128square resize and /255 match training. No EXIF transpose, crop, augmentation
or extra normalisation is inserted. eval/inference_mode used; default CPU.
Softmax values are uncalibrated probabilities, not verified diagnostic confidence.
Do not present the top label as a field-validated diagnosis.

Zain: retain training/evaluation protocol, per-class and Cherry caveats; record
ClearML task/run metadata when integration is authorised. Zoran: run portable
unit tests and hash/contract checks. Adrian: use the API for Gradio; checkpoint
must be supplied outside Git. Vivaan: architecture and selection evidence.
ClearML, Gradio and Spaces publishing are not configured by this local handoff.

## Exclusions and reproducibility

Git contains source, configs and lightweight docs, not images/datasets/weights.
Local artifacts/ retains historical experimental results and source snapshots.
Reports under docs/ summarise results; links into artifacts/ will be unavailable
in a source-only clone until the separately stored artifacts are supplied.
Recreating the export is explicit and refuses to overwrite an existing export:
`python -m scripts.prepare_handoff`. It requires the original local Phase10
checkpoint. Inference verification metadata is in inference_verification.json.
AI assistance implemented export/API, validation, exclusions and manual Git guide;
no independent botanical certification was performed.
