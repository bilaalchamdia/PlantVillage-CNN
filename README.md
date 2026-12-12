# PlantVillage CNN — Plant Disease Detector

An image classification application that uses a custom convolutional neural
network (CNN) to identify plant leaf conditions from uploaded images.
Built with Python, PyTorch and Gradio.

## Overview

The application classifies plant leaf images into 39 categories, including
healthy leaves, diseased leaves and a background-without-leaves category.
The CNN was trained from scratch on the PlantVillage dataset and integrated
into a browser-based Gradio interface.

Users can upload an image, request a prediction and view the five highest-scoring
classes. The interface displays readable class names and the model's softmax
scores.

The model is intended for research and demonstration, not verified diagnosis
of plant diseases in real-world environments.

## Features

- Custom CNN implemented in PyTorch.
- Image preprocessing matched to the selected model's training configuration.
- Interactive Gradio interface for image upload and prediction.
- Top-five ranked predictions with human-readable labels.
- Model checkpoint integrity verification using SHA-256.
- Data preparation, training and evaluation scripts.
- Recorded model evaluation with per-class metrics and visualisations.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Application and machine learning development |
| PyTorch | CNN training and inference |
| Pillow | Image loading and preprocessing |
| Gradio | Browser-based user interface |
| ClearML | Experiment tracking during development |
| Jupyter | Evaluation notebook and visualisation |

## Requirements

- Python 3.12 is recommended for running the Gradio prototype.
- Git, or a ZIP download of the repository.
- The selected trained model checkpoint (see Model setup below).

The application runs locally on the CPU by default. A GPU is not required
for inference. Internet access is needed to install dependencies.

## Installation

### 1. Download the repository

Select **Code → HTTPS** on GitHub and copy the repository URL.

```bash
git clone YOUR_REPOSITORY_URL
```

Replace `YOUR_REPOSITORY_URL` with the URL copied from GitHub, then enter
the downloaded repository directory. Alternatively, select **Code →
Download ZIP** and extract the archive.

Run the remaining commands from the directory containing `app.py`.

### 2. Create a virtual environment

On macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file specifies Gradio 6.32.0, PyTorch 2.6 or later
(below version 3) and Pillow 10 or later.

## Model setup

The repository contains source code, model configuration and evaluation
results. The trained checkpoint and full dataset are not stored in Git.

The application uses the selected Phase10 V1 inference checkpoint,
trained with seed 42 and selected at epoch 26. Its configuration and
label mapping are stored in `configs/selected_model.json`.

Obtain the regenerated inference checkpoint (`selected_model.pt`) through
an authorised distribution channel, then create the following directory
if it does not already exist:

```bash
mkdir -p artifacts/phase12
```

On Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force artifacts/phase12
```

Place the file in the following location:

```text
artifacts/phase12/selected_model.pt
```

Expected SHA-256:

```text
92731504770c1201084f2bc96bab833110e61c54c4d54773c5111b44c488d0af
```

To verify the file on macOS:

```bash
shasum -a 256 artifacts/phase12/selected_model.pt
```

On Linux:

```bash
sha256sum artifacts/phase12/selected_model.pt
```

On Windows PowerShell:

```powershell
Get-FileHash .\artifacts\phase12\selected_model.pt -Algorithm SHA256
```

The inference code also checks this hash, the model architecture, dataset
revision, label order and preprocessing contract before loading the model.

### Checkpoint provenance

The inference checkpoint was regenerated from the original Phase10 seed42
checkpoint, using the repository's `scripts/prepare_handoff.py` export
script. The source checkpoint's SHA-256 matches the original recorded
`source_sha256` in the model configuration. All 50 tensors of the exported
class network exactly match the corresponding source tensors. The predictor
was tested on three synthetic images and produced the same logits as the
class-only network loaded directly from the source checkpoint.

The regenerated file has a different binary SHA-256 from the historical
inference export used in the saved evaluation:

```text
4db40b76f1788373ad0de09a0b0607f2a9fab9b4be0d61bd44348cd4b79a8fa0
```

The current configuration uses the regenerated file's SHA-256 shown above.
All other model configuration values are unchanged. No retraining or new
reserved-test evaluation was performed; the saved evaluation files retain
their original checkpoint and configuration hashes.

**The model weights are not bundled with this source-only repository.**
The web interface can launch without the checkpoint, but predictions
require the correct file. A public download link is not currently provided.
Do not download an untrusted or unrelated checkpoint as a substitute.

## Running the application

Start the Gradio interface:

```bash
python app.py
```

Open the local URL printed in the terminal, normally
[http://127.0.0.1:7860](http://127.0.0.1:7860).

1. Select a plant leaf image using **Upload Plant Leaf**.
2. Click **Predict Disease**.
3. Review the five ranked classes and their scores under **Disease Predictions**.
4. Use **Clear** to reset the input and results.

The trained model is loaded on the first prediction and reused by the
application for subsequent requests.

Press Ctrl+C in the terminal to stop Gradio.

## Command-line inference

The same predictor can be used without the Gradio interface:

```bash
python -m scripts.predict_image --image "/path/to/leaf.jpg"
```

Replace the example image path with a valid local image. This command
returns the predicted class and ranked scores in JSON format. It requires
the same selected checkpoint as the web application.

## Model architecture

The selected V1 network is a custom 39-class CNN trained from scratch.
It contains approximately 1.18 million parameters.

| Component | Configuration |
|---|---|
| Input | 128 × 128 RGB image |
| Convolutional stages | Four stages, two 3 × 3 convolutions per stage |
| Channels | 32, 64, 128, 256 |
| Normalisation | Batch normalisation |
| Activation | ReLU |
| Spatial pooling | Max pooling in the first stage |
| Classification head | Global average pooling, dropout 0.2 and 39 class outputs |

During inference, each image is converted to RGB, resized to 128 × 128
using bilinear interpolation and scaled to the range 0–1. The resulting
tensor is processed by the CNN, and softmax is applied to the output
logits to rank the predicted classes.

The model uses evaluation mode and inference mode, with no training
augmentation during prediction.

## Dataset and evaluation methodology

The dataset used for the final model was
[DScomp380/plant_village](https://huggingface.co/datasets/DScomp380/plant_village/tree/5ce680f815ea9fab7b6f8346ae4c71e7099696a5)
at pinned revision `5ce680f815ea9fab7b6f8346ae4c71e7099696a5`.

It contains 55,447 images across 39 classes. The final Protocol E split
groups images with known shared physical-leaf identities and quarantines
rows according to the project's independence protocol.

| Partition | Images |
|---|---:|
| Training | 22,186 |
| Validation | 4,776 |
| Reserved test | 8,319 |
| Quarantined | 20,166 |
| Total | 55,447 |

The model was trained using cross-entropy loss, AdamW optimisation,
class-aware sampling and learning-rate scheduling. The final checkpoint
was selected by validation macro-F1 before the reserved test evaluation.

## Results

The recorded Protocol E evaluation of the selected model produced:

| Metric | Validation | Reserved test |
|---|---:|---:|
| Images | 4,776 | 8,319 |
| Accuracy | 98.83% | 98.35% |
| Macro-F1 | 97.69% | 97.92% |
| Top-five accuracy | 99.85% | 99.75% |

These figures are from the saved evaluation of the historical inference
export, not a new evaluation of the regenerated file or a live estimate
of field performance. The reserved test set was evaluated after model
selection. Earlier image-level split results are not directly comparable
because photographs of the same physical leaves could appear across
partitions.

The evaluation notebook presents the complete workflow, class balance,
confusion matrix, per-class F1 scores, calibration analysis and sample
predictions.

- [Evaluation notebook](notebooks/plantvillage_evaluation.ipynb)
- [Saved test results](results/protocol_e/test_results.json)
- [Saved validation verification](results/protocol_e/validation_check.json)
- [Test results by leaf identity](results/protocol_e/test_identity_split.json)

## Limitations

- PlantVillage images are predominantly captured in controlled conditions;
  performance on field photographs may differ substantially.
- Physical-leaf independence is not fully certified because some images
  have unresolved leaf identities. Of the 8,319 test images, 6,371 have
  confirmed physical-leaf identities; accuracy on that subset is 98.10%.
  The overall test scores must be interpreted with this qualification.
- The selected model comes from a single training run, and the validation
  results showed unresolved generalisation issues for Cherry classes
  (5 of 11 validation images correctly classified, including 0 of 6
  for leaf group 63).
- Scores shown by Gradio are uncalibrated softmax outputs, not verified
  diagnostic confidence.
- Results should not be used as a substitute for expert plant diagnosis.

## Project structure

```text
.
├── app.py                         # Gradio frontend
├── configs/                       # Model and experiment configuration
│   └── selected_model.json
├── plant_disease_cnn/             # CNN, inference and research modules
├── scripts/                       # Data, training, evaluation and utility scripts
├── docs/                          # Architecture and experiment records
├── notebooks/                     # Evaluation notebook and figures
├── results/protocol_e/            # Recorded validation and test results
├── tests/                         # Automated tests
├── requirements.txt               # Application dependencies
├── pyproject.toml                 # Package metadata and optional dependencies
└── README.md
```

The `artifacts/` directory is created locally for checkpoints, datasets
and generated experiment outputs. Historical research scripts may require
these separately distributed inputs.

## Testing

With the virtual environment activated, run the application tests:

```bash
python -m unittest discover -s tests -p "test_app.py" -v
```

For the wider research and development test suite, install optional
research dependencies and run:

```bash
python -m pip install -e ".[research]"
python -m unittest discover -s tests -v
```

The source includes tests for model architecture, inference contracts,
data handling, research utilities and frontend behaviour. Historical
experiment reproduction requires the corresponding data and artifacts.

## Contributors

PlantVillage-CNN was developed collaboratively by a King's College London
group. This repository is a portfolio copy of the shared project and
is not presented as the work of a single developer.

The following responsibilities reflect the team's recorded integration
contract and development roles:

| Contributor | Main area of responsibility |
|---|---|
| Vivaan | Project lead, CNN architecture and model development |
| Farhan | Dataset preparation, preprocessing and class mapping |
| Zain | Model training and evaluation protocol |
| Dzak | Experiment tracking and experiment configuration |
| Adrian | Model restoration and inference integration |
| Bilaal Chamdia | Gradio frontend development and trained model integration |
| Zoran | Quality assurance, testing and validation |

### My contribution — Bilaal Chamdia

My primary responsibility was developing the Gradio interface and
connecting it to the team's trained CNN. I implemented the image upload,
prediction and clear controls, converted the model's class names into
readable labels, and integrated the predictor to display the five
highest-scoring classes.

I worked with the team to connect the frontend to the selected model,
maintain compatibility with the inference API and communicate the
limitations of the predictions clearly to the user.

The model architecture, training, dataset work and wider evaluation
were collaborative efforts. Further development and experiment records,
including the original AI-assistance disclosures, are retained in `docs/`.

## Data and model attribution

The dataset, third-party libraries and trained model artifacts remain
subject to their respective ownership and usage terms. The model weights,
full dataset, private configuration and experiment credentials are not
included in this source repository.
