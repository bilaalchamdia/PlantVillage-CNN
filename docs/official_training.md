# First full official training run

The default model now uses 39 classes. `PlantDiseaseCNN()` and
`CNNConfig()` agree with `COURSEWORK_BASELINE_CONFIG`. Prototype scripts request
38 outputs explicitly, and saved 38-class checkpoints reconstruct using their
stored configuration. No prototype weights were padded or relabelled.

## Dataset and split

Source: `DScomp380/plant_village`, revision
`5ce680f815ea9fab7b6f8346ae4c71e7099696a5`. All 55,447 official images are used
in the split: 38,811 train, 8,317 validation and 8,319 reserved test images.
All 39 classes occur in each partition. Exact decoded-pixel duplicate groups
remain in a single partition. Exact matches to previous Kaggle development
images and official model-check samples are forced into training. Related-leaf
and perceptual near-duplicate grouping remains unverified; the split is a
provisional research split, not a proven leaf-independent final benchmark.

`artifacts/official_cache_v1/manifest.json` records row identifiers, labels,
pixel hashes, partition membership and provenance. The uint8 cache contains
resized 128×128 RGB images; conversion to float and `/255` happens per batch.
Training/validation use the same deterministic bilinear resize, no additional
normalisation and no augmentation for this baseline run. Test records are not
evaluated or used for model selection. Cache preparation reads them to identify
duplicate groups before splitting.

## Fixed first-run configuration

- Custom baseline: 32/64/128 channels, one convolution per block, ReLU, max
  pooling, GAP and a 39-logit linear head; 98,279 trainable parameters.
- No BN or active dropout, preserving the simple reference architecture.
- Adam, learning rate 0.001, batch 64, five-epoch initial budget; no scheduler
  or early stopping. This is an initial run, not evidence of convergence.
- Seed 42; CPU with eight threads selected by a local throughput benchmark.
  Split seed 20261101.
- Best checkpoint chosen by lowest validation cross-entropy. Training-set
  eval metrics are recorded separately from metrics collected during updates.

Run from the project root:

```bash
.venv/bin/python -m scripts.train_official --threads 8
```

Existing result directories are protected from overwrite; use a new `--output`
for another run. Checkpoints include model configuration, optimiser state,
epoch, label order, transforms, dataset/split identifiers and RNG states.
Exact continuation support still needs a resume entry point; having the state
saved does not by itself implement a resume command.

## Results and inference

The running report is `artifacts/official_baseline_run1/report.json` and the
configuration is `configuration.json`. `best.pt` and `last.pt` appear after
the first completed epoch. The final report verifies restored-checkpoint
predictions against the saved validation confusion matrix. No accuracy should
be claimed until measured in that report.

Use a saved trained checkpoint for a local prediction:

```bash
.venv/bin/python -m scripts.predict \
  --checkpoint artifacts/official_baseline_run1/best.pt \
  --image "/absolute/path/to/leaf.jpg"
```

This restores the saved transform, checks the official label contract, uses
eval/inference mode, and applies softmax only after logits for display. These
probabilities are model scores, not demonstrated calibrated confidence.

This standalone baseline runner is for handoff to Zain's training/evaluation
workstream; Farhan should review and extend split/grouping and transforms.
It does not replace their future modular production pipeline.

## Measured results — initial five epochs

| Epoch | Train accuracy (eval) | Validation accuracy | Validation loss | Validation macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 49.14% | 49.43% | 1.7519 | 0.3332 |
| 2 | 64.34% | 64.71% | 1.2245 | 0.5363 |
| 3 | 71.08% | 71.59% | 0.9514 | 0.6204 |
| 4 | 69.90% | 70.23% | 0.9616 | 0.6141 |
| 5 | 78.95% | 78.77% | 0.7064 | 0.7283 |

Best checkpoint: epoch 5, selected by validation loss. Restored-checkpoint predictions reproduced the validation confusion matrix. Test images were not evaluated. Five epochs do not establish convergence or field robustness.

Raw results: [JSON](../artifacts/official_baseline_run1/report.json) and [epoch CSV](../artifacts/official_baseline_run1/epochs.csv).

## Observed limitations

Best validation macro-F1 is **0.7283**. Aggregate accuracy hides class variation:
`Apple___Cedar_apple_rust` recall is 8/41 (19.51%), `Grape___Black_rot` is
72/177 (40.68%), and `Tomato___Early_blight` is 68/150 (45.33%). Background
recall is 144/171 (84.21%). A local prediction command successfully restored
the final checkpoint, but the inspected car/background training example was
misclassified as `Tomato___Early_blight`; functional inference does not imply
every prediction is correct. These are measured failures to investigate with
Zain before describing this initial baseline as ready for deployment.

Training/evaluation accuracies are close at epoch 5 (78.95%/78.77%), so there
is no large aggregate generalisation gap at this budget. This supports checking
additional training and class-specific learning before adding stronger
regularisation. Future experiments must keep a stable split and change one
factor at a time. The near-duplicate/leaf-grouping limitation still applies.
