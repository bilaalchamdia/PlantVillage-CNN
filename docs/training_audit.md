# Training and evaluation audit — 1 November 2026

Owner: Vivaan (CNN architecture). Training/evaluation recommendations are for
coordination with Zain; data/split recommendations also involve Farhan.
No architecture or hyperparameter changes are part of this audit.

## Scope and evidence

The actual archive and both model configurations have **38 classes**, not 39.
The reported 64.2% is the two-convolution/BN/dropout candidate's best unmodified
checkpoint at epoch 9: **244 correct out of 380**, or 64.2105%. Epoch 15 scored
51.8421%. Selection is by lowest validation loss, not final epoch.

Original evidence is preserved in `artifacts/training_diagnosis/`: the report,
split manifest and both best checkpoints. The original logs omitted per-epoch
training accuracy and evaluated training loss. `scripts/audit_training.py`
replays the same architecture, initialisation seed, input tensors, minibatch
ordering, optimiser and learning rate into a **separate** audit directory.
Every replayed update loss and validation loss must match the original within
1e-6 relative/absolute tolerance, and every validation confusion matrix must
match exactly. Added evaluation calls use no randomness or buffer updates.
Recovered metrics are measured replay results, not guessed historical values.

## 1. Epoch metrics

The tables are populated from the verified replay. Training-set accuracy and
loss are measured in `eval()` after each epoch, so they are comparable to
validation metrics. The mean loss observed during training updates is a
different quantity because weights change and BN/dropout behave differently;
it is preserved separately in the CSV.

### baseline

| Epoch | Update loss (train mode) | Train loss (eval) | Train accuracy | Validation loss | Validation accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.6366 | 3.6080 | 2.76% | 3.6014 | 2.89% |
| 2 | 3.5452 | 3.4563 | 6.97% | 3.5057 | 7.37% |
| 3 | 3.4147 | 3.3030 | 9.67% | 3.3872 | 11.58% |
| 4 | 3.2606 | 3.0899 | 17.50% | 3.2078 | 17.37% |
| 5 | 3.0707 | 2.9859 | 15.86% | 3.0773 | 15.26% |
| 6 | 2.9169 | 2.8412 | 22.70% | 2.9556 | 22.37% |
| 7 | 2.8027 | 2.6876 | 24.80% | 2.8087 | 24.47% |
| 8 | 2.6597 | 2.5236 | 29.67% | 2.6431 | 27.63% |
| 9 | 2.4773 | 2.3418 | 34.41% | 2.4893 | 32.63% |
| 10 | 2.3412 | 2.1836 | 42.04% | 2.3142 | 39.74% |
| 11 | 2.1418 | 2.0127 | 42.89% | 2.1594 | 38.16% |
| 12 | 2.0625 | 2.0193 | 41.18% | 2.1305 | 41.32% |
| 13 | 1.9549 | 1.8007 | 48.82% | 1.9243 | 47.11% |
| 14 | 1.8598 | 1.9143 | 43.29% | 2.0317 | 45.79% |
| 15 | 1.7574 | 1.6245 | 52.04% | 1.7253 | 52.63% |

### two_conv_bn

| Epoch | Update loss (train mode) | Train loss (eval) | Train accuracy | Validation loss | Validation accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.1282 | 3.2417 | 12.57% | 3.2329 | 12.37% |
| 2 | 2.5198 | 2.1647 | 50.13% | 2.2394 | 46.58% |
| 3 | 2.1870 | 1.8619 | 55.72% | 1.9323 | 52.63% |
| 4 | 1.9405 | 2.0242 | 44.54% | 2.0784 | 44.74% |
| 5 | 1.7201 | 1.6521 | 54.74% | 1.8178 | 52.37% |
| 6 | 1.5930 | 1.9075 | 41.32% | 2.0702 | 40.00% |
| 7 | 1.4545 | 1.8373 | 47.11% | 1.9290 | 44.47% |
| 8 | 1.3235 | 1.3265 | 63.29% | 1.4764 | 60.53% |
| 9 | 1.2744 | 1.1601 | 66.32% | 1.3198 | 64.21% |
| 10 | 1.1832 | 1.5250 | 56.12% | 1.7354 | 50.79% |
| 11 | 1.0757 | 1.5777 | 55.20% | 1.7926 | 51.32% |
| 12 | 1.0394 | 2.3171 | 42.89% | 2.5490 | 39.47% |
| 13 | 1.0045 | 1.6876 | 49.93% | 1.7937 | 51.58% |
| 14 | 0.9707 | 1.3607 | 61.05% | 1.5939 | 55.79% |
| 15 | 0.8574 | 1.3331 | 58.68% | 1.6147 | 51.84% |

All 30 replayed epochs matched. Original files passed the SHA-256 preservation check.
See [the raw audit](../artifacts/training_audit/report.json) and [CSV](../artifacts/training_audit/epochs.csv).

## 2. Learning behaviour

The baseline ends at training accuracy 52.04%, loss 1.6245, and validation
accuracy 52.63%, loss 1.7253. Similar low training/validation performance and an
improving loss curve support underfitting or insufficient optimisation at this
budget. They do not isolate architectural capacity from training duration.

The deeper candidate's update loss continues falling, but validation fluctuates
and the best unmodified result is at epoch 9. Its final eval-mode training
accuracy is 58.68% versus 51.84% validation: a 6.84 percentage-point gap. A gap
exists, but the instability and controlled BN result prevent attributing the
whole shortfall to classic overfitting. It is not steadily improving in
validation, and no architecture replacement is justified by these results.

## 3. Architecture and shapes

| Property | Preserved baseline | Current candidate |
| --- | --- | --- |
| Convolutions per block | 1 | 2 |
| Block channels | 32, 64, 128 | 32, 64, 128 |
| Convolution | 3×3, stride 1, padding 1 | Same |
| BatchNorm | Off | After every convolution; conv bias off |
| Activation | ReLU | ReLU |
| Downsampling | One 2×2 stride-2 max pool per block | Same |
| Head | GAP → linear 128→38 | GAP → dropout 0.2 → linear 128→38 |
| Trainable parameters | 98,150 | 292,358 |

At 128×128, both follow `[B,3,128,128] → [B,32,64,64] →
[B,64,32,32] → [B,128,16,16] → [B,128,1,1] → [B,128] → [B,38]`.
At 256×256, the three pooled spatial sizes are 128, 64 and 32, with the same
head/output. Extra convolutions preserve spatial size. All weights are trained
from scratch; there is no pretrained backbone or hidden fully connected layer.

See `plant_disease_cnn/model.py` and `docs/architecture.md` for the implementation
and full layer-level parameter derivation.

## 4. Optimisation configuration

Both larger runs use Adam, learning rate 0.001, betas (0.9, 0.999), epsilon 1e-8,
weight decay 0 and AMSGrad off. Batch size is 32, with a final training batch of
16 (1,520 images: 48 batches). Each completes 15 epochs and 720 updates on CPU
with two threads. Initialisation and shuffle seed are 42; split seed is 31415.

There is **no learning-rate scheduler and no early stopping**. Saving the
lowest-validation-loss checkpoint does not stop training. The saved baseline
checkpoint is epoch 15; the candidate checkpoint is epoch 9. Checkpoints contain
model state/configuration and label/preprocessing metadata, but not optimiser
state, so they are not exact training-resumption checkpoints.

## 5. Data, labels, balance and leakage

Only the colour variant is used. The full archive's colour folder contains
54,305 image entries and 38 class folders. Counts range from 152
(`Potato___healthy`) to 5,507 (`Orange___Haunglongbing_(Citrus_greening)`), roughly
a 36:1 imbalance. The development sample is instead balanced: exactly 40
training and 10 validation images per class. Majority-class dominance therefore
does not explain this particular validation score. These sampled metrics do not
describe the full archive's original class distribution.

Full per-class filename splitting produces 37,997 training, 8,146 validation and
8,162 provisional test entries, approximately 70/15/15. The actual training run
uses only 1,520 and 380 of these respectively. All split filename sets are
disjoint. The same sorted class-folder list defines both label mappings; decoded
labels are int64 in [0,37], and every sampled path was checked against its label.

Selected train/validation files have no identical SHA-256 file content across
sets. The audit also checks hashes of original-resolution decoded RGB pixels:
there is no exact decoded-pixel overlap. This does **not** rule out same-leaf,
near-duplicate or visually related photographs. No grouped split was performed.

Provenance limitation: the earlier 76-image smoke run overlaps 55 full training,
10 full validation and 11 provisional test entries. Of the selected development
images, five training images and one validation image appeared in that smoke
run. Both larger models start from fresh random weights and their actual
training/validation sets are disjoint, but this is not a pristine final
evaluation protocol. Before freezing the final test set, exclude all images
already used for development and resolve related-image grouping with Farhan.

## 6. Preprocessing consistency

Both sets use the same `decode_image` function: Pillow RGB conversion, bilinear
resize to 128×128, HWC→CHW conversion, float32, then division by 255. All 1,900
selected source images were decoded and found to be RGB 256×256; resulting
training and validation tensor ranges are both [0,1]. There is no augmentation
and no per-channel mean/std normalisation. That absence is not a train/validation
mismatch or proof of a bug in a model trained from scratch.

There are no training-derived normalisation estimates fitted on validation.
The BN recalibration diagnostic uses **training images only**.

## 7. Logits, loss and modes

`PlantDiseaseCNN.forward()` returns the final linear layer directly. There is
no softmax inside the model. `nn.functional.cross_entropy` receives raw `[B,38]`
logits and `[B]` integer class indices; this is the functional form of
`nn.CrossEntropyLoss`. All samples are equally weighted and label smoothing is
zero. Every update clears gradients, computes loss, backpropagates, verifies
finite gradients and calls the optimiser.

Each training epoch calls `model.train()`. Evaluation calls `model.eval()` and
`torch.inference_mode()`. Thus dropout is disabled and BN uses running buffers.
The following epoch restores training mode. No forgotten train/eval switch was
found. The presence of correct mode switches does not guarantee that BN's
running estimates are well matched to rapidly changing features.

## 8. Validation aggregation

The original evaluator processes every validation image without dropping the
last batch: 11 batches of 32 plus one of 28. Predictions are `argmax(dim=1)`.
Accuracy is the confusion-matrix diagonal sum divided by **380**, not an
unweighted average of batch accuracies. Cross-entropy is summed over individual
examples and divided by 380. Macro-F1 averages across all 38 classes.

The replay checks that each validation confusion matrix totals 380 and each
training confusion matrix totals 1,520. An independent best-checkpoint pass uses
batch size 17, explicit prediction/target lists and per-example losses to verify
the same totals and scores; model buffers must remain unchanged during inference.

## 9. Three most likely contributors, ranked by evidence

1. **BN running-statistics mismatch: direct controlled evidence.** At the same
   epoch-9 weights, training-only recalibration changes validation accuracy from
   64.21% to 74.21%, loss from 1.3198 to 1.1234, and macro-F1 from 0.6218 to
   0.7275. The original 76-image checkpoint showed the same phenomenon, from
   6.58% to 34.21% on its training sample. This demonstrates a contributor;
   recalibration alone does not prove the final pipeline is fixed. BN's
   training/evaluation distinction is documented in
   [PyTorch](https://docs.pytorch.org/docs/2.11/generated/torch.nn.BatchNorm2d.html).
2. **Incomplete or unstable optimisation at the current budget: curve evidence.**
   The baseline is still improving at 15 epochs with similarly low train/val
   scores. The candidate's validation regression after epoch 9 coexists with
   falling update loss and BN sensitivity. Constant LR 0.001, duration and
   running statistics need isolated checks. It is not proven that the LR is too
   high or that more epochs alone would solve the candidate's behaviour.
3. **Limited training diversity: plausible, not causally established yet.** Only
   40 images per class are trained on (about 2.8% of colour images), without
   augmentation. This restricts the variation available for learning. Its
   contribution needs a controlled data-scaling experiment; it must not be
   confused with class imbalance in the balanced development subset.

The observed split/provenance limitations affect confidence in generalisation,
but leakage would generally inflate performance rather than explain low scores.
The evidence does not establish a wrong number of outputs, wrong loss, swapped
labels, inconsistent transforms or an incorrect validation denominator.

## Controlled experiments and ownership

| Experiment | One factor varied | Held fixed | Ownership |
| --- | --- | --- | --- |
| BN diagnostic replication | Saved buffers versus train-only recalibrated buffers | Same checkpoint weights, transforms, validation images | Zain; Vivaan interprets BN design |
| Training-duration check | 15 versus 30 epochs | Architecture, data, LR, batch size and seeds | Zain |
| LR check, if instability persists | 0.001 versus 0.0003 | Architecture, data, batch size, updates and seed | Zain |
| Data coverage | Nested 40 versus 80 training images/class | Architecture, validation set, LR and update budget | Farhan + Zain |

Run these separately, not as one combined change. Add per-epoch train/validation
loss, accuracy and macro-F1 to Zain's eventual tracking; distinguish train-mode
update loss from eval-mode training-set loss. Use matched seeds and repeat
promising comparisons before drawing architectural conclusions. Agree an
early-stopping policy with Zain before adding it; the current baseline did not
use one. Vivaan should defer further architecture changes until these checks
separate optimisation, inference-statistics and data limitations.
