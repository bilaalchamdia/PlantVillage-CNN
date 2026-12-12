# Why the first real-data score was low

The initial run used 76 images (two per class), three epochs and only 30 Adam
updates. That is approximately 0.14% of the 54,305 colour images. It was a data
and architecture sanity check, not an adequately trained classifier. Uniform
38-class predictions have cross-entropy `ln(38) ≈ 3.6376` and expected accuracy
`1/38 ≈ 2.63%`; the initial loss of 3.6393 was almost exactly that starting point.

## Controlled checks actually executed

**BatchNorm statistics were a demonstrated contributor.** With the original
checkpoint, eval-mode accuracy on its 76 training images was 6.58%, and loss was
3.6772. A copy with the same learned weights, but running statistics recalculated
using only those training images, achieved 34.21% accuracy and loss 2.9579.
Every learned parameter was checked for exact equality between the two models.
Dropout was disabled during both evaluations. This isolates the effect of the
running statistics; it is not a new held-out performance result.

BatchNorm uses batch statistics while training and running estimates in
evaluation. With very few updates and rapidly changing upstream weights, those
estimates can lag. This is consistent with the observed gap; BN is not itself
a coding error. See [PyTorch's BatchNorm documentation](https://docs.pytorch.org/docs/2.11/generated/torch.nn.BatchNorm2d.html).
The recalibration routine is a diagnostic on a copy, not an automatic production
change. It must never use validation/test images to estimate training statistics.

**The model can memorise actual inputs.** A fresh two-convolution model with BN
and no dropout learned eight real images from eight classes to 100% eval-mode
training accuracy and loss 0.0307 after 75 updates. This is intentionally an
easy wiring test, not evidence of generalisation. It supports the image tensor,
folder-label, loss, gradient and optimisation paths functioning together.
Sampled source images were also inspected as RGB 256×256 leaf photographs.

## Larger development comparison

`scripts/diagnose_training.py` creates deterministic per-class 70/15/15 filename
splits of the colour variant. The resulting partition counts are 37,997 train,
8,146 validation and 8,162 test images. It uses just 40 images per class from
the training partition (1,520 total) and 10 per class from validation (380).
All partitions were checked for disjoint filenames. SHA-256 hashes of selected
file contents ruled out exact file-content duplicates across the selected
train/validation sets. The larger models never train on or evaluate their test
partition. A later provenance audit found that 11 provisional test members and
one selected validation image had appeared in the earlier 76-image smoke check.
The larger models are freshly initialised and have disjoint training/validation
inputs, but these partitions are not an untouched final benchmark. Before
freezing the final split, place all prior development images outside its test
partition and document their use. No final test accuracy is reported here.

These are development subsets, balanced by class rather than representative of
the archive's class frequencies. Same-leaf photographs and re-encoded or near
duplicates have not been grouped, so this is not a final leakage-audited split.

Both configurations use the same selected data, minibatch ordering seed, RGB
bilinear resizing to 128×128, `/255` scaling, Adam at 0.001, batch size 32 and
15 epochs (720 updates per model). Neither uses data augmentation. Best
checkpoints are selected by validation loss, not by looking at the test set.
The baseline and candidate differ in convolution count, BN and dropout together;
this is a comparison of whole configurations, not a causal ablation of each.

Raw metrics, per-epoch confusion matrices and configurations are in
[the experiment report](../artifacts/training_diagnosis/report.json). Exact
partitions and selected files are in
[the split manifest](../artifacts/training_diagnosis/split_manifest.json).

## Interpretation and next decisions

The first smoke-test score cannot establish that the architecture is poor.
Insufficient training/data coverage and the measured BN-statistics mismatch
explain why it was a weak basis for judging the model. They do not imply a
guaranteed final accuracy or explain every future error.

Use validation loss and macro-F1 to assess the longer run, retain the best
checkpoint, and inspect class-specific errors. Train on more of the reserved
training partition before increasing complexity again. Coordinate grouped
splitting and realistic augmentation with Farhan, and sufficient training,
validation monitoring and checkpoint selection with Zain. Repeated seeds and
isolated feature ablations are needed before claiming one architectural choice
is superior. Keep the test set untouched until model selection is complete.
