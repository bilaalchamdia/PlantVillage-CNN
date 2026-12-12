# Directive 02 — recovered technical status

Update after recovery: at Vivaan's explicit request, the default constructor
now uses **39 classes**. Historical scripts explicitly request 38. Official
full-dataset baseline training has completed five epochs; current procedure/results are
documented in [official training](official_training.md). The dated recovery
findings below describe the state before that training run.

Verified on 1 November 2026 against local code, saved artifacts, pinned official
Parquet files and executed checks. No commits, pushes or repository administration
changes were made. The repository is on `main` with no commits; source files are
untracked. Generated datasets/checkpoints/results are ignored under `artifacts/`.

## Highest-priority finding

**The dataset mismatch is the highest-priority coursework correctness issue.**
The earlier code used the supplied Kaggle archive's colour images and 38 labels.
The required `DScomp380/plant_village` has 39 labels, including 1,143 images of
`Background_without_leaves` at index 4. Index 38 is `Tomato___healthy`.
All official labels and every image record have now been structurally audited
at revision `5ce680f815ea9fab7b6f8346ae4c71e7099696a5`.

The 38-class results remain valid **prototype** observations, subject to their
split limitations. The missing official class does not explain a low score
within the internally consistent 38-class validation task; it prevents that
task/checkpoint from satisfying the 39-class coursework requirement.

**BN statistics are the strongest measured prototype performance issue.** The
best original checkpoint and train-only recalibration independently reproduced:

| Prototype measurement | Epoch/condition | Correct / total | Accuracy | CE loss | Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline, best | 15 | 200 / 380 | 52.63% | 1.7253 | 0.5007 |
| Two-convolution candidate, best | 9 | 244 / 380 | 64.21% | 1.3198 | 0.6218 |
| Same candidate, final | 15 | 197 / 380 | 51.84% | 1.6147 | 0.4952 |
| Same epoch-9 weights, BN recalibrated | Training images only | 282 / 380 | 74.21% | 1.1234 | 0.7275 |

These numbers are not official 39-class accuracy or a final held-out benchmark.

## Recovered and completed

- Read architecture/configuration, both training diagnostics, evaluation logic,
  reports, manifests and checkpoints. Verified model counts and actual hooked
  layer shapes at 128 and 256; preserved `architecture.json`.
- Completed the audit replay: **30/30 epochs** across both models matched
  original update losses/validation losses within 1e-6 and exact validation
  confusion matrices. Recovered train-set eval loss/accuracy for every epoch.
  The [full audit](training_audit.md) contains all epoch rows; raw CSV/JSON are
  in `artifacts/training_audit/`.
- Independently counted predictions with batch size 17; confirmed the same
  200/380 and 244/380 totals and that inference did not change model buffers.
- Verified original artifact hashes remained identical after the replay.
- Reproduced the BN experiment from the original saved checkpoint and actual
  manifest records; verified strict restoration of every parameter/buffer,
  identical learned weights before/after calibration and no gradient updates.
  A separately saved recalibrated checkpoint round-tripped exactly.
- Downloaded both pinned official shards and checked **55,447/55,447** image
  records: all labels in range, all images decode, all 39 classes present.
  Found 23 additional exact duplicate records and no cross-label conflicts
  among identical decoded pixels.
- Added the explicit official label contract and named fresh baseline without
  changing prototype defaults or relabelling prototype data. The official
  baseline has 98,279 parameters and `[B,39]` logits.
- Ran **16 unit smoke tests**, all passing. Separately exercised one actual
  official image per class through forward/backward and checkpoint checks.
  The saved official baseline received zero optimiser updates: it is untrained.

## BN investigation details

All six BN layers restored finite means and nonnegative finite variances exactly.
The original epoch-9 buffers had `num_batches_tracked=432`, consistent with
9 epochs × 48 training batches. Original momentum was 0.1. Calibration reset
running statistics and used a cumulative average (`momentum=None`) over 95
deterministically shuffled training batches of 16, with dropout off and no
gradients. Validation inputs were never used to estimate statistics.

| BN layer | RMS mean change | RMS variance change |
| --- | ---: | ---: |
| Block 1 conv 1 | 0.0110 | 0.0005 |
| Block 1 conv 2 | 0.0270 | 0.0521 |
| Block 2 conv 1 | 0.0419 | 0.1014 |
| Block 2 conv 2 | 0.0496 | 0.2478 |
| Block 3 conv 1 | 0.0744 | 0.2317 |
| Block 3 conv 2 | 0.0624 | 0.4524 |

The code correctly switches train/eval modes and restores buffers; there is no
observed wrong-mode or missing-buffer loading bug. Identical deterministic
preprocessing is used for train/validation. Data distribution differences are
not ruled out statistically, but the same-weight controlled result demonstrates
that better-matched training statistics materially change inference. Small
batches and moving upstream features are plausible contributors; their separate
effects have not been isolated. Recalibration remains a diagnostic, not a
guaranteed fix for other checkpoints, splits or real-world images.

## What remains unverified or requires coordination

- **Farhan:** freeze the official label/order contract and a clean stratified,
  approximately 70/15/15 split. Group exact duplicates; investigate same-leaf
  and near-duplicate leakage and cross-source overlap with prior experiments.
  The provisional prototype split includes prior development images in its test
  partition, so it must not be promoted to a pristine final test split.
- Every official image decoded and had a valid metadata label; semantic disease
  annotation correctness for every image has **not** been independently proven.
- **Zain:** the initial logging omitted train accuracy; use the completed audit
  as evidence and log both modes explicitly in future runs. Current runs used
  Adam 0.001, batch 32, 15 epochs, no scheduler and **no early stopping**.
  Best-checkpoint selection alone is not early stopping. Save optimiser state
  for exact resumption; existing saved model checkpoints omit it.
- No official 39-class training, official model-selection comparison, final
  test accuracy, repeated-seed study or deployment verification has occurred.
- No new advanced architecture is justified yet. Preserve the baseline; test
  BN buffer policy, duration and data coverage separately with Zain before
  attributing gains to architecture. The existing baseline/candidate comparison
  changed depth, BN and dropout together, so it is not an individual ablation.

## Artifact map

| Location | Meaning |
| --- | --- |
| `artifacts/real_data_sanity/` | Original 76-image, 38-class smoke run |
| `artifacts/training_diagnosis/` | Preserved 38-class development experiment, split and best checkpoints |
| `artifacts/training_audit/` | Completed replay, epoch CSV, independent aggregation and hooked shapes |
| `artifacts/bn_verification/recalibrated_epoch9.pt` | Separately saved 38-class BN diagnostic checkpoint |
| `artifacts/bn_verification/report.json` | Reproduced metrics, full before/after BN buffers and invariants |
| `artifacts/dataset_metadata/` | Official metadata snapshots |
| `artifacts/official_dataset/` | Pinned shards, full structural audit, duplicate rows and real class samples |
| `artifacts/coursework_baseline_check/` | Fresh, untrained 39-class baseline and real-class validation report |

See [dataset contract and migration guidance](dataset_contract.md) and
[controlled experiment proposals](training_audit.md#controlled-experiments-and-ownership).
