# Phase 7: one controlled Cherry group-balancing fit

Vivaan approved exactly one fresh experiment. No additional seeds, CV fits,
architecture changes or optimisation grid follow automatically. This sampler
change is part of Zain's training/evaluation coordination; architecture remains
Vivaan's responsibility. No commits, pushes or teammate messages are authorised.

## Fixed comparison

The control is `artifacts/phase6/E_sqrt_class42/best.pt`. Its complete results
are reused, without rewriting or reevaluating Phase6 files. A new889-file
snapshot also protects all Phase6 results/source snapshots and its protocol
documents. Earlier preservation snapshots remain in force. Raw pixel mappings
are excluded from preservation hashing so sealed-test pixels are never read.

Protocol E's manifest stays
`b862a2c623ed5965b4ab23bfa160d438471d90953deb882be510ad37bfa04fde`.
All39 classes, original pixels/labels, preprocessing, known identity groups,
validation membership, sealed-test row IDs/order and quarantine remain fixed.
The protocol is exploratory and does not certify complete physical independence.

Fresh V1 uses seed42 and the same initial state hash as the control. No fitted
checkpoint supplies initial weights. V1 remains1,183,239 parameters, four
two-convolution stages32/64/128/256, BN/ReLU/pooling, GAP, dropout .2 and39 raw
logits. AdamW .001/weight decay .01, batch64, MPS float32,8threads/workers0,
Plateau patience2/factor.5, CE early-stop6 and maximum30epochs are unchanged.
Checkpoint selection remains macro-F1, lowerCE, higheraccuracy, earlier exact tie.

## Only changed factor: conditional training Cherry group exposure

The existing class-aware sampler gives class c mass proportional to sqrt(n_c).
Keep that mass for every class and retain22,186 replacement draws per epoch.
Only redistribute images within the49 training Cherry photos and seven
author-resolved groups:

`q_g = min(tau, 3*n_g/49)`, where `sum(q_g)=1`.

The Cherry image weight is `sqrt(49)*q_g/n_g`. Other image weights remain
exactly `1/sqrt(n_c)`. This gives each singleton q=3/49 and each22-photo group
q=17/49. Expected Cherry draws remain182.0215/epoch:11.1442 per singleton and
63.1503 per large group. The multiplier3 was pre-analysed from training counts;
no validation photo, prediction or CV metric determines these weights.

This is a cap on expected per-photo repetition relative to the current weighted
sampler, not a hard ceiling on observed counts. No rejection, hard quota, extra
augmentation, loss weighting or additional tuning parameter is introduced.

## Preflight and audit

Tests verify exact non-Cherry weights, all-class expected mass, the cap formula,
independence from held-row contents, rejection of unresolved Cherry training
identities, and exact checkpoint continuation. Tiny synthetic fixtures test
BN/dropout/AdamW/Plateau/model state and RNG on CPU and MPS. They are not dataset
experiments or model-performance evidence. The default suite has79 tests with
one explicit-Metal test skipped; that one was executed separately and passed.

Every epoch records all39 actual class counts, Cherry group counts, individual
Cherry photo repetition and unique sampled images. The report replays both old
and new RNG streams on index-only CPU loaders, comparing every recorded epoch
and the final loader RNG state. No image or model operation is needed for that
sampling audit. The first12 shared epochs already have exactly matching class
counts despite changed within-Cherry identities; final audit covers all epochs.

## Evaluation and decision boundary

The one fit is evaluated on the existing full E validation set with the fixed
classification/reliability/perturbation suite. The control's saved metrics and
predictions are reused. All four Cherry groups, per-class changes, false-healthy
errors, train/validation CE and curves, actual exposures and stopping duration
are reported. No checkpoint is selected by leaf63 recall.

Before the real fit, `artifacts/phase7/preregistration.json` defines a positive
review signal as increased Cherry image and equal-group recall, no loss on the
other held groups, and macro-F1 decline no more than .005 absolute. This margin
is approximately twice the previous three-seed macro-F1 SD and is not a claim of
statistical significance; every class regression remains visible.

If positive, propose replication and genuinely independent group-aware
evaluation for review, without running them. If unsuccessful, assess new,
independently sourced Cherry leaves rather than automatically searching more
hyperparameters. Four reused validation groups and adaptive exploratory design
cannot prove broad generalisation even if the selected checkpoint improves.

The serial driver is `scripts.phase7_execute`; all new outputs go under
`artifacts/phase7`. CPU reporting is `scripts.report_phase7`. Existing results
are protected from overwrite. Best and last checkpoints remain distinct, with
optimizer, scheduler, BN and CPU/MPS/loader RNG state preserved.
