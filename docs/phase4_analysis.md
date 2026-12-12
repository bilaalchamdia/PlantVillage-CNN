# Phase 4: measured findings and decisions

> **Independence audit update:** author metadata confirms that 6,074/8,317 historical validation images share a leaf identity with training. These scores are historical image-split results, not independent-leaf performance. See [the current handoff](INDEPENDENCE_HANDOFF.md). Full 39-class independence remains uncertified.

**Current decision:** Vivaan requested an overfitting diagnosis. New optimisation
decisions are frozen; see [the diagnosis and freeze](phase4_overfitting_diagnosis.md).
The predeclared replication is verification. It does not trigger switching to
the best-looking seed. Proposed follow-ups below are not scheduled work.

The completed seed-42 study reaches **8,300/8,317 correct (99.7956%) and
macro-F1 0.997134** with the existing V1 and train-only cumulative BN refresh.
The raw scheduled checkpoint already reaches 99.7235%/0.996144. No extra
learned parameters, pretrained weights, relabelling or split changes produce
this clean gain. This is a development-validation result, with known grouping
limitations. The [predeclared second-seed check](phase4_seed_check.md) is now
complete: fixed-CMA mean accuracy is 99.7836% and mean macro-F1 .997001 across
seeds 42/7. This is repeatability on the same partition, not independent data.

The full [measured table](phase4_measured.md) covers all 15 baseline/candidate/
buffer variants, every required scalar metric, computational measurements and
artifact locations. [The protocol](phase4.md) records exact settings, causal
limits, architecture mathematics and references. The headline below is not a
claim that one model dominates robustness or that 99% transfers to field images.

## What actually explains the clean improvement

The strongest controlled evidence is the **learning-rate policy**. Fixed-LR
and plateau AdamW runs have exactly matching recorded update/train-eval/
validation accuracy, CE and macro-F1 for epochs 1–10. The first LR reduction
takes effect in epoch 11. At that same epoch, raw accuracy changes from
97.7035% in the fixed-LR control to 99.3868% under scheduling; macro-F1 changes
from 0.972467 to 0.991869. This common-epoch comparison isolates the policy for
this seed more convincingly than comparing different final durations alone.

The scheduled run then reaches its 25-epoch cap, selecting epoch **22** by
macro-F1; the fixed-LR control stops at 16 under the same loss-patience rule
and selects epoch 11. The scheduler therefore also changes the realised
training duration. Its full selected-score gain includes that consequence.
Higher accuracy at an unselected epoch does not override macro-F1. Epoch 24,
for example, has lower CE than epoch 22 but lower macro-F1 and is not selected.

The initial AdamW-25 experiment changes optimiser, decay and budget together
relative to historical five-epoch Adam. It is **not** a duration-only control
or evidence that AdamW universally beats Adam. Within AdamW, additional updates
after epoch 5 improve the trajectory, but unstable inference remains at fixed
LR .001. Update CE falls while end-of-epoch training and validation deteriorate
together; epoch-15 training-eval accuracy is roughly 88%. This joint drop is
not explained by a large train/validation accuracy gap alone. Scheduling
produces a much more stable late trajectory. Its effects on learned weights,
effective AdamW decay steps and BN-statistic tracking are not separated here.

![Optimisation controls](../artifacts/phase4_evaluation/optimisation_learning_curves.png)

## BN sensitivity is reduced for the clean leader

The old augmented model improves 90.513%→97.740% after its frozen-weight BN
refresh, a **7.226 percentage-point** inference-state effect. For the selected
scheduled model, cumulative refresh improves 99.723%→99.796%, only **0.072
points** (six additional correct predictions). Raw performance is already high;
the new score does not rely on a similarly large corrective intervention.

For the unscheduled best weights, cumulative/EMA estimates give
98.798%/98.858%. For scheduled weights, cumulative/EMA give
99.796%/99.772%. Thus EMA is not consistently the better estimator. Later
unscheduled epoch-16 weights with cumulative refresh reach only 98.305%; a
later checkpoint is not automatically stronger. The raw states, refreshed
states, buffer distributions and per-layer changes all remain separate.

Every refresh uses the 38,811 **training** records, no augmentation, dropout
disabled, BN layers enabled, no gradients and zero optimiser updates. Learned
parameters are checked identical. Cumulative averaging is over batches, not
an exact sample-weighted population variance. Neither estimator constitutes
probability calibration. See the protocol for assumptions and momentum.

Augmented ablations still need a roughly five-point clean correction. The
study therefore does not establish that BN sensitivity is resolved for all
policies, all seeds or distribution shifts.

## Gains extend across classes, with remaining failures

Against the previous selected V1, the scheduled/CMA model improves per-class
F1 in **35 classes**, ties in four, and deteriorates in none on this partition.
It corrects 175 previous errors, retains 13 and introduces four: net errors
fall **188→17**, not a claim that every previously wrong image was fixed.

Apple cedar rust, grape black rot and tomato early blight recall becomes
**41/41, 177/177 and 150/150**, respectively. These finite supports do not imply
perfect population recall. The most remaining errors are tomato late blight
(5/286 missed), followed by northern corn leaf blight (2/148) and healthy
pepper (2/222). Potato healthy still misses 1/23, so one image shifts that
class's recall by 4.35 percentage points. Several remaining confusions cross
crop species while retaining a disease family, such as tomato late blight →
potato late blight (three images).

Diseased→healthy errors decline **10→0 among 5,883 diseased validation images**.
The healthy/diseased/background auxiliary analysis includes precision, recall,
F1 and support; background predictions on true leaves count as errors. It does
not replace 39-class disease/species evaluation.

All 17 failures were reconciled with the original Parquet source: official
label, original decoded pixel digest and freshly resized cache pixels match.
No source/cache/label-index mismatch was found. Some remaining examples are
atypical, including a dense-vegetation image labelled cherry healthy and a
pepper-fruit image labelled pepper healthy. They motivate independent expert
annotation review, **not** model-driven relabelling or a claim of a proven
error floor. Original-resolution copies and checks are in
`artifacts/phase4_source_error_audit/`.

Exhaustive current errors/top-five scores are in
`artifacts/phase4_selected_errors/errors.json` and `.csv`; the original 188
error records remain in `artifacts/phase4_errors/`.

![Representative remaining errors](../artifacts/phase4_selected_errors/representative_errors_readable.png)

## Robustness gives a different ranking

| Selected state | Clean accuracy | Clean macro-F1 | Noise .03 F1 | Noise .05 F1 | Blur F1 | False healthy |
|---|---:|---:|---:|---:|---:|---:|
| Previous augmented V1 + CMA | 97.740% | .9709 | .9068 | .5168 | .7901 | 10 |
| Scheduled AdamW + CMA | 99.796% | .9971 | .7997 | .2926 | .7382 | 0 |
| Noise max .05 + CMA | 97.403% | .9670 | .9350 | .7156 | .8110 | 14 |
| Early average pool + CMA | 97.271% | .9686 | .9403 | .5499 | .8617 | 7 |

Increasing only the training-noise maximum .03→.05 at the matched five-epoch
Adam budget improves raw noise-.05 macro-F1 .2488→.5184 and raw clean macro-F1
.9024→.9141. After the same cumulative refresh, noise macro-F1 improves
.5168→.7156, exceeding the original baseline's .6245. This is evidence that
training-noise coverage matters for this stress family. It costs .337 clean
accuracy points and .0039 clean macro-F1 relative to the previous selected V1,
and introduces more false-healthy/high-probability errors on clean images.
Brightness and edge-mask performance also fall. It is not a universal winner.

The early-average-pool architecture keeps **1,183,239 trainable parameters**
and unchanged convolutional/linear MACs. At the matched five-epoch budget,
its refreshed clean macro-F1 falls slightly, while blur macro-F1 increases
.7901→.8617, noise-.03 .9068→.9403, and noise-.05 .5168→.5499. The raw pooling
candidate has the highest observed blur macro-F1 (.9039), alongside lower
clean accuracy. The low-pass hypothesis receives condition-specific support;
the ablation has not established a better clean classifier or a universal
architecture advantage. Its five-epoch trajectory is not evidence of full
convergence. The default V1 continues to use max pooling.

The clean leader retains macro-F1 .9968 at noise .01 but degrades sharply
beyond that severity, reaching .0302 at noise .08. All candidates remain weak
at .08. Synthetic stress resistance is not demonstrated field generalisation;
edge masking also removes leaf tissue and cannot isolate background reliance.

![Robustness and noise severity](../artifacts/phase4_evaluation/robustness_panels.png)

## Probabilities remain conditional on the evaluation distribution

Clean CE improves .0720→.01202 and ECE .01447→.00107. Absolute incorrect
predictions above maximum softmax .9 decrease 11→8; they are still **8/17 of
the remaining errors**. Top-3 accuracy is 99.9519% and top-5 99.9760%; the raw
scheduled state has slightly better top-3 despite lower top-1/macro-F1.
This is another small trade-off rather than a dominance claim.

Under noise .05, the clean leader's ECE rises to **.4833**, compared with
.2348 for the previous selected model and .0587 for targeted-noise/CMA.
Low clean ECE therefore cannot justify treating every softmax value as
calibrated confidence. Reliability diagrams, outcome-conditioned probability
histograms and all bin counts remain available. No temperature scaling or
independent probability-calibration split has been fitted.

![Reliability under shift](../artifacts/phase4_evaluation/selected_reliability_shift.png)

## Cost, split integrity and scope

Clean gains use the existing 1.18M-parameter CNN and identical inference
operations. Seed-42 scheduled training takes 33.864 measured minutes including
epoch-end train/validation passes; BN cumulative refresh adds about 34 seconds.
Targeted-noise and pooling runs take 7.68 and 8.38 minutes, respectively.
Training durations are source-run costs; buffer variants are not additional
gradient runs. Original baseline training used CPU, so its duration is not a
fair architecture-speed control against MPS training.

The initial serial benchmark shows nearly twofold timing variation among
identical V1 topologies. Those raw measurements remain saved; they must not
be read as evidence that changing BN buffers accelerates the network. The
completed interleaved benchmark instead gives raw/CMA seed-42 medians
**.954/.962 ms at batch 1** and approximately 2,642/2,610 images/s at batch 64.
These are consistent with similar inference cost. Eight finalists were tested
in five shuffled rounds, with 20 warm-ups and 30 synchronised repetitions per
model/batch/round (150 timed values per batch/model), using float32 zero inputs
on Apple M4 Pro/MPS. Loading/transforms/transfers are excluded. No project
training was active; hardware/power/other OS variation remains uncontrolled.
All timings and round ranges are in `artifacts/phase4_interleaved_benchmark/`.

No exact cached 128-input pairs cross train/validation. The stronger DCT pHash
screen adds to the prior dHash audit, with 58 validation IDs in their union.
Excluding these flags gives the clean leader accuracy .997942/macro-F1 .997125,
close to the all-record headline, but this is only a post-hoc diagnostic.
The split is **not verified independent between leaves**. Perceptual similarity
is not a complete grouping method. The 8,319 reserved test records are not
evaluated, and extensive validation-guided development can make selected
scores optimistic. Twenty-one protected historical artifact hashes match.

Residual CNNs, attention and genuine original-image 256 training have not been
executed here. The first-pooling ablation is a real architectural experiment;
its narrow result does not prove V1 optimal. A larger network has not been
justified by these clean results, nor has its potential benefit been ruled out.

## Controlled follow-up and ownership

The predeclared seed-7 repeat is complete with best raw epoch 24. CMA accuracy
is 99.7716% and macro-F1 .996868, versus seed 42's 99.7956%/.997134. Across the
two runs, sample SD is .0170 accuracy percentage points and .000188 macro-F1.
The second run's 34.043-minute budget and patience were unchanged. Both have
zero false-healthy validation predictions, but error composition and robustness
differ. This is the same development partition. The earlier seed-42 CMA
candidate remains frozen; no best-seed switching takes place. All 17 states
and joined epoch/per-class records are consolidated in
`artifacts/phase4_final_comparison/`.

A next *performance* experiment would add the already-tested noise-.05
augmentation policy to the scheduled training profile, keeping architecture,
seed, split, optimiser, decay, budget and stopping policy fixed. This tests
whether its noise benefits coexist with high clean macro-F1. The combination
has **not** been run or claimed as a fix. It is preferable to changing pooling,
resolution, optimiser and regularisation together. Genuine 256/residual trials
remain alternatives if error analysis and matched budgets justify them.

Vivaan owns the pooling/architecture reasoning and saved model contract.
Coordinate scheduling, augmentation, stopping, BN and evaluation changes with
**Zain**. The study changes local experiment configurations, not shared team
deployment. No teammate messages, commits, pushes or merges have been made.
