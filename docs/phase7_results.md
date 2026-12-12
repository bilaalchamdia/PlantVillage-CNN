# Phase 7 measured decision: no Cherry generalisation repair

Exactly one approved fresh seed-42 experiment is complete. The capped sampler
improves aggregate scores but **does not improve Cherry on any held-out group**.
No replication, optimisation grid, deployment, commit or push follows this result.

| Metric | Existing E class sampler | Phase 7 capped group sampler |
| --- | ---: | ---: |
| Overall accuracy | 98.618% | 98.786% |
| Macro-F1 | .97264 | .97566 |
| Validation cross-entropy | .05029 | .04802 |
| Cherry training recall | 49/49 | 49/49 |
| Cherry validation recall | 5/11 | 5/11 |
| Equal-group Cherry recall | 75% | 75% |
| Cherry F1 | .625 | .625 |
| Cherry validation cross-entropy | 5.116 | 5.363 |
| False-healthy errors / 3,682 diseased images | 3 | 4 |
| Selected / completed epochs | 22 / 24 | 26 / 30 |

Macro-F1 increases .00302 and accuracy .168 percentage points. The same
30-epoch maximum and loss-stopping rule produce different actual durations:
18.99 versus 23.51 recorded training minutes. This is a comparison under the
same stopping policy, not equal realised computation or evidence of a
statistically reliable benefit from one fit.

## All four E validation groups

| Author-derived leaf | Photos | Control correct | Capped sampler correct |
| --- | ---: | ---: | ---: |
| 58 | 2 | 2 | 2 |
| 60 | 2 | 2 | 2 |
| **63** | **6** | **0** | **0** |
| 62 | 1 | 1 | 1 |

Leaf 63 remains completely missed. The five previously correct images remain
correct. Cherry training CE falls from about .000203 to .0000406, while its
validation CE increases: better fitting of the available training views has
not transferred to this unseen leaf. No alternative checkpoint was chosen
because it had a more favourable Cherry score.

## The exposure change worked as intended

Expected Cherry exposure stays **182.02 draws/epoch**. The capped fit observes
**181.37/epoch**, versus **181.42** in the control. All 39 expected class masses
are preserved; actual class counts match exactly across the shared 24 epochs.

| Training leaf | Photos | Capped expectation / epoch | Capped observed / epoch | Control observed / epoch |
| --- | ---: | ---: | ---: | ---: |
| 57 | 1 | 11.14 | 11.30 | 3.46 |
| 26 | 22 | 63.15 | 61.93 | 82.71 |
| 5 | 22 | 63.15 | 64.27 | 81.08 |
| 54 | 1 | 11.14 | 11.53 | 4.25 |
| 55 | 1 | 11.14 | 10.53 | 3.42 |
| 61 | 1 | 11.14 | 11.00 | 3.71 |
| 59 | 1 | 11.14 | 10.80 | 2.79 |

The largest observed repetition of one photo in an epoch is 20. The approved
3× cap constrains expected repetition; it is not a hard maximum. Both complete
sampling streams replay exactly on index-only CPU loaders, including every
epoch audit and the final RNG state. No images or models are needed for this
replay. The policy was not adjusted using validation outcomes.

## Gains, regressions and reliability

Per-class F1 increases for 19 classes, decreases for 12 and is unchanged for 8.
Healthy Pepper F1 improves .8889→.9310, but the largest decreases include healthy
Raspberry 1.0000→.9787, Peach bacterial spot 1.0000→.9880 and Strawberry leaf
scorch .9881→.9765. Corn grey leaf spot recall falls 2.67 percentage points,
Apple scab 2.44 points, and healthy Cherry 2.08 points. Recall and F1 can move
in different directions because precision also changes. Every class and
support is retained in the linked comparison CSV.

Global ECE changes .00341→.00382; conditional Cherry ECE .2983→.3170 on only
eleven correlated photos. Softmax probabilities remain uncalibrated. Synthetic
robustness results are recorded but do not establish field generalisation.

## Decision and most defensible next step

The run fails the prospective Cherry-repair criterion. Correctly redistributing
the available leaves is insufficient in this experiment, despite stronger
training fit. It does not prove that group balancing can never help; it does
remove evidence for treating this policy as the present Cherry fix.

**Prioritise additional independently sourced, identity-documented diseased
Cherry leaves**, rather than another sampler/augmentation/capacity grid. New
biological subjects and varied disease appearances/capture conditions supply
information that repeating the same seven leaves cannot. Record leaf, plant
and scene identities and verified disease labels; allocate future modelling
and genuinely independent evaluation groups prospectively. Do not release
sealed-test relatives from quarantine or tune against leaf 63's six photos.

Acquisition/appearance differences remain plausible, not causally isolated.
Four repeatedly used validation groups, one seed, post-hoc intervention choice
and unresolved identities elsewhere prevent a population-generalisation claim.
The current evidence does not justify increasing architecture capacity first.
Zain owns the training/evaluation coordination; Farhan owns data coordination;
Vivaan's architecture remains unchanged.

## Integrity and reproducibility

Only the sampling policy changed. Original random initial weights, architecture,
preprocessing, optimiser/scheduler, seed, batch size and checkpoint rules match
the E control. The training-step implementation is unchanged. CPU and MPS
synthetic exact-resumption checks cover BN/dropout/model/optimizer/scheduler/RNG.
The default 79-test suite passes with one Metal-only test skipped there; that
test passed in its separate explicit Metal run.

All **889 protected Phase 6 files/documents** and the earlier **950/68/21-file
snapshots** are unchanged. Manifests and validation membership are preserved;
the sealed test is unscored and quarantine is unchanged. Full physical-leaf
independence remains uncertified. A report-only missing-variable error was
corrected after evaluation; its log/source and partial output were preserved.
Training and model evaluation were not rerun.

[Full measured comparison and learning curves](../artifacts/phase7/comparison/report.md) ·
[All-class F1/precision/recall changes](../artifacts/phase7/comparison/per_class_comparison.csv) ·
[Actual training-group exposure](../artifacts/phase7/comparison/training_group_exposure.csv) ·
[Per-epoch losses and metrics](../artifacts/phase7/comparison/epochs.csv) ·
[New experimental checkpoint](../artifacts/phase7/cap3_seed42/best.pt).
