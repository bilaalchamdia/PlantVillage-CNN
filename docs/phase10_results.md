# Phase 10 results — auxiliary species objective did not repair Cherry

One fresh seed42 fit completed, stopping under the existing CE rule at epoch28.
Original macro-F1 policy selected epoch26. No further fit is authorised.

| Validation metric | Phase7 | Phase10 |
|---|---:|---:|
| Accuracy | 98.7856% | 98.8275% |
| Macro-F1 | .975659 | .976897 |
| Class cross-entropy | .048019 | .045443 |
| Cherry recall | 5/11 | 5/11 |
| Cherry precision / F1 | 1.0 / .625 | 1.0 / .625 |
| Cherry mean group recall | 75% | 75% |
| Leaf63 | 0/6 | 0/6 |
| False healthy / 3682 diseased | 4 | 4 |
| Parameters | 1,183,239 | 1,187,094 |
| Recorded epoch minutes | 23.51 | 22.38 |

Leaves58,60,62 retain 2/2,2/2,1/1 respectively. Leaf63 remains missed; all six
correct categories are also outside the top5. Wrong labels: Tomato Target Spot4,
Apple scab1, Citrus greening1. No error moved into healthy Cherry. Cherry CE
improves from5.3632 to4.4668, without changed recall; training recall remains49/49.

Species-head accuracy is4743/4776=99.309%; on the combined healthy/diseased Cherry
subset it is52/59=88.136%. This aggregate does not identify which individual
Cherry leaves the auxiliary head recognises. No hard gating was applied.

Macro-F1 gain .001238 and accuracy gain .0419 percentage points are small,
exploratory single-run differences, not replicated improvements. Largest class
F1 regressions: Tomato mosaic1.000→.9655, Tomato spider mites.9935→.9766,
Potato early blight1.000→.9891, Blueberry healthy.9905→.9811. Full39-class changes
are in artifacts/phase10/per_class_comparison.csv; all calibration, synthetic
robustness, top-k, confusion and learning curves are in evaluation/ and report.json.
Softmax outputs are not assumed calibrated.

M4 Pro MPS forward-only timing: batch1 median1.089ms, batch64 median24.186ms
(~2646 images/s). Historical Phase7 timings .971ms/24.016ms; these are separate
measurements with normal timing variability, not controlled hardware replication.
Ten warmups,30 synchronised repeats, float32 synthetic input; excludes decoding
and transfers. Extra linear head uses3840 multiply-accumulates/image; the current
forward computes both heads. It can be discarded for class-only deployment, but
no deployment is being performed. Training duration sums completed epochs and
excludes startup/checkpoint IO; realised stopping budgets differ.

Controls: shared initial backbone/classifier hash verified exactly; adding head
preserves original CPU RNG stream. All28 observed sampling summaries match the
corresponding Phase7 epochs exactly. Same manifests and recipe. Suite84 tests
passed with2 hardware-specific skips. A capacity-only control was not run, so
supervision and added capacity cannot be separated causally. The observed result
does not support the specific species-objective hypothesis for Cherry repair.

The small auxiliary head does not overcome the sparse independent-leaf coverage.
If another architecture experiment is later approved, multiscale feature pooling
could test whether local disease texture plus global leaf shape is more useful
than final-stage global averaging alone. This remains a hypothesis, not a fix or
an automatically queued run; independent-subject evidence remains the stronger
scientific need. Repeatedly inspected11-image validation gains remain exploratory.

Both checkpoints, source snapshots, metrics and historical results are preserved.
Sealed test and quarantine untouched; no commits or pushes.
