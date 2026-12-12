# Phase 6 decision: Cherry generalisation remains unresolved

The predeclared queue is complete. **Keep investigating V1; do not approve it
for deployment.** No further training has started. All scores below come from
the real pinned 39-class coursework dataset. The architecture remains unchanged.

## Current model and controlled E results

The declared recipe-selection rule retains V1 with the square-root class-aware
sampler, without augmentation. Its primary seed 42 checkpoint is
[E_sqrt_class42/best.pt](../artifacts/phase6/E_sqrt_class42/best.pt).
This is an experimental selection, not a V1 release freeze.

| E seed 42 arm | Accuracy | Macro-F1 | Cherry recall | Equal-group recall | False-healthy errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Image sampler | 98.639% | .97196 | 5/11 | 75% | 2 |
| Class-aware sampler | 98.618% | .97264 | 5/11 | 75% | 3 |
| Same sampler + geometry/colour | 98.241% | .96823 | 5/11 | 75% | 14 |

The sampler's macro-F1 gain is only .00068 in the matched seed 42 comparison;
it does not improve Cherry. There are no three-seed raw E controls, so the
repeats cannot establish an average sampler benefit over image sampling.

For the chosen recipe, seeds 42/7/2026 reach macro-F1 .97264/.97772/.97437:
mean **.97491**, sample SD **.00258**. Accuracy averages **98.786%**, SD
**.145 percentage points**. Seed 7 has the highest observed macro-F1; it does
not replace the predefined primary seed 42. All three fit 49/49 training Cherry
photos and make exactly the same Cherry validation errors: all five photos of
three leaves correct, all six photos of leaf 63 wrong. Cherry precision is 1.0,
F1 .625, and primary Cherry CE 5.116. This failure is reproducible across seeds.

Augmentation does not repair Cherry under the fixed maximum budget. Against
its sampler control it reduces recall for Pepper bacterial spot by 3.33 pp,
healthy Strawberry and Tomato leaf mold by 2.38 pp, and Tomato late blight by 2.21 pp.
Blur macro-F1 improves .5792→.8096, but noise σ=.05 macro-F1 worsens .2931→.1931.
The sampler itself lowers healthy Pepper recall 90%→80% on 60 images compared
with the raw E baseline. Meeting a broad admissibility bound is not proof of
uniform improvement across diseases.

## What the fresh grouped CV shows

These are three **raw-recipe, fixed 15-epoch, final-weight** fits. They differ
from the longer selected E sampler recipe. Fold labels never choose schedule,
stopping or checkpoint. Other classes reuse their fixed validation partition;
this is supplementary Cherry-only CV, not full multiclass OOF evaluation.

| Fold | Held photos / author groups | Cherry training recall | Held image recall | Equal-group recall |
| --- | ---: | ---: | ---: | ---: |
| 0 | 24 / 3 | 35/36 | 20/24 =83.3% | 93.9% |
| 1 | 25 / 4 | 35/35 | 6/25 =24.0% | 78.4% |
| 2 | 11 / 4 | 49/49 | 5/11 =45.5% | 75.0% |

Pooled Cherry OOF recall is **31/60 photos (51.7%)**, while the equally weighted
mean across **11 author/source groups is 81.4%**. The difficult leaves are:

| Author leaf | Held-out correct / photos | Recall |
| --- | ---: | ---: |
| 26 | 18/22 | 81.8% |
| 5 | 3/22 | 13.6% |
| 63 | 0/6 | 0% |

The other eight groups are correct on their ten photos. They have only one or
two photos each; these observations do not prove perfect population recall.
Leaf 63 fails in its one held-out CV fit as well as all E fits. It is 6/6 correct
when included in CV0/1 training; those are in-sample fitting checks, not extra
independent validation results. The problem therefore extends beyond six
particular images and is strongly dependent on the leaf being held out.

The group-bootstrap interval for mean group recall is approximately 57–100%,
conditional on these eleven source groups and fitted models. Its width,
overlapping training folds, incomplete physical identity evidence and short
CV budget limit inference. Positive-only pooled Cherry precision/F1 are not
estimated; the report retains valid full-validation per-fold precision/F1.

## Diagnosis and unresolved limits

**Limited source coverage and unequal exposure are the strongest documented
problems.** E has seven Cherry training groups, but two provide 44/49 photos.
They receive 90.3% of observed Cherry draws in the chosen seed 42 fit. More class
exposure repeats those leaves rather than balancing the available identities.
Excellent training fit combined with failures on held-out leaves supports
class-specific overfitting; it does not establish the exact visual mechanism.

Acquisition/appearance differences remain plausible. The original A diagnosis
observed different capture settings, but leaf 63 itself was a tabletop A training
leaf. Outdoor background alone cannot explain E's failure. Lighting, pose,
disease appearance and background have not been causally separated. No mapping,
preprocessing, backend-only or BN-only explanation is supported by the checks.
There is no evidence that adding depth/width is the appropriate first response.

Probability reliability and robustness also remain weak: primary global ECE is
.00341, but conditional Cherry ECE is .2983 on 11 photos. There are 16 errors with
maximum softmax probability ≥ .9 among 66 total primary E errors. Noiseσ=.05 and
blur σ=1 reduce global macro-F1 to .2931/.5792. Softmax outputs are not certified
calibrated confidence, and synthetic perturbations do not prove field behaviour.

## Smallest next experiment proposed for review — not started

**One fresh seed 42 E fit with class-aware sampling and capped within-Cherry
leaf-group redistribution** is a justified, narrow mechanism test. Keep all 39
expected class masses, epoch draw count, architecture, loss, optimiser,
augmentation-off policy, maximum 30 epochs, stopping and checkpoint rules fixed.
Use the saved sampler 42 result as its matched control. Change only conditional
exposure among the seven verified training Cherry groups. This is Zain's
training-side component; Vivaan's architecture remains unchanged.

I recommend a **3× expected per-photo cap relative to the current class
sampler**, rather than uncapped uniform leaves. The training-only calculation
preceded the CV results and uses no validation predictions:

| Within-Cherry policy | Expected draws per singleton | Per 22-photo leaf | Dominant two-leaf share | Expected distinct photos/epoch |
| --- | ---: | ---: | ---: | ---: |
| Current | 3.71 | 81.72 | 89.8% | 47.81 |
| Capped 2× | 7.43 | 72.44 | 79.6% | 47.36 |
| **Proposed capped 3×** | **11.14** | **63.15** | **69.4%** | **46.51** |
| Uncapped uniform leaves | 26.00 | 26.00 | 28.6% | 35.51 |

All preserve approximately 182.02 Cherry draws per 22,186-draw epoch and identical
expected exposure for every other class. The 3× option creates a clearer group
redistribution contrast than 2× while retaining most distinct views and avoiding
the 26 expected repetitions per singleton of full uniform sampling. This cap
bounds an expectation, not a hard realised maximum: a specified singleton has
about 6.13% probability of more than 16 draws in one epoch. Hard quotas would need
separate specification and must not be silently added.

Declare the single policy before fitting; evaluate all 39 classes, all four E
groups, false-healthy errors and the existing harm criteria. Do not adjust caps,
transforms or checkpoints to rescue the six photos. One positive E result would
remain exploratory, not proof of broad leaf or field generalisation. Additional
identity-documented diverse leaves address missing coverage more directly than
resampling. No sampler can manufacture new biological information. No additional
CV grid, resolution change or capacity search is proposed for automatic execution.

## Preservation and complete records

All 74 final tests pass. The 950 protected Phase 5 files and earlier 68/21-file
snapshots are unchanged. All four frozen E/CV protocols, test row IDs/order and
quarantine pass verification; 84 saved prediction files contain their declared
validation rows. The sealed test remains unscored. There are 12,932 unresolved
identities elsewhere; complete physical independence remains uncertified.

Protocol A augmentation is preserved separately: mixed/noise policies improve
some corruptions but recall only 1/10 and 0/10 Cherry photos versus raw 2/10.
Common-unseen A/E Cherry cases improve 1/5→5/5, but this post-hoc three-group
sensitivity cannot establish a causal diversity effect. D remains an untrained
structural reference. Historical image-level scores are not independent-leaf
benchmarks and are not ranked against A, E or CV.

The unchanged model has 1,183,239 trainable parameters. Its lean weight file is
4.540 MiB; primary measured batch-1 latency is 1.009 ms and batch-64 throughput
2,602.6 images/s on Apple M4 Pro MPS float32. Forward-only timing uses 10 warmups
and 30 synchronised repeats, excluding decoding/transfers. Primary recorded epoch
time totals 18.99 minutes, excluding startup/checkpoint IO/restoration scoring.
This weight-file size measurement is not a deployment step.

[Full measured report, curves and per-class tradeoffs](../artifacts/phase6/final_report/report.md),
[training-only exposure analysis](../artifacts/phase6/sampler_feasibility/report.md),
[integrity verification](../artifacts/phase6/verification.json),
[selected validation error review](../artifacts/phase6/selected_errors/errors.json).
