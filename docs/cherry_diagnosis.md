# Cherry powdery mildew — focused failure diagnosis

Status: a genuine class-specific generalisation failure is confirmed. This is
not a resolved class, despite strong overall classification accuracy. The current
benchmark and difficult examples remain unchanged while training-augmentation
experiments continue.

## What the completed checkpoints demonstrate

| Fixed checkpoint | Training Cherry correct / 50 | Validation Cherry correct / 10 |
| --- | ---: | ---: |
| Baseline seed 42 | 41 | 0 |
| Baseline seed 7 | 37 | 0 |
| Baseline seed 2026 | 31 | 0 |
| V1 seed 42 | 50 | 2 |
| V1 seed 42, training-only BN refresh | 50 | 2 |
| V1 seed 7 | 50 | 0 |
| V1 seed 7, training-only BN refresh | 50 | 0 |
| V1 seed 2026 | 50 | 0 |

The V1 seed-7 Cherry training CE is approximately 0.0009, while its validation
Cherry CE is 8.5027. It predicts seven validation examples as background, two
as tomato late blight and one as citrus greening. Cherry is in the top five for
only one example. This is more than a small decision-threshold issue. The model
fits its available class examples extremely well and fails on new class leaves.
Increasing capacity is not justified by this fitting behaviour.

CPU inference independently reproduces the recorded MPS Cherry confusion for
the seven independently rechecked states. BN refresh does not rescue recall. The failure is not
explained by the backend or solely by the running-statistic estimator.
The third V1 seed (2026) subsequently completed with 0/10 as well, as recorded
by its full MPS report. The independent CPU recheck preceded that completion.

## Source, label and grouping checks

All **50 training and ten validation originals** were decoded again from the
pinned official Parquet files. Every supplied label, original RGB hash and
fresh bilinear-resized cache image agrees. The images are originally 256×256;
training and validation both use RGB 128×128, /255 and the same label order.
The class index is derived from the 39-class contract, not hard-coded.

The pinned authors' class-specific CSV contains all 1,052 Cherry images and
65 author leaf IDs. Its Git blob is reproduced exactly after reversing the
documented newline normalisation. All 1,052 joins agree with our lineage. Every
Cherry component contains exactly one author leaf ID: no accidental merging of
different author IDs was found.

Primary source: [authors' pinned Cherry leaf table](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/leaf_grouping/filtered_leafmaps/Cherry_(including_sour)___Powdery_mildew.csv).

| Current partition | Cherry images | Author/source components |
| --- | ---: | ---: |
| Training | 50 | 3 |
| Validation | 10 | 8 |
| Original sealed test | 158 | 54 |
| Quarantine | 834 | 53, all touching test components |

The test/quarantine component counts overlap; these are not 118 different
leaves. The original image-level test touches 54 of 65 class leaf groups.
Preserving it removes their other photos from modelling. Only eleven class
leaf groups remain available for training and validation together.

The three training identities are author leaves **5, 26 and 63**, with 22, 22
and six photos respectively. Our original acceptance criterion checked image
counts and missed the weak allocation of distinct training groups. Fifty photos
cannot be treated as fifty independent training leaves. This is an explicit
weakness of the selected protocol's rare-class support criterion.

## Ranked explanations

1. **Limited training-leaf diversity and its allocation — strongest evidence.**
   V1 fits all views of three leaves, then gets 0–2/10 on eight other leaf groups.
   Only 50/22,187 training records belong to this class (0.225%). The small
   number of identities is more concerning than that image count alone.
2. **Capture/appearance shift — directly observed, causal contribution not isolated.**
   The 50 training images appear to use tabletop backgrounds. Validation includes
   six outdoor/sky images and four tabletop images. Seed42 gets 0/6 outdoor and
   2/4 tabletop correct; seed7 gets neither group correct. Two author leaves have
   paired outdoor/tabletop validation views. Lighting, pose, scale and background
   vary together, so this is not proof that background alone causes failure.
3. **Rare-class optimisation and narrow learned features — plausible contributor.**
   The unweighted objective and repeated views offer limited examples of the
   disease's broader appearance. This is consistent with overfitting to available
   leaf/capture characteristics. Class/group balancing is a future controlled
   hypothesis, not an established fix; it cannot create new biological diversity.

An output-label/mapping error, a cache preprocessing discrepancy and a BN-only
explanation are not supported by the checks above.

## Controlled diagnostic copies do not supply a quick fix

Post-hoc validation diagnostics used centre-75% crops prepared from the original
256×256 sources and brightness multipliers .75/1.25. Source records were not
changed. Seed42 recall changes from 2/10 to 0/10, 3/10 and 0/10 respectively.
Seed7 remains 0/10 throughout. These tiny-sample results do not justify adopting
a new inference transform. A crop changes scale and visible content as well as
background.

The supplied segmented variant was inspected and changes foreground colours
while retaining some background. It was not used as a supposedly controlled
foreground-preserving replacement or as new training data.

Class-conditional top-label ECE is approximately .6850 for seed42 and .8168 for
seed7 on these ten validation examples. The small support limits precision;
the observed confidently wrong predictions still demonstrate why low global
ECE does not certify reliable probabilities for this disease.
With one class at F1 zero, even perfect scores for the other 38 classes would
cap macro-F1 at 38/39 = 0.97436. This class must improve for the stated macro-F1
ambition; high aggregate accuracy cannot compensate for it.

## Concrete next steps without changing the benchmark

The noise-only training experiment and a separately declared full mixed
augmentation experiment use fresh weights on the **same current split**. Their
Cherry recall will be reported explicitly. Validation remains unaugmented for
normal scoring. Augmentation adds appearance variation; three physical training
leaves remain three leaves.

A pure metadata feasibility study also identified alternative allocations:

| Exploratory allocation | Training images / groups | Validation images / groups |
| --- | ---: | ---: |
| Current A | 50 / 3 | 10 / 8 |
| Balanced D | 49 / 6 | 11 / 5 |
| Training-diversity E | 49 / 7 | 11 / 4 |

These preserve all sealed-test rows, quarantine and known-component separation.
They were constructed from group/image counts and a fixed tie-break seed,
without reading predictions. However, the idea followed the observed failure:
they are explicitly post-hoc structural alternatives, not a replacement primary
benchmark. Their validation composition changes, and current A checkpoints have
seen some proposed validation leaves. They are not training-ready manifests;
testing them would require separate acceptance, fresh weights and clear reporting.
Scores could not be presented as a fix on the unchanged original validation set.

The strongest route to reliable class coverage is more identity-documented,
diverse diseased cherry leaves, including capture conditions absent from training.
Farhan owns data coordination; Zain owns training/evaluation; Vivaan's architecture
remains fixed for the current experiments.

Proof: `artifacts/phase5/cherry_diagnosis/analysis.json`,
`backend_agreement.json`, `per_image_predictions.csv`, `validation_predictions.png`
and `structural_alternatives.json`. No labels, primary split, historical results
or test predictions were changed.
