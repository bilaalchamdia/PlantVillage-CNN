# Overfitting diagnosis and optimisation freeze

> **Independence audit update:** author metadata confirms that 6,074/8,317 historical validation images share a leaf identity with training. These scores are historical image-split results, not independent-leaf performance. See [the current handoff](INDEPENDENCE_HANDOFF.md). Full 39-class independence remains uncertified.

**The current evidence does not justify claiming that the CNN is free of
overfitting.** It fits the training partition almost perfectly. Its observed
clean validation gap is small, but repeated validation-guided decisions and
unverified independence between leaves can make that gap optimistic. Severe
corruption sensitivity is directly measured. The appropriate response is to
freeze choices and diagnose, rather than continue chasing a higher score.

## Clean train/validation evidence

These are full-partition, **eval-mode** measurements using the same selected
checkpoint and preprocessing, not training-batch accuracy while weights change.
Training has 38,811 records and validation has 8,317.

| Checkpoint | Train accuracy | Validation accuracy | Gap (percentage points) | Train CE | Validation CE |
|---|---:|---:|---:|---:|---:|
| Previous selected V1 | 97.9104% | 97.7396% | .1708 | .06949 | .07200 |
| Scheduled AdamW raw | 99.9974% | 99.7235% | .2740 | .000644 | .012220 |
| Scheduled AdamW + CMA | 99.9974% | 99.7956% | .2018 | .000564 | .012020 |
| Noise .05 + CMA | 97.7738% | 97.4029% | .3709 | .07440 | .08047 |
| Early average pool + CMA | 97.4698% | 97.2706% | .1991 | .08102 | .08571 |

The clean leader has a genuine train/validation CE gap of about .01146.
Validation CE is over 20 times near-zero training CE; the ratio alone is
misleading when its denominator is so small. Accuracy and macro-F1 gaps,
absolute loss, per-class support and independence of the observations all
matter. Near-perfect training fit is compatible with some memorisation, even
when a correlated validation partition also scores highly.

The raw scheduled run selects epoch 22 by macro-F1. Its last epoch 25 has
validation CE .01567 versus .01222 at selection, and macro-F1 .99559 versus
.99614. The final checkpoint is not substituted for the selected checkpoint.
This small late degradation is not a sustained classical pattern of training
improving while validation continuously worsens: epoch 24 improves both losses
relative to epoch 22, while epoch 25 worsens both. No additional epochs are
justified by this evidence after the declared cap.

Class gaps remain uneven. Potato healthy recall is 106/106 in training versus
22/23 in validation. Tomato late blight is 1336/1337 versus 281/286. Small
validation supports make individual errors consequential; global accuracy
cannot establish reliability for every disease.

![Measured clean gaps](../artifacts/phase4_overfitting_diagnosis/clean_generalisation_gaps.png)

## Separate the different problems

| Question | Evidence | Diagnosis boundary |
|---|---|---|
| Large classical clean-split overfitting? | Small eval-mode gap; no sustained late train-improves/validation-worsens pattern | Not demonstrated at the selected checkpoint; some overfitting/memorisation cannot be excluded |
| Unstable inference statistics/optimisation? | Earlier train-eval and validation collapse together despite lower update-mode loss; frozen-weight BN refresh changes performance substantially | Strong evidence of an inference-state contribution; not all fluctuation is proven to be BN alone |
| Brittle features under corruption? | Clean macro-F1 .9971 falls to .2926 at noise std .05; ECE becomes .4833 | Proven synthetic-corruption weakness; this is not by itself proof of training-image memorisation |
| Adaptive validation selection bias? | Architecture/policy/BN choices and checkpoint selection use the same development partition | Real risk, not numerically quantified by these curves or by a second seed |
| Independence between related leaves? | Zero exact original/cached cross-split pairs; dHash/pHash flags 58 validation IDs | Complete independence is unverified; hash exclusion does not resolve this |

For example, the unscheduled run's epoch-11→15 train-eval CE rises
.0511→.3775 while validation CE rises .0709→.4227, even as update-mode loss
falls. Comparing moving-weight, batch-statistic training metrics with
fixed-weight, running-statistic validation metrics would misdiagnose this as
ordinary overfitting. The direct frozen-weight BN experiments show that the
inference state matters. They do not prove that the model learned independent,
field-general features.

The noise-trained alternative raises noise-.05 macro-F1 to .7156, with a
small clean loss and additional false-healthy errors. This supports a
distribution-coverage explanation for part of the corruption weakness.
The result does not validate field performance or justify calling the clean
leader's softmax outputs calibrated confidence.

## Leakage, annotations and validation reuse

The original decoded-pixel grouping and the post-resize exact-input audit find
no exact train/validation identity. Perceptual screening is incomplete for
rotated, differently cropped or differently photographed related leaves.
Excluding its 58 flags barely changes the score, which is only a sensitivity
check. It is not evidence that all other records are independent.

All 17 errors of the frozen clean candidate match original Parquet labels,
original pixel digests and freshly resized cache bytes. There is no observed
cache/label-index mismatch among those errors. Atypical healthy-labelled images
merit independent review, but disagreement with the model cannot establish
wrong labels. No labels or difficult validation samples have been changed or
removed.

The first comparison includes 15 states, many sharing the same trained weights.
Repeated experiments are not 15 independent confirmations. BN estimator
selection, scheduler choice, augmentation decisions and early stopping all
consume validation information. The resulting 99.80% is a **development score**.
A repeat with another random seed assesses sensitivity to initialisation and
sample order on that same partition. It does not remove validation-selection
optimism or establish a new independent evaluation.

This distinction between fitting model parameters and overfitting a finite
model-selection criterion is discussed by
[Cawley and Talbot, JMLR 2010](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf).
It motivates the caution here; it does not provide a numerical estimate of
selection bias for this particular PlantVillage study.

## Replication outcome

The already-declared repeat is complete. Seed 42 CMA gives 99.7956%/.997134
macro-F1; seed 7 CMA gives 99.7716%/.996868. Mean accuracy is **99.7836%**,
sample SD .0170 percentage points; mean macro-F1 **.997001**, sample SD .000188.
Two seeds provide limited evidence about initialisation/sample-order variation,
not a precise uncertainty estimate or an independent validation set.

Corruption weakness persists: noise-.05 macro-F1 is .2926 and .3091 for the
two CMA states. Blur and lighting scores vary more than clean scores. Corn
Cercospora recall changes 77/77→74/77, while potato healthy changes 22/23→23/23;
similar aggregate scores do not imply identical class reliability. Both have
zero false-healthy predictions on this fixed partition. The frozen seed-42
candidate is retained. See [the seed check](phase4_seed_check.md) for every
condition and class comparisons.

## Decisions frozen after Vivaan's instruction

- No new architecture, hyperparameter or augmentation search is scheduled.
- Retain `artifacts/phase4_plateau_cma/best.pt`, the candidate chosen before
  seed-7 training. Do not switch to whichever seed later reports the largest
  validation score.
- Completed only the already-declared seed-7 replication under its unchanged
  maximum-25/loss-patience-5 profile, fixed train-only CMA and existing
  macro-F1 checkpoint policy. Both seeds, including the slightly weaker CMA
  repeat, are reported. No further training is scheduled.
- Keep the reserved 8,319-record test set untouched. The replication, common
  metrics, source reconciliation and inference timings do not evaluate it.
- Preserve every historical and current checkpoint/result. The freeze is
  recorded in `artifacts/phase4_integrity/optimisation_freeze.json`.

A defensible next generalisation assessment requires verified leaf/scene/site
groups or a genuinely independent labelled dataset, with choices frozen before
scoring. Different splits must be reported separately and would require a
controlled retraining comparison. Another random split or another seed is not
an equivalent remedy. The reserved test set remains unavailable for current
model selection under the existing instruction.

Dropout, weight decay, larger CNNs or more augmentation cannot repair a leaking
evaluation design. Their effects would require controlled experiments after
the evaluation question is settled. Any future training/evaluation changes
belong in coordination with Zain; Vivaan's architecture contract stays intact.

Exact gap tables, class gaps and the diagnosis snapshot are in
`artifacts/phase4_overfitting_diagnosis/`. Full learning curves and metrics remain
in the [first-study analysis](phase4_analysis.md) and
[measured comparison](phase4_measured.md).
