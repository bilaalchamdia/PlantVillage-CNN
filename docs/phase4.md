# Phase 4 — optimisation towards 99% (research target)

> **Independence audit update:** author metadata confirms that 6,074/8,317 historical validation images share a leaf identity with training. These scores are historical image-split results, not independent-leaf performance. See [the current handoff](INDEPENDENCE_HANDOFF.md). Full 39-class independence remains uncertified.

All historical experiments remain preserved. The same pinned official 39-class
contract and 38,811/8,317/8,319 split are retained. Test images are not evaluated
for model selection. The existing near-duplicate limitation remains, including
the visually verified same-scene cross-split example; no leaf independence claim
or peer-benchmark equivalence follows from a validation score.

## Stage A: complete error diagnosis

The selected augmented/BN-refreshed V1 makes **188/8,317 errors**. Exhaustive
records are in `artifacts/phase4_errors/errors.json` and `.csv`: true/predicted
classes, official row/source IDs, all top-five scores, true-class score, top-five
membership and an apparent high-probability flag at maximum softmax ≥0.9.
No labels or validation records were changed.

The correct class is in the top five for **183/188 errors**; eleven are wrong
above apparent probability 0.9. The largest error totals are tomato target spot
(21), Septoria (18), late blight (16), soybean healthy (14), and early blight
(13). The largest repeated pair is target spot → spider mites (18), followed by
Corn Cercospora → northern leaf blight (8) and Septoria → target spot (8).
These are counts; class-normalised recall/support remains necessary because
class frequencies differ. Reaching 99% requires at most 83 errors on this exact
validation set, i.e. at least 105 additional correct predictions.

The labelled grid shows several shared lesion/texture patterns and some
small/faint features at 128 pixels. This is qualitative, not an expert disease
annotation audit. One high-probability healthy-pepper disagreement is a candidate
for independent expert review, not permission to relabel it. No annotation
error has been proven by model disagreement.

## Ranked hypotheses and discriminating experiments

1. **BN inference-statistics mismatch (direct evidence):** previous fixed-weight
   clean-statistics refresh raised macro-F1 0.9024→0.9709. Compare unchanged
   weights before/after train-only statistics estimation, record buffers and
   separate this from probability calibration.
2. **Optimisation duration/margins (plausible):** only five epochs trained the
   old selected weights and the correct class is usually in the top five. The
   mandated AdamW-25 run tests a longer configuration; it changes optimiser,
   weight decay and maximum duration together, so it cannot isolate each cause.
3. **Noise-distribution coverage (measured gap):** previous training draws noise
   std in [0,0.03] on half the batches, but validation noise std 0.05 yields
   macro-F1 0.5168. A matched five-epoch augmentation experiment changes only
   the maximum to 0.05. Predeclared evaluation std values are 0.01/0.03/0.05/0.08.
   These are development stress conditions, not independent field tests.
4. **Insufficient spatial detail/context (qualitative):** class confusion and
   small lesions justify a later 256-pixel or residual comparison if optimisation
   fails to resolve the gap. A 256 forward on upsampled 128 data would not test
   original detail; a true 256 cache must preserve existing row IDs. Compute
   grows roughly fourfold spatially. No higher-resolution gain is assumed.
5. **Imbalance and related/background cues (unresolved):** rare classes have
   limited support, but most errors also occur in frequent tomato classes, so
   imbalance is not a complete explanation. Border masking erases leaf tissue
   too and cannot prove background shortcuts. Better grouped splitting and
   expert review are separate from architecture tuning.

## Planned and executed experiment protocol

`phase4_adamw25_run1`: V1 unchanged, 128 RGB, AdamW 0.001, weight decay 0.01,
batch 64, maximum 25 epochs, validation-loss patience 5, no augmentation or
scheduler, seed 42. The explicit profile is `configs/v1_adamw25.json`. Select
checkpoints by macro-F1, lower CE, higher accuracy, then earlier epoch. It is a
new run; no historical Adam state is converted into AdamW continuation.

`phase4_noise005`: controlled against the old five-epoch augmented V1. Same
architecture, seed, Adam 0.001, zero decay, batch 64, five epochs and all other
augmentation settings. Only maximum training-noise std changes 0.03→0.05.
The explicit profile is `configs/phase4_noise005.json`. BN-refresh comparisons
must use deterministic, non-augmented training inputs and separate checkpoints.

If optimisation plateaus, a matched scheduler experiment is more informative
than unbounded training. Changes to optimiser and decay must not be described
as a duration-only effect. Architecture/resolution candidates remain conditional
on the observed learning curves and error analysis rather than a blind search.

Recorded run reports and later comparison artifacts determine actual completion
and measured results; this protocol does not claim that a prepared experiment
has run or reached 99%. The explicit goal remains high macro-F1/class reliability
and robustness alongside the accuracy target.

## Bounded architecture ablation: V1.1 early average pooling

`configs/phase4_avgpool.json` retains the four stages, eight 3×3 convolutions,
widths 32/64/128/256, BN, ReLU, GAP, dropout .2, 39 raw logits and **1,183,239
parameters**. Only the first 2×2 stride-2 max pool becomes an average pool.
All remaining pools remain max pools. Shapes and nominal receptive fields are
unchanged: each stage emits 32×64×64, 64×32×32, 128×16×16, 256×8×8 at 128 input;
GAP emits 256 features and the head 39 logits. There are no pretrained weights.

For a 2×2 window, max pooling returns its largest activation and routes its
gradient to that selected location. Average pooling returns `sum(x_i)/4` and
routes one quarter of its incoming gradient to every location. Independent,
equal-variance noise directly at that pooling input would have variance reduced
fourfold by averaging. Learned activations are correlated and nonlinear, so
that is a mechanism hypothesis, not a guaranteed end-to-end noise result.
Early smoothing may also attenuate faint lesions or discard discriminative
peaks. This trade-off motivates testing, rather than assuming superiority.

The ablation uses the **same five-epoch Adam/augmentation/seed budget** as the
historical augmented V1, including noise std maximum .03. It is separate from
the .05 noise-policy experiment. Conv/linear MACs stay 844,637,952 per 128 image;
pool arithmetic differs, so actual latency is measured rather than inferred
from this partial operation count. `first_pool='max'` is the backward-compatible
default for historical configurations. The new option is saved in checkpoints;
strict reconstruction therefore preserves the ablated operation despite
identical parameter tensor shapes. This is a refined V1 candidate, not a new
residual architecture. No claim about residual or 256-pixel gains follows.

## BN interpretation and controlled estimators

Saved optimiser state confirms AdamW betas (.9,.999), epsilon 1e-8,
AMSGrad/maximise disabled and decay .01 applied to all parameters, including
BN affine parameters and biases (no exclusion groups). The scheduler uses
ReduceLROnPlateau mode=min, factor .5, patience 2, relative threshold 1e-4,
cooldown 0, minimum LR 0 and epsilon 1e-8. Early stopping separately uses
strictly lower validation CE with patience 5; the completed scheduled seed-42
run reached its full 25-epoch cap. Its LR drops first took effect in epochs
11 (.0005), 15 (.00025) and 22 (.000125). Per-epoch LR is saved with the
metrics. These settings were inspected from the actual saved state.

PyTorch's running-statistic update here is `s_new=(1-m)*s_old+m*s_batch`,
with training momentum `m=.1`. The contribution of an old observation halves
after about 6.58 batches. This short memory can respond to recent augmentation
and rapidly changing weights. Training accuracy measured during updates uses
batch statistics and changing weights; end-of-epoch training accuracy uses
fixed weights and running statistics. They are different quantities. The
unscheduled AdamW run's epoch-15 update loss near .035 accompanied roughly
88% end-of-epoch training/validation accuracy. A large generalisation gap alone
does not explain that joint deterioration.

Fixed-weight, clean **training-only** passes isolate the buffers. Two estimators
use the same shuffle seed 31415, 38,811 training rows, batch 64 (607 batches):
reset/cumulative batch averaging (`momentum=None`) and reset/EMA (`momentum=.1`).
Dropout stays disabled, only BN layers enter train mode, no gradients/optimiser
updates occur, and learned parameters are checked bit-identical. Reports record
per-layer buffer RMS changes and batch counters; all raw states remain saved.
Neither procedure is temperature scaling or proof of calibrated probabilities.

Cumulative averaging is an average of **batch** estimates, including the final
27-image batch, rather than an exact sample-weighted global variance. Downstream
BN inputs also depend on upstream train-mode normalisation. EMA additionally
depends on batch order. Therefore neither estimate is assumed intrinsically
correct or universally better; their held-out clean and perturbation scores
are reported separately. A scheduler may improve both the learned parameters
and statistic tracking. This study does not isolate those mediation pathways
from one scheduler comparison alone.

## Coordination

Additional integrity check: `artifacts/phase4_input_hash_audit.json` hashes the
actual cached 128×128 RGB/CHW uint8 bytes for all 38,811 training and 8,317
validation records, without reading test pixel rows. It found **zero exact
cross-split input pairs**. Original grouping uses decoded original RGB hashes;
this additional check rules out collisions caused solely by resizing on the
examined train/validation inputs. Neither exact check establishes independence
between related leaves. The pHash audit found 20 pairs/18 validation IDs with
zero truncated queries; the dHash/pHash union flags 58 validation IDs.

Final evaluation also records auxiliary precision/recall/F1/support for healthy,
diseased and background statuses. Background remains explicit: background
predictions on leaves count as errors, and background predicted diseased or
healthy lowers the respective precision. These auxiliary scores do not replace
the 39-class metrics. Historical report files retain their original schema;
the new common evaluation recomputes all candidates with the expanded schema.

Vivaan's architecture work: the explicit `first_pool` option and its controlled
V1.1 ablation, forward shapes/parameter cost, and checkpoint reconstruction.
Changes for coordination with **Zain (training/evaluation owner)**: AdamW budget,
plateau scheduler and early-stopping interaction, targeted noise augmentation,
BN refresh variants, extended validation noise levels, and experiment reporting.
These changes are local authorised experiments, with complete configurations;
no teammate messages or shared deployment changes have been made.

## Predeclared second-seed check

After the bounded controls, repeat the scheduler configuration with seed 7 and
the same maximum-25/loss-patience-5 budget, then apply the cumulative train-only
BN procedure. This estimator is fixed **before** observing seed-7 results:
seed-42 raw macro-F1 .996144, cumulative .997134, EMA .996734. Do not choose a
different estimator for seed 7 based on its validation outcome. Profiles and
the declaration are `configs/phase4_plateau_seed7.json` and
`configs/phase4_repeat_protocol.json`. This is a repeat, not an independent
dataset evaluation. Two seeds provide a small variability check, not a precise
estimate of population performance or complete reproducibility across hardware.

## Method references

BN running-statistic momentum, cumulative averaging and inference semantics
follow the [PyTorch 2.11 BatchNorm2d API](https://docs.pytorch.org/docs/2.11/generated/torch.nn.BatchNorm2d.html).
The monitored plateau policy follows
[PyTorch 2.11 ReduceLROnPlateau](https://docs.pytorch.org/docs/2.11/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html);
the saved optimiser/scheduler states determine this project's actual settings.

AdamW separates weight decay from adaptive gradient updates, as described by
[Loshchilov and Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
That mechanism does not by itself demonstrate AdamW superiority in our experiment.
The probability-reliability analysis uses ECE/reliability diagrams in the sense
of [Guo et al., On Calibration of Modern Neural Networks (ICML 2017)](https://proceedings.mlr.press/v70/guo17a.html).
BN-statistics refresh is distinct from the probability calibration studied in
that paper; this project has not fitted temperature scaling. These references
support method definitions, not the locally measured accuracy claims.
