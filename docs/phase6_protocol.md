# Phase 6: Cherry generalisation, exploratory protocol E

The bounded queue is running. V1 is not approved for deployment or declared
finished. Vivaan owns architecture, Zain training/evaluation, Farhan data
coordination. No teammate messages, commits, pushes or merges are authorised.

## Preserved evidence and allocation

Protocol A augmentation is complete. Its 950 existing artifact files are
protected by `artifacts/phase6/preserved_phase5_artifact_hashes.json`. Earlier
68-file and 21-file snapshots are also checked at finalisation. Historical
image-level 99.8% is not independent-leaf accuracy: known author leaves cross
that historical split.

New runs use the real pinned official 39-class data with unchanged pixels and
labels. All 8,319 sealed-test row IDs/order and 20,166 quarantined relatives
remain fixed and excluded from modelling. Test images are not used for failure
diagnosis. The 12,932 unresolved physical identities remain a limitation;
qualified research acceptance does not certify full physical independence.

| Protocol | Cherry training photos / author groups | Cherry validation photos / author groups |
| --- | ---: | ---: |
| Preserved A | 50 / 3 | 10 / 8 |
| Exploratory E | 49 / 7 | 11 / 4 |

E is the user's metadata-derived choice after observing A's failure, so it is
post-hoc exploratory. Only available Cherry groups move; all non-Cherry rows
remain fixed. E has 22,186 training and 4,776 validation images. Its manifest
SHA-256 is `b862a2c623ed5965b4ab23bfa160d438471d90953deb882be510ad37bfa04fde`.
`protocol_freezes.json` records E and all three CV manifest hashes;
`preregistration.json` fixes decisions before the first E training outcome.
Hashed acceptance validates known-group disjointness, provenance, complete row
accounting and preserved test/quarantine. Input equality audits read no test
pixels.

A and E scores are not paired: validation membership changes. A trained on
author leaf63, which E holds out. The common-unseen sensitivity analysis uses
only shared validation rows whose known groups are unseen in both models.
Its five Cherry photos represent only three groups. It is a post-hoc diagnostic,
not a replacement benchmark or causal estimate.

## Bounded training matrix

All E arms start fresh, with matched seed42 initial states. V1 remains four
two-convolution stages32/64/128/256, BN/ReLU/pooling, GAP, dropout0.2 and39 raw
logits:1,183,239 parameters. AdamW .001, weight decay .01, batch64, loss-based
Plateau patience2/factor.5 and loss-based early stopping6 remain fixed.
Within-run checkpoint policy is validation macro-F1, lowerCE, higheraccuracy,
then earlier exact tie.

1. Fresh E baseline: image sampler, no augmentation, initially15epochs.
   A new validation CE minimum in the final five without early stopping permits
   extension to a common maximum30. That predeclared rule triggered.
2. If Cherry F1 or mean group recall is below .8, test replacement sampling
   with weight `1/sqrt(training class count)` and unchanged epoch draw count.
   Loss, optimiser, augmentation and architecture remain fixed.
3. If the admissible candidate still fails that criterion, hold its sampler
   fixed and add mild flips, rotation, lighting and colour changes. No blur/noise
   is added, to preserve powdery texture. This is one bundled augmentation
   factor, not an isolation of each transform.
4. Repeat the chosen recipe from fresh seeds7 and2026. Seed42 remains primary;
   best-seed switching is prohibited. Seeds share four validation groups and
   describe optimisation variation, not new biological subjects.

Recipe admissibility requires macro-F1 at least baseline minus .01,
false-healthy rate at most baseline plus .005, and no non-Cherry recall drop
over .20 for support at least20. Among admissible recipes, rank Cherry mean
group recall, macro-F1, lowerCE, accuracy, fixed order. This declared class-repair
tradeoff is separate from within-run checkpoint choice and deployment approval.

Every epoch records class draw counts, unique images/components and Cherry
component draws. A training-only feasibility calculation rejected naive global
component-uniform sampling because it lowers Cherry exposure. Class-stratified
group sampling and weighted loss have not been tested. No further grid is queued.

## Supplementary Cherry-only group CV

Three deterministic folds cover each of the11available Cherry author/source
groups once. Held-out photo/group counts are24/3,25/4,11/4. Each fold trains a
fresh full39-class model; non-Cherry train/validation stays fixed. This is not
full multiclass CV.

The fixed raw CV recipe uses image sampling, no augmentation,15epochs,
StepLR10 by .5, and no early stopping. Score final `last.pt` at epoch15.
Held-out labels do not choose LR, stopping or checkpoint. `best.pt` is retained
but not used for OOF. This shorter recipe differs from extended E and does not
establish convergence.

Report full39 metrics per fold, pooling only60Cherry OOF photos/11groups.
Positive-only pooled predictions cannot estimate full-class precision/F1;
use each fold's full validation precision/F1. Report image recall, equal-group
mean recall, individual group outcomes and conditional group-bootstrap
variability. Photos of one leaf are not independent uncertainty units, and
author IDs are source evidence rather than physical-independence certification.
The hard E leaf is assessed only in its one held-out CV fold, never folds
that trained on it.

## Execution and report

`scripts.phase6_execute` runs one GPU task at a time. Status/logs are under
`artifacts/phase6`; existing results are never overwritten or restarted.
`scripts.phase6_finalize` waits without GPU work, then consumes saved validation
predictions for the decision report, error review, regression checks and
preservation verification. Visual/scientific review remains explicit.

Evaluation includes full classification and Cherry image/group metrics,
false-healthy errors, curves, probability reliability, synthetic robustness
and measured compute. Softmax probabilities are not claimed calibrated;
synthetic robustness does not prove field generalisation. Phase5 reserved
noise .065 results are preserved and not reused for E tuning. No further
expensive intervention begins until Vivaan reviews the completed evidence.

## Training-only sampler feasibility, added at user steering

`scripts.phase6_sampler_feasibility` calculates expected exposure without
training or reading predictions/CV results. Its measured-count analysis is in
`artifacts/phase6/sampler_feasibility/report.md`. All 39 expected class masses
remain those of the current square-root class sampler; only within-Cherry
group allocation changes. This differs from the rejected global uniform-group
sampler, which would reduce Cherry's class mass.

Current class-aware sampling expects 182.02 Cherry draws/epoch:81.72 per 22-photo
leaf and 3.71 per singleton. Fully uniform within-Cherry leaves would give 26.00
draws/leaf and heavily repeat five singleton images. Caps at 2×/3× the current
expected per-photo exposure give 7.43/11.14 draws per singleton, preserving all
class probabilities. They constrain expectations rather than strict realised
counts; per-photo binomial tails are recorded explicitly. Inverse frequency
concentration is not an independent biological sample-size estimate. These
policies are not wired into training, and no new fit has run. Review the frozen
CV evidence before deciding whether to prioritise one controlled sampler arm;
cap choices must be justified from training exposure, not tuned on the six
hard validation photos or CV outcomes.
