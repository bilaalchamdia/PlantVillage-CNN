# AI assistance record

## Resume/correctness hardening — 1 November 2026

Codex verified that the baseline and both V1 training runs had already completed,
strictly restored seven existing checkpoints, and preserved their artifact hashes.
No expensive training was repeated or historical experiment renamed.

AI-authored changes (approximately 100% of new code/prose): V1 topology guard and
explicit custom-topology marker; checkpoint-driven architecture restoration;
complete near-duplicate-ID producer/consumer interface and legacy migration;
cache transform/label contract checks; explicit AdamW-25 JSON profile and CLI
dry-run/override handling; regression tests for these cases and BN/optimiser/
scheduler/RNG resume; recovery report, gradient/optimiser mathematics and usage
updates. These touched `v1.py`, research data/training, train/evaluate/predict/
calibrate scripts, `test_v1.py`, the new config, README and documentation.

The 43 original flagged IDs were recovered without changing the split; the new
interface supports counts larger than its example cap. The longer AdamW profile
is prepared and dry-run tested, not executed. Existing comprehensive validation
results are reused because the numerical forward/metric formulas and saved
weights were not changed. GPU continuation is not asserted bitwise deterministic;
CPU continuation tests exercise BN buffers, dropout, optimiser/scheduler and RNG.
Final executed regression suite: **25 tests passed**; real cache/split checks,
all seven existing checkpoint restorations and original artifact hashes passed.
No commits, pushes, merges or test-set evaluation occurred.

## Complete CNN System V1 and comprehensive evaluation — 1 November 2026

Vivaan explicitly expanded this phase to cover the full experimental pipeline.
Codex reused the verified CNN builder and existing official cache/split, added
`PlantDiseaseCNNV1`, and executed two five-epoch GPU experiments (unaugmented
and augmented) plus a separately saved training-only BN-buffer refresh. The
historical baseline was preserved and its checkpoint SHA-256 checked.

Approximately 100% of new code/prose in the following files was AI-authored:

- `plant_disease_cnn/v1.py`: V1 defaults, subclass and explicit initialisation.
- `plant_disease_cnn/research/data.py`: manifest validation, lazy memory-mapped
  Dataset and train-only augmentation (flips, rotation, colour, blur, noise).
- `research/training.py`: configuration, model/device factories, atomic save,
  worker seeds, train/eval epoch function, resume and full experiment runner.
- `research/metrics.py`: classification, per-class, top-k, ECE/reliability,
  probability histograms and healthy/diseased/background metrics.
- `scripts/train_v1.py`, `evaluate_v1.py`, `analyse_v1.py`, `plot_v1.py`,
  `audit_near_duplicates.py`, `calibrate_v1.py`; V1 support in `predict.py`.
- `tests/test_v1.py`, package exports, optional research dependencies and
  `v1_system.md`, `v1_architecture.md`, `v1_results.md`, README and this record.

Executed: 20 tests passed, including known-answer metric tests, source-preserving
perturbations, exact CPU resume with/without augmentation, AdamW/scheduler state,
early stopping, shapes and gradients. MPS forwards/backwards and augmentation
were exercised, and both GPU runs restored their selected checkpoints. Figures
were rendered with Matplotlib and visually inspected. No CUDA execution or
cross-device bitwise reproducibility is claimed.

The selected augmented/BN-refreshed checkpoint measured validation macro-F1
0.9709 and accuracy 97.74%, but noise robustness remains below the baseline.
Perceptual screening flagged 60 cross-split pairs; one same-scene scooter pair
was visually confirmed. Original split membership was preserved; post-hoc
exclusion is only a sensitivity diagnostic. No leaf-independent or field
generalisation claim, calibrated-probability guarantee, test accuracy or grade
guarantee is made. All measured tables/arrays remain in the new artifacts and
`v1_results.md`. The test partition was not scored. No commits or pushes occurred.

## Official default and full-data training — 1 November 2026

Vivaan explicitly requested training and fixing the default class count.
Codex changed `CNNConfig.num_classes` to 39, updated tests and made historical
diagnostic constructors request 38 explicitly. Saved prototype weights and logs
were preserved; no checkpoint head was padded or relabelled. All 16 smoke tests
passed after this change.

AI-authored additions (approximately 100%): `scripts/train_official.py`
(`pixel_digest`, `prepare`, `evaluate`, `main`) and `scripts/predict.py`
(`predict`, `main`), plus updated README and training/default documentation.
The standalone runner prepares exact-duplicate groups, forces exact prior-use
matches into training, and trains the official baseline on the full training
partition with complete checkpoints and epoch metrics. Near-duplicate and leaf
grouping remains unverified. It is intended for handoff to Zain/Farhan rather
than replacing their eventual pipeline. Actual run results are recorded in
`artifacts/official_baseline_run1/`; no result is inferred before execution.

Historical statements below retaining a 38-class default are superseded.

## Directive 02 recovery and correctness audit — 1 November 2026

Vivaan requested a repository recovery, official dataset verification, independent
BN reproduction and completion of missing epoch metrics before further architecture
changes. Codex inspected actual code/artifacts and completed both unchanged replay
runs. All 30 epochs matched original loss/validation records; original artifact
hashes were preserved. Recovered train metrics were measured by replay, not inferred.

AI-authored additions/updates (approximately 100% of this session's new code and
prose):

- `scripts/diagnose_training.py`: `metrics`, `train_epoch`, `recalibrate_bn`,
  `create_split`, `main`; bounded prototype comparisons and provenance reporting.
- `scripts/audit_training.py`: `digest`, `main`; unchanged replay, data audit,
  independent full-validation aggregation and preservation checks.
- `scripts/verify_batchnorm.py`: `main`; independently reproduced training-only
  BN recalibration, parameter/buffer checks and separately saved checkpoint.
- `scripts/audit_official_dataset.py`: `main`; full Parquet schema, label, decode
  and exact-duplicate checks; actual per-class sample collection.
- `scripts/check_coursework_model.py`: `main`; actual official-class forwards,
  backwards and untrained checkpoint checks.
- `plant_disease_cnn/coursework.py`: verified metadata constants and explicit
  official baseline configuration; `__init__.py` exports and `model.py` docstring.
- `tests/test_coursework.py`: `CourseworkContractTests` and its two tests.
- Optional dependency metadata and README, recovery, dataset-contract, epoch-audit,
  performance and AI-use documentation; `dataset_label_comparison.json`.

Official label facts came from fetched metadata and pinned Parquet schemas, not
AI invention. The downloaded images are third-party dataset content, not AI-generated.
The official dataset revision is recorded in the code and reports. All 55,447
records decoded with valid label indices, but semantic annotation correctness is
not claimed. The fresh 39-class baseline is not trained; all historical accuracy
claims refer to 38-class prototypes. All 16 smoke tests and the real-class checks
passed. BN 64.21%→74.21% reproduced independently with no weight updates.

Historical sections below describe earlier stages and should be read with these
corrections. No commits or pushes occurred; no teammate was messaged or their
implementation replaced. Proposed data/training changes require coordination
with Farhan/Zain, while Vivaan retains architecture ownership.

## First real-data execution — 1 November 2026

Vivaan clarified that the other team pipelines do not exist yet and explicitly
requested actual-data use. Codex generated `scripts/real_data_sanity.py`
(`decode_image`, `load_sample`, `evaluate_sample`, and `main`) and updated
`pyproject.toml`, `.gitignore`, the README and documentation. These additions
are approximately 100% AI-authored. Pillow was installed into a local `.venv`
to decode the supplied images.

The script actually decoded 76 colour images from the supplied ZIP, trained for
three epochs/30 Adam updates, checked finite gradients, restored a saved
checkpoint and ran real images at both 128 and 256. Full recorded metrics and
limitations are in `docs/real_data_validation.md`. This supersedes the earlier
session's statements below that no real-data training had yet occurred. It does
not establish held-out accuracy or a production-ready model. The class mapping
is derived from actual folder names, not invented; production conventions still
need team agreement. No commits or pushes were made.

## Configurable feature-extraction depth — 1 November 2026

At Vivaan's request to implement the proposed improvements, Codex added
`CNNConfig.convs_per_block`, its validation, and a nested construction loop in
`PlantDiseaseCNN.__init__`. The default remains one convolution per block;
two convolutions can be compared independently of existing BN/dropout options.
Codex extended `ModelSmokeTests` for both resolutions, parameter budgets,
gradients, new-setting serialization, checkpoint restoration and legacy config
defaults. All 14 tests passed on CPU with the documented unittest command.
No real-data training or accuracy evaluation was performed.

The model, tests, README, architecture and experiment notes, and this record
received AI-authored updates (approximately 100% of this session's additions).
The new documentation includes layer shapes, parameter derivations and VS Code
instructions. No human review or comprehension is implied by these additions.

## Dataset correction

On 1 November 2026 Vivaan selected the Kaggle dataset
`abdallahalidev/plantvillage-dataset` and provided a `kagglehub` download
snippet, replacing the earlier Hugging Face dataset reference. Codex updated
the README, architecture notes, experiment notes and this record to document
the selection and the unresolved class-count discrepancy. A published study
describes the Kaggle dataset as 38 categories. After Vivaan supplied the ZIP,
Codex inspected its directory, confirmed 38 class folders per image variant,
and updated the default model and smoke tests to 38 outputs. Farhan still owns
the class-to-index mapping. Archive contents were not extracted or used to train.
The updated 38-output model passed all 13 smoke tests on CPU using
`OMP_NUM_THREADS=2 python3 -m unittest discover -s tests -v`.

Date: **1 November 2026**. Human component owner: **Vivaan, Project Lead and CNN
Architect**. Assistant: OpenAI Codex. This is a contribution record to support
the team's KCL disclosure; it does not assert that any specific assessment
policy or submission format has been independently verified.

## Scope of this session

The repository initially contained only `.git`, with no commits. The assistant
inspected the workspace and ancestor instructions, proposed a minimal custom
CNN, then generated the files below from Vivaan's supplied brief. Vivaan
identified himself by name during the session. No pre-existing work was edited.
There was no delegation, real-data training, dataset download, commit or push.

| File | AI-assisted content | Approximate AI-generated proportion at creation |
| --- | --- | ---: |
| `plant_disease_cnn/model.py` | `CNNConfig`, `__post_init__`, `to_dict`, `from_dict`, `_activation`, `PlantDiseaseCNN`, constructor and `forward`; docstrings | 100% |
| `plant_disease_cnn/__init__.py` | Public exports and module docstring | 100% |
| `tests/test_model.py` | `ModelSmokeTests`, seed setup, all 13 test methods and dropout capture hook | 100% |
| `pyproject.toml` | Package and dependency configuration | 100% |
| `.gitignore` | Python/build/local environment ignore rules | 100% |
| `README.md` | Usage, teammate contracts, checkpoint examples and validation summary | 100% |
| `docs/architecture.md` | Mathematical explanations, derived counts/shapes and defence questions | 100% |
| `docs/experiments.md` | Candidate definitions and proposed ablation protocol | 100% |
| `docs/ai_assistance.md` | This record | 100% |

These estimates describe assistant-authored initial content, not ownership of
the ideas or proof of student understanding. The project requirements, team
roles, dataset description and suggested channel widths came from Vivaan's
brief. Update this record after human revisions; do not retrospectively present
generated work as unaided implementation.

## Architectural suggestions made by AI

- Use the brief's 32/64/128-channel option with one convolution per block as B0;
  defer the 256-channel fourth block to a later comparison.
- Use 3×3 convolutions with stride 1/padding 1, ReLU, max pooling and GAP with
  a single linear classifier. Preserve logits for cross-entropy.
- Disable BN and active dropout in B0 so later comparisons can isolate effects.
- Expose depth/width through a channel tuple, one shared odd kernel size,
  ReLU/GELU, optional BN, head dropout, optional hidden width and class count.
- Remove convolution bias when using BN; save a plain configuration dictionary
  with the state dictionary to reconstruct architecture reliably.
- Compare BN and head dropout independently before combining features; use
  learning curves to justify more capacity or regularisation.

## Evidence and limitations

Executed successfully on CPU with Python 3.12.3 and PyTorch 2.11.0:

```bash
OMP_NUM_THREADS=2 python3 -m unittest discover -s tests -v
```

Result at the initial 39-class baseline: **13 tests passed**. They exercised synthetic tensors at 128/256,
multiple batch sizes, raw/finite logits, intermediate shapes, trainable
gradients, optional settings, invalid inputs, train/eval semantics and actual
temporary-file checkpoint round trips (including BN buffers). A separate model
construction/count command verified all parameter totals in the experiment
table. These checks do not establish classification accuracy, convergence,
GPU behaviour, deployment correctness or an expected project grade.

PyTorch 2.11 API documentation was consulted for Conv2d, AdaptiveAvgPool2d,
CrossEntropyLoss, BatchNorm2d and Dropout; links appear beside the explanations
in `architecture.md`. Tensor dimensions, parameter totals, MAC estimates and
receptive field values were derived for this proposed architecture. Performance
claims and experimental results have not been fabricated. Vivaan's review,
explanation and modifications are still needed before academic submission.

### Measured completion of the official run

The first full training-partition run completed five epochs on 38,811 images with 8,317 validation images. Best epoch 5 achieved 78.7664% validation accuracy, loss 0.7064. All reported epoch metrics are in `artifacts/official_baseline_run1/report.json` and `epochs.csv`. Restored-checkpoint predictions matched the validation confusion matrix. No final test evaluation was run. This supersedes earlier historical statements that official training had not occurred.

## Phase 4 research assistance (1 November 2026)

AI assistance implemented exhaustive error records/top-five probabilities and
labelled grids for the prior selected model's 188 errors; a separate DCT pHash
screen and complete union flags; configurable, backward-compatible training
noise strength; cumulative/EMA training-only BN diagnostic estimators; serial
experiment execution; extended deterministic noise evaluation; and consolidated
report/plot generation. A SHA-256 snapshot protects 21 historical result files.
Source/configuration reconstruction snapshots and exact checkpoint hashes are
recorded; the two initial AdamW runs did not have pre-launch source snapshots.
Later gradient runs capture their source and environment automatically.

The architecture contribution is one explicit `CNNConfig.first_pool` option,
default max for historical compatibility, allowing an early average-pool
ablation without changing learned parameter count. A new test verifies saved
configuration reconstruction and unchanged parameter tensors/remaining pools.
All 26 tests pass after the implementation, including the original 25 and
exact CPU resume checks. Original tests use synthetic tensors; real scores
come from the pinned official cached images, not synthetic training data.

Vivaan authorised new local experiments in the Phase 4 directive. The prepared
AdamW-25 profile was executed in a protected directory; a matched plateau
scheduler experiment and separate augmentation/architecture ablations have
explicit configurations. Run `report.json` files are authoritative about
completion and the macro-F1-selected epoch. The consolidated measured report
is generated only after final evaluation finishes; preparation is not evidence
of a completed run. No pretrained classifier, relabelling, split change,
test-set selection, commits, pushes or teammate messages are involved.

Training/evaluation changes (optimiser, duration, scheduler, augmentation,
BN statistics and metrics) are explicitly marked for coordination with Zain.
Vivaan must review the architectural reasoning, verify the experiment record,
and follow the university's AI-disclosure requirements before submission.

### Overfitting diagnosis and prospective freeze

Vivaan subsequently instructed “don't overfit - diagnose”. AI assistance
computed full eval-mode train/validation and class recall gaps, separated
inference-statistics instability from classical train/validation divergence,
and documented adaptive-validation and grouping risks. The selected seed-42
CMA state's accuracy gap is .2018 percentage points, but this does not rule
out memorisation or dependence between leaves. All 17 selected failures were
matched to original Parquet labels/pixel digests/cache bytes; labels remain
unchanged. Probability reliability under corruption is explicitly reported.

New optimisation decisions are frozen. The already-running seed-7 repeat
keeps its predeclared profile and CMA estimator. Its results will be reported
without best-seed switching: retain the candidate selected before seed-7
training. The freeze record preserves the candidate SHA and running
configuration SHA. Reserved test records are not evaluated. The diagnosis is
`docs/phase4_overfitting_diagnosis.md`; results and timing completion remain
subject to the actual saved reports.


## Author-leaf independence audit and overnight handoff

The next user instruction authorised independence repair. AI assistance recovered the authors' pinned leaf map and original filenames by exact RGB identity, exposing 6,074 known shared-leaf validation rows. The initial concurrent ZIP scan was rejected after read failures; isolated handles produced zero errors and conflicts. A deterministic grouped draft preserves the sealed test, quarantines its known component siblings, retains 39 classes and explicitly refuses full independence certification with 14,336 unresolved identities. Known-overlap training guards and regression tests were added. The user requested this block be finished before sleep: no new training started. Current evidence and remaining work are in `docs/INDEPENDENCE_HANDOFF.md`.

## Resumed independence implementation — 2 November 2026

AI assistance integrated hashed provenance, quarantine accounting, actual identity
edge validation, source-backed cohort membership and training-readiness checks into
the cache validator. Both training entry points now enforce the independence guard.
The requested Hugging Face source was checked: the 39-class coursework files lack
leaf IDs, and the authors' 38-class upload supplies the existing map with filename
fallbacks, not new physical identity evidence. Verified TLS used the installed
certifi certificate bundle; TLS verification was not disabled.

An exact, full-class Target Spot prefix reconciliation was reproduced against
both author tables, recovering 1,404 rows across 351 leaf groups, separately
labelled from direct author matches. The v3 view reuses all original pixel data,
preserves sealed-test IDs, and remains training-blocked with 12,932 unresolved
identities. Source hashes, proof, new coverage and guard probes are preserved.

A CPU inference diagnostic on 156 real training-only images found unchanged
decisions and unchanged model/BN state across repeats, batch sizes and order.
Its strict raw-logit tolerance failed on small batching differences; that failure
is preserved alongside the maximum probability change of 1.1921e-7. No claim of
bit-identical logits, MPS stability, calibrated probabilities or independent-data
accuracy follows. No new gradient training, architecture change, validation/test
scoring, teammate messages, commits or pushes occurred. Data coordination remains
Farhan's and training/evaluation coordination Zain's; Vivaan owns architecture.

## Phase 5 — qualified research and measured retraining

The user's new Phase 5 directive explicitly authorises qualified research training
despite missing provenance. AI assistance implemented a separate versioned research
schema and hashed acceptance contract, leaving the old blocked draft/certification
flags unchanged. Candidate protocols were compared by provenance and class support
before training. Protocol A was selected and frozen; all sealed test records and
their known-component quarantine remain unchanged. Supplemental author-ID cohorts
retain their incomplete class coverage and unknown-training-relative limitation.

Fresh matched baseline and V1 training, with actual MPS execution, uses identical
optimiser/schedule/batch/split settings and recorded random initial-state hashes.
The initial 15-epoch pair completed; macro-F1-selected results and comprehensive
clean/perturbation metrics are saved. Loss curves triggered the predeclared
extension to 30. Fixed-seed repeats and bounded BN/noise-only follow-ups have
explicit profiles and serial GPU execution. The original mixed-policy proposal
was superseded by a prospectively recorded noise-only intervention to isolate the
noise factor; no V1 outcomes had been inspected when that refinement was recorded.
The initial partial baseline curves had been observed and are disclosed in that
record. No depth/width/refinement or resolution search has been executed.

Added evaluation code records provenance slices, complete classification and
probability-reliability metrics, timing, state-invariance checks and uncertainty
conditional on audited components. The reserved synthetic severity .065 is
blocked until candidate selection is frozen. Historical outcomes remain under
their original protocol. The BN diagnostic clones first-convolution output
before baseline in-place ReLU to retain a valid pre-activation noise comparison;
that issue was corrected before executing the diagnostic, not by changing results.

Resume compatibility explicitly handles the new inactive/default augmentation
policy for older checkpoints. Exact CPU resume is tested for both mixed and
noise-only augmentation, alongside the existing BN/custom-architecture and
optimiser/scheduler/RNG checks. MPS bitwise equivalence is not asserted. Real
experimental scores use official images, not the synthetic unit-test fixtures.
The disclosure record will be completed with final measured outcomes and checks.

### Focused Cherry diagnosis and augmentation steering

The user flagged zero Cherry recall and asked about training augmentation. AI
assistance verified all 60 current Cherry training/validation originals against
labels, original RGB hashes and cached preprocessing, and checked all 1,052
class joins against the pinned original authors' CSV/Git blob. Seven CPU class
confusions reproduce recorded MPS decisions. V1 fits all 50 training examples
but recalls only 0–2 of ten validation examples; three training leaf groups and
a visual capture-setting difference are documented. This exposes an image-count
acceptance weakness; metadata-only alternative allocations are exploratory,
not a replacement split or a claimed fix. The source segmented variant alters
foreground colour and was not used as a controlled replacement. No labels or
test data were changed.

The current noise-only run applies augmentation during updates only. At the
user's steering, a full mixed-augmentation candidate was prospectively declared
with the existing transform policy, matching other training settings and initial
seed/weights. The earlier no-augmentation controls remain valid controls. The
waiting finalizer was stopped before selection/stress scoring and replaced with
a version that waits for the added experiment; active training was untouched.
Candidate selection rules stay fixed while the candidate list is transparently
amended before the added run's outcomes. Held std .065 remains unscored until
all candidates are frozen. Mixed augmentation is a bundle, and its effects
cannot be attributed to one transform. Normal validation stays deterministic.

## Phase 6 — bounded Cherry generalisation experiments

AI assistance completed Protocol A, preserved its 950 artifact files by hash,
then materialised the user's exploratory E and three supplementary Cherry-only
CV manifests from provenance/counts. Test/quarantine, labels and pixels remain
unchanged. E is explicitly post-hoc and not certified independent. Metadata,
acceptance, guard and out-of-group coverage checks remain separate from scores.

The unchanged39-class V1 trains fresh on E. A predeclared conditional extension,
moderate training-frequency sampler and mild geometry/colour bundle run
sequentially with matched seed42 initial states. The chosen recipe is repeated
from seeds7/2026, never switching to the best seed. Three fixed15epoch raw CV
models score final weights rather than held-fold-selected checkpoints. No
additional grid follows this queue; no deployment approval is implied.

AI-authored evaluation/reporting distinguishes photos from source groups,
positive-only Cherry OOF recall from full-class per-fold precision/F1, shared
unseen-case sensitivity from cross-protocol accuracy comparisons, and seed
variation from new-subject evidence. CPU-only finalisation consumes saved
validation predictions and verifies frozen manifests, historical hashes,
fresh initialisation, resumable state, label/row accounting and test exclusion.
Sixty-six regression tests pass at the interim check. Final measured outcomes,
final regression checks and visual review remain pending while the fixed GPU
queue runs. No labels, historical results, commits, pushes or teammate messages
have been changed/sent.

### Phase 6 reporting continuation and training-only exposure analysis

The running GPU queue was inspected and left uninterrupted. The completed
geometry/colour arm does not improve Cherry recall over the matched sampler
control and lowers macro-F1 under the same maximum budget; the declared choice
therefore repeats the sampler-only recipe. CPU reporting now verifies full
validation counts, final-weight CV policy, unique out-of-group coverage and
positive-only OOF scope. Four additional temporary-fixture tests verify those
scientific safeguards.

At the user's explicit steering, AI assistance calculated conditional
within-Cherry group exposures with all39class masses held fixed. Image-level,
tempered, uniform-leaf and2×/3×expected-cap calculations use E training counts
and identities only. Expected unique photos, repetition variance and exact
per-photo binomial tails distinguish expected caps from hard limits. Four
additional arithmetic tests pass. These policies have not been connected to
the trainer; no new experiment or grid is initiated. The final recommendation
remains subject to the predeclared CV evidence and Vivaan's review.

### Phase 6 completed outcomes and review boundary

The existing serial GPU queue completed without interruption or duplicate
training. All three E selected-recipe seeds recall the same5/11 Cherry photos;
all miss six photos of source leaf63. Supplementary raw fixed15epoch final-weight
CV produces31/60 image recall and81.4% equal-group recall across11source groups.
Leaf5 recalls3/22, leaf26 recalls18/22 and leaf63 recalls0/6 out of group. These
results are not a full multiclass OOF estimate or the selected E sampler's CV
performance. Models have overlapping training data and CV seed42 matches E42
initialisation; fresh fitting does not establish independent acquisition samples.

AI assistance generated separate control/seed learning curves, full metric and
error records, source-snapshot comparisons and the concise interpretation in
docs/phase6_results.md. The final74-test suite passes;950Phase5 files plus prior
68/21-file hash snapshots remain unchanged. All84 saved validation prediction
files, fresh initialisation/resumable states, four frozen manifests, sealed-test
order and quarantine pass verification. No test image is scored or used for
diagnosis. Full physical independence remains uncertified.

A capped within-Cherry group sampler is proposed as one future controlled fit,
with all39class masses retained. Training-only exposure arithmetic supports the
3× expected cap as a moderate contrast; it is not a hard repetition ceiling or
evidence of better model accuracy. It has not been wired into training or run.
Architecture remains unchanged, V1 is not released/frozen, and no further grid,
deployment, commit, push, merge or teammate message has been initiated.

## Phase 7 — user-approved single controlled sampler experiment

Vivaan explicitly approved one fresh seed42 fit with the pre-analysed3×expected
repetition-cap policy. AI assistance added a separate sampling-policy branch,
preserving the legacy path and all39expected class masses. Only verified Cherry
training groups are redistributed. Every epoch adds photo-level repetition
records to the existing class/group audit. No validation or test content enters
weight calculation. The unchanged E partition and original initial-weight hash
are verified before fitting;889Phase6 files/documents are protected by a new
SHA snapshot. No Phase6 result, manifest or source snapshot is modified.

New tests check class-mass preservation, unchanged non-Cherry image weights,
held-row exclusion, resolved identities and exact BN/dropout/optimizer/Plateau/
RNG resumption. CPU and explicitly executed MPS synthetic resumption tests pass.
The79-test default suite passes with the one Metal-only check skipped there and
passed separately. Synthetic fixtures are only correctness checks, not project
training data or additional experimental outcomes.

The one approved real-data fit uses the previous profile except sampling policy.
A .005 absolute macro-F1 material-decline review threshold is declared before
fitting, while the original checkpoint-selection rule remains unchanged. The
report will expose all per-class regressions and actual exposures irrespective
of that threshold. During training, the unchanged control's24epoch sampler stream
was exactly reproduced on an index-only CPU loader, without reading pixels or
training another model. No replication/grid/deployment follows automatically.

### Phase 7 completed evidence

The approved fit completed30epochs, selecting epoch26 by the unchanged macro-F1
policy. Accuracy.98785597 and macro-F1.97565854 improve against the sampler42
control, but Cherry stays5/11 with identical four-group recalls and leaf63zero/six.
Training Cherry49/49 and CE.0000406 coexist with validation CherryCE5.3632,
slightly worse than control5.1158. False-healthy errors increase3to4. This is not
a Cherry generalisation repair and no replication/grid is initiated.

Index-only replay verifies every recorded class/group/photo audit and final
loader RNG state for both full runs. Expected class masses remain unchanged;
actual39class counts are identical across the shared24epochs. Observed singleton
draws10.53–11.53/epoch and large-group draws61.93/64.27 match the intended
redistribution; realised per-photo repetitions can exceed the expected cap.

A missing reporting variable was corrected after evaluation. The failed log,
report source and partial output are retained; model training/evaluation were
not repeated. Final tests pass; all889Phase6 protected files/documents and prior
950/68/21 snapshots are unchanged. Learning/reliability/confidence figures are
reviewed. The interpretation recommends independently sourced diverse Cherry
leaves with provenance, with no automatic new experiment, deployment or commit.
