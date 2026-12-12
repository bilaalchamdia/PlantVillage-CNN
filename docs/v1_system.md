# Complete CNN research system V1

## Scope and preserved reference

The official 39-class baseline remains in `artifacts/official_baseline_run1/`.
Its saved metrics (78.77% accuracy, macro-F1 0.7283, loss 0.7064) were verified
against the checkpoint and re-evaluated on the same validation IDs. V1 adds
separate model, reusable data/training/metrics modules and distinct outputs.
No pretrained weights are used. The first comparison disables augmentation;
the separate augmented experiment tests a documented training policy.

## Components

- `plant_disease_cnn/v1.py`: `PlantDiseaseCNNV1` and its default configuration.
- `research/data.py`: contract/split checks, lazy memory-mapped Dataset and
  optional train-only augmentation.
- `research/training.py`: reusable Adam/AdamW trainer, optional plateau LR
  scheduler, validation-loss early stopping, atomic checkpoints, resume support
  and CPU/CUDA/MPS selection.
- `research/metrics.py`: class metrics, top-k, ECE/reliability, confidence
  histograms and auxiliary healthy/diseased/background analysis.
- `scripts/train_v1.py`, `evaluate_v1.py`, `predict.py`: training, comprehensive
  validation and single-image inference commands.
- `scripts/analyse_v1.py`, `audit_near_duplicates.py`, `plot_v1.py`: architecture
  analysis, perceptual screening and exported diagnostic figures.

The optional `research` dependency group supplies Pillow, PyArrow and Matplotlib;
the model package itself continues to depend only on PyTorch.

## Reproducible training

Recovery hardening: a generic `CNNConfig()` is no longer accepted as V1 because
it would substitute a three-stage topology. Deliberate topology ablations need
`--allow-custom-architecture` with `--model-config`; the intent is recorded in
checkpoints. Resume uses the saved architecture rather than reconstructing from
defaults. See [the recovery report](v1_recovery.md) for tests and verified status.

For a separately named longer experiment, use the explicit
`configs/v1_adamw25.json` profile with `--profile` and a fresh `--output`.
`--dry-run` prints all effective settings without training. Historical
five-epoch Adam runs remain labelled as such; the AdamW profile is not a measured
result. CLI overrides apply only when explicitly supplied.

Run from the repository root in the project environment:

```bash
.venv/bin/python -m scripts.train_v1 --device auto --output artifacts/my_v1_run
```

Default: four 32/64/128/256 stages, two convolutions per stage, BN, ReLU,
dropout 0.2, 128×128 cached RGB inputs, Adam 0.001, batch 64, seed 42 and five
epochs. Augmentation, scheduling and early stopping are disabled in the initial
fixed-budget comparison. Metal is available in an ordinary local terminal;
Codex's restricted sandbox required separate GPU execution approval. CPU is
the automatic fallback; CUDA support is implemented but was not exercised here.

Supported options include `--optimizer AdamW`, `--weight-decay`, `--lr`,
`--batch-size`, `--scheduler plateau`, `--patience`, `--workers` and
`--model-config path.json` (an explicit `CNNConfig` dictionary). Custom model
configuration must retain 39 outputs. Model forwards also support 256×256;
the present cached training pipeline is intentionally 128×128. A future 256
cache must reuse row membership rather than regenerate splits or merely upsample
the 128 cache and claim original detail was recovered.

Exact CPU resume was tested, including AdamW and scheduler state:

```bash
.venv/bin/python -m scripts.train_v1 \
  --resume artifacts/my_v1_run/last.pt --epochs 10 \
  --output artifacts/my_v1_continuation
```

Resume requires matching model/data/optimisation settings; epochs may extend.
`last.pt` includes optimiser, scheduler, RNG states, history and best model
state. `best.pt` is inference-only and is deliberately rejected for resume.
GPU seeds are recorded/restored, but cross-device or cross-version bitwise
reproducibility is not promised. Checkpoints and JSON reports are atomically
replaced; existing experiment directories are protected from reuse.

## Model selection and stopping

Primary selection is **validation macro-F1**. Exact ties are resolved by lower
cross-entropy, higher accuracy, then the earlier epoch. Early stopping is a
separate optional policy based on strictly improving validation loss; its
patience counter and scheduler state are saved. The fixed-budget comparison has
no early stopping or LR schedule, matching the baseline experiment's policy.

Per-epoch logs distinguish update-mode training metrics (moving weights and
active dropout/BN) from end-of-epoch eval-mode training metrics. Learning curves
compare the latter with validation. Selected-checkpoint predictions are checked
against the recorded confusion matrix after restoration.

## Data and comparison controls

The manifest is reused without regeneration: 38,811 train / 8,317 validation /
8,319 reserved test images, pinned dataset revision and original label order.
Contract checks verify complete/disjoint row sets, class coverage, label ranges,
record/label agreement, cache dimensions and zero cross-split exact pixel hashes.
The data loader lazily maps uint8 pixels, stacks batches and scales to [0,1]
before transfer/forward. Validation and test inputs are deterministic. Test
images are never model-scored for selection in these experiments.

The original baseline ran on CPU; V1 ran on Apple M4 Pro Metal. Same-device
forward benchmarks are provided for fair latency comparisons, but historical
training-duration differences must not be attributed to architecture alone.
Both use the same split, resolution, epoch budget, optimiser, LR and batch size.
V1 also changes convolution depth, BN, dropout and initialisation together;
the new DataLoader's shuffle sequence was not an exact replay of the historical
manual sampler. This is a one-seed configuration comparison, not an isolated
causal depth/BN ablation. Follow-up matched-sampler, repeated-seed studies are
needed before asserting architecture optimality.

## Metrics and undefined cases

Every V1 epoch records accuracy, macro-F1, macro precision, macro recall/balanced
accuracy, per-class precision/recall/F1/support, CE loss, top-3/top-5, confusion,
15-bin ECE, reliability-bin counts and correct/incorrect probability histograms.
Zero-denominator class metrics contribute zero to macro averages and are flagged
explicitly; classes are not silently removed. Empty reliability bins are null.
Old baseline logs lack some historical epoch-level quantities; these are not
fabricated. Its selected checkpoint receives the expanded evaluation suite.

Healthy labels are identified by the verified `___healthy` suffix, background
by its explicit class name, and the remaining labels as diseased. The auxiliary
status confusion matrix retains all three categories. A background prediction
on a true leaf counts as an error; false-healthy rates use all true diseased
images as denominator. This auxiliary task ignores disease/species identity
and must not replace the 39-class metrics.

ECE is `sum(bin_count/N * abs(bin_accuracy - bin_mean_max_probability))` with
15 equal-width bins, including probability 1 in the last bin. It is an empirical,
bin-dependent in-distribution estimate, not proof of calibrated confidence under
shift. No temperature scaling was fitted. Plots show empirical reliability and
probability distributions; softmax scores are not presented as guaranteed confidence.

## Robustness experiments

Validation copies receive brightness multipliers 0.75/1.25, rotations ±15°
(bilinear interpolation/reflected padding), Gaussian blur 5×5 sigma 1,
Gaussian noise standard deviation 0.05 in [0,1] units (seed 20261101, clipping),
and outer-border masking to gray 0.5 at 15% of each edge. Border masking removes
about 51% of pixels and can erase leaf lesions as well as background: it is an
occlusion/sensitivity proxy, not isolated background segmentation evidence.
These stress tests do not establish real-world field generalisation.

The separately named augmentation run uses flips, rotations ±15°, brightness
and saturation factors 0.9–1.1, plus batch-level probability 0.5 of blur
(sigma uniform 0.5–1) and probability 0.5 of noise (std uniform 0–0.03).
It changes the augmentation policy as a whole, not a single transform ablation.
The policy was designed after observing validation stress failures, so later
stress improvements are development evidence, not an unseen robustness benchmark.

## Leakage and deployment limitations

Perceptual screening found 60 dHash-distance≤2 train/validation pairs involving
43 validation records. At least one visually inspected pair showed the same
scooter scene with small differences across splits. Exact-pixel protection alone
therefore does not establish independent examples. The original split was
preserved for comparison, and a post-hoc exclusion diagnostic is reported for
both models. It does not certify the unflagged set: coarse dHash can miss related
leaves or flag unrelated similar silhouettes. A grouped, leakage-audited split
and independent field data remain necessary before deployment claims.

See [the architecture derivation](v1_architecture.md) and the generated
`artifacts/cnn_v1_comparison/` results for measured model trade-offs. AI-assisted
code and decisions are recorded in `ai_assistance.md`. No commits or pushes
are made automatically.
