# Phase 5 — qualified research protocol

Status: accepted and frozen; matched training and controlled augmentation experiments are under way. Full physical
leaf independence remains uncertified. The Phase 5 directive explicitly
authorises qualified research despite missing acquisition metadata.

## Decision before training

| Candidate | Train | Validation | Test reserved | Quarantined | Min train / validation support | Primary role |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| A: conservative allocation | 22,187 | 4,775 | 8,319 | 20,166 | 50 / 10 | Selected; all 39 classes |
| B: author-ID-only subset | 13,358 | 2,881 | 8,319 | 20,166 | 0 / 0 across 39 classes | Incomplete class space; 10,723 additional non-test exclusions |
| C: fresh allocation, 10% validation | 24,250 | 2,712 | 8,319 | 20,166 | 54 / 6 | Fails rare-class support floor |

The decision rule was written before allocation C and model evaluation. Require
all 39 classes, at least 20 training and 10 validation records per class, zero
audited component overlap, unchanged test IDs/order and unchanged exclusion of
their component relatives. Rank feasible choices by smallest validation class
support, validation size, training size, then the existing allocation on an
exact tie. Ten examples is a practical floor, not a statistical sufficiency claim.

Only 26,962 non-test records remain after excluding known relatives of test
components. Reallocation cannot recover the 20,166 excluded records; C's 2,063
extra training images cost validation support. B lacks eight classes. Complete
per-class and unresolved counts and overlaps are in
`artifacts/phase5/protocol_comparison.json`.

## Separate statuses and preserved evidence

Protocol: `phase5-A-group-aware-qualified-v1`.

Manifest: `artifacts/phase5/cache/manifest.json`.
SHA-256: `745296db186031a24db77bf4a3a840d797a90f89f248f0a8fd7bf055570c5794`.

- Structurally valid: true.
- Research-training-ready: true, under a separately hashed acceptance contract.
- Known-identity/component disjoint: true.
- Fully independent-leaf certified: false.
- Legacy `training_ready`: false; the incomplete source draft is unchanged.

The new schema validates source manifest, lineage, reconciliation proof, actual
identity edges, quarantine, class support, decision evidence and frozen split
fingerprint. It reuses original pixels and labels. Changing the old draft's
readiness flags cannot obtain this acceptance. No historical-control override
is used for Phase 5.

Unresolved records retain their audited source/pixel/named-leaf/perceptual
components. Singleton groups never certify physical identity. There are 8,829
unresolved training and 1,894 unresolved validation records. The 2,881
author-evidenced validation records are a supplementary slice; unidentified
training records could still be relatives. Report fixed-39 macro metrics with
undefined flags and separately labelled supported-class metrics. This slice
does not provide a complete independent 39-class benchmark. Namespace-reconciled
Target Spot records retain their separate evidence tier and evaluation slice.

The bounded pinned-source audit found no extra physical IDs in the authors'
Hugging Face map. Filename fallback IDs are not acquisition records. No further
speculative identity joins are planned. Pinned sources and evidence are in
[the preceding audit](independence_repair.md).

## Matched experiment design

The first comparison changes the architecture package only: 98,279-parameter
baseline versus existing 1,183,239-parameter V1. Both start fresh, with initial
state checksums recorded. Historical weights and BN buffers are not reused.
The comparison cannot isolate depth from the accompanying width, BN and dropout.

Common settings: RGB 128×128 bilinear images, /255, no fitted normalisation or
augmentation, AdamW lr .001 and weight decay .01, batch 64, seed 42, MPS,
eight CPU threads, zero loader workers. ReduceLROnPlateau monitors validation
CE, patience 2, factor .5, relative threshold 1e-4. Loss early stopping has
patience 6. Select checkpoints by macro-F1, lower CE, higher accuracy, earlier
epoch on exact ties. The sealed test remains unscored.

Initial maximum 15 epochs. The predeclared extension permits a matched maximum
of 30 if either run has not early-stopped and attains a new minimum CE in its
last five epochs. Resume retains optimiser/scheduler/RNG/loader state in a new
directory. Repeat seeds 7 and 2026 use the final common budget/stopping rule.
Seed 42 remains the primary comparison; repeats do not select the best seed.

## Bounded follow-ups

After the raw comparison, separately saved cumulative training-only BN refreshes
hold learned weights fixed and dropout off. This estimates running statistics;
it does not calibrate predicted probabilities. Noise-only training changes one
factor in V1: per batch, with probability .5, Gaussian std sampled uniformly
from [0,.05], clipped to [0,1]. Other settings match the raw seed-42 control.
No flips, rotations, blur or lighting enter this intervention. This refinement
to the initial mixed-augmentation proposal was recorded before inspecting V1
outcomes; the earlier proposal remains preserved as unexecuted.

**Later user-steering amendment:** after the user asked whether training
augmentation is present, the full mixed policy was queued as an additional
matched seed42 run, with a separately saved training-only BN refresh. It uses
H/V flips p=.5 per image, rotations ±15°, brightness/saturation .9–1.1, blur
p=.5 per batch with sigma .5–1 and noise p=.5 with std uniform[0,.05]. Optimiser,
schedule, budget, initial seed/weights and the frozen split match the controls.
The earlier proposal and noise-only predeclaration remain unchanged; the later
addition is recorded in `candidate_selection_amendment.json` before its training.
Initial controls and Cherry failures were already observed, so this is an
explicit exploratory extension. The same selection rules apply to the expanded
candidate list. Final selection and reserved stress scoring wait for this run.
The mixed bundle cannot isolate which individual transform causes any gain.
Normal validation is never augmented during training or checkpoint selection.

The [focused Cherry audit](cherry_diagnosis.md) confirms a class-specific failure
and an image-count acceptance weakness: 50 training photos represent only three
author groups. Metadata-only structural alternatives are saved for a separate
future protocol; the current benchmark remains frozen.

Development noise std values are 0, .01, .03 and .05. A fixed seeded noise
realisation is shared across candidates. Brightness ×.75/×1.25, rotations ±15°,
blur sigma 1 and 15%-border grey masking use evaluation copies. They do not
prove field generalisation; border masking does not causally isolate background.
Noise std .065 is reserved until candidate/checkpoint choices are frozen, then
scored once without subsequent tuning. It is a reserved synthetic severity,
not independent real data. Other severities were explored historically.

The primary candidate uses clean macro-F1 and recorded tie-breakers. A separately
labelled robustness alternative may maximise noise-.05 macro-F1 among candidates
within .01 clean macro-F1 of the primary and no more than .005 higher false-healthy
rate. It does not replace the clean-macro-F1 primary. The policy precedes final
results and prohibits best-seed switching.

Every completed run receives classification, class-support/undefined, CE,
top-k, confusion, false-healthy, ECE, reliability, confidence, learning-curve,
parameter/checkpoint-size, latency/throughput and duration reporting. Source and
environment snapshots, atomic checkpoints and tested safe resume are retained.
Historical and repaired-protocol estimates are reported separately.

Data/split coordination belongs to Farhan, training/evaluation to Zain, and CNN
architecture to Vivaan. The user authorised these local experiments. No teammate
messages, commits, pushes or merges are made.
