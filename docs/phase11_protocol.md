# Phase11 frozen protocol

Feasibility: exact Phase7 index-only replay,30epochs,10410 batches,735 active
batches,1631 valid anchor appearances,974 unordered cross-leaf pair appearances.
All21 combinations of seven training leaves occur. Each group supplies109–522
valid anchors over the run. Mean54.37 anchors/epoch; repeated views are not
independent data. Approximately7.1% of original batches provide supervision.
Sufficient to test an in-batch objective, not proof of adequate statistical power.
No batch regrouping, memory bank, extra forwards, exposures or added parameters.
A memory bank would introduce stale embeddings/state; regrouping would alter
batch-normalisation and gradient composition and need a matched batching control.
Neither is used.

Primary control Phase7 capped sampler,128pixels,seed42; exact original initial
state hash asserted. Original backbone/classifier/output/task unchanged. No
species head. Objective: class CE +0.1 * cross-leaf contrastive loss,temperature0.1.
L2-normalise pooled256-dimensional features before original classifier dropout.
For each Cherry powdery-mildew anchor, positives are other sampled Cherry views
from different documented training leaf groups; same-leaf views and self are
excluded. Other-class samples, including healthy Cherry and background, supply
negatives. Average negative log-softmax over positive appearances then over valid
anchors in that batch. No valid anchors: exactly zero auxiliary loss. Sampling
multiplicity retained; per-group counts disclosed. This targets Cherry anchors
only; negative features from other classes also receive gradients. No identity
inference for unresolved groups. Validation/test cannot enter the loss.

Weight and temperature fixed before fit; not searched. CE remains scheduler,
stopping and selection tie-break loss; macro-F1 remains primary. Maximum30epochs,
CE patience6, unchanged AdamW/Plateau/64batch profile. Record valid anchors/pairs
and active-batch mean loss everyepoch, compare exactly to replay. Validation
remains class CE only. Full weighted training objective is not substituted for
validation CE. Loss may yield weak supervision or harmful class compression;
negative result applies to this fixed design, not all contrastive methods.

Source snapshots and checkpoints preserve model/optimiser/scheduler/RNG. Synthetic
CPU and MPS resumption tests exercise the actual loss; no persistent bank exists.
Inference label mapping and initial outputs unchanged. Evaluate standard39 metrics,
Cherry4groups, errors, falsehealthy, robustness and compute. CPU feature diagnostics
compare same49training diseased leaves and all training healthy Cherry between
selected control/candidate: cross-leaf cosine, disease-vs-healthy similarity,
variance and effective rank. These are diagnostics, not checkpoint criteria.

No independent validation claim: the11photographs/fourleaves were repeatedly
examined. No Phase12 or deployment follows automatically. If no Cherry benefit,
end local Cherry-specific optimisation and prioritise coursework integration;
reliability remains unresolved. Sealed test and quarantine never used for training
or model selection. Vivaan architecture; Zain training/evaluation coordination.
