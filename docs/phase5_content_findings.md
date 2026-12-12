# Phase 5 content diagnosis — initial matched run

These findings describe the initial 15-epoch seed42 V1 and the frozen dataset.
They do not change labels, remove difficult records or reallocate the split.
Final model scores may differ; the preserved initial predictions are the source.

## Image count conceals limited training diversity

Cherry powdery mildew has 50 training images but only **three audited source/
author components**. Its ten validation images span eight components. The contact
sheet includes all 60 records: `artifacts/phase5/cherry_content_audit.png`.
Training examples appear to use tabletop backgrounds; validation includes
outdoor/sky scenes as well as tabletop views. This is a qualitative visual
observation, not a verified acquisition-domain annotation or causal attribution.

The initial V1 recalls only 2/10 Cherry powdery mildew examples. All eight misses
are predicted as Background_without_leaves. That class has F1 0.333 despite
98.47% overall accuracy. Small support makes the exact recall estimate imprecise.
Overall ECE is 0.00416, but top-label ECE conditional on the ten true Cherry
examples is 0.80868. The small-support diagnostic reveals severe local
overconfidence that the aggregate hides; it is not fitted probability calibration.
Image-count acceptance floors do not guarantee adequate physical-leaf diversity.
The selected protocol did not optimise per-class component diversity; this is
an explicit limitation, not grounds to modify its frozen allocation after seeing
performance. Candidate C had six training and five validation Cherry components
but only six validation images, failing the predeclared image-support threshold.
Supplementary component counts are recorded separately without changing selection.

Near-perfect training accuracy alongside this failure does not demonstrate a
capacity shortage. Additional independent disease examples and a prospectively
specified domain/foreground intervention have a stronger rationale than simply
making the network deeper. Background dependence is a hypothesis: border masking
also occludes leaf edges, so that sensitivity test does not isolate background.

## Disease status alone also conceals errors

The initial V1 makes 73 class errors, including 21 with maximum softmax ≥.9.
Healthy pepper contributes 17 errors among 60 validation images; 13 are predicted
as healthy soybean. Their auxiliary healthy/diseased status can be correct while
their species/disease classification is wrong. Conversely, diseased leaves
predicted as background are separate failures from false-healthy predictions.
Both full class metrics and the complete three-way status confusion are needed.

## Flagged content is present in the original source

Strawberry leaf-scorch rows 36080 and 36336 visibly contain a marker and scene
rather than an isolated diagnostic leaf. They warrant expert annotation/content
review; model agreement or visual inspection alone cannot supply a new disease
label. Both records remain in the original class and evaluation partition.

Those two records and Cherry field-view rows 5851/6768 were decoded again from
the pinned original Parquet files. All four original class labels and original
RGB hashes match the manifest; fresh bilinear preprocessing exactly matches the
cached 128×128 pixels. Original source dimensions are 256×256. The proof is
`artifacts/phase5/content_source_audit/report.json`, with original PNGs saved.
This rules out a source/cache mismatch for these examples; it does not certify
the clinical correctness of their annotations or explain every model failure.

The baseline, split and all difficult examples remain preserved. These findings
are development-set diagnosis, with the associated adaptive-analysis limitation.
The reserved test is not loaded or scored.
