# Phase 8: final authorised local resolution experiment

Exactly one fresh seed42 V1 fit compares genuine-source256×256 inputs with the
completed Phase7 cap3 seed42 control at128×128. Maximum30epochs, batch64,
AdamW .001 / weight decay .01, Plateau patience2 / factor.5, CE early-stop6,
no augmentation and capped sampling remain unchanged. Checkpoints rank overall
validation macro-F1, lower CE, higher accuracy, then earlier exact tie. The
fresh initial model-state hash matches Phase7. Architecture remains1183239
parameters and39raw logits. No Cherry-specific checkpoint choice is permitted.

The source-size premise required qualification: the full pinned dataset audit
records54304 supplied256×256 images and1143 supplied256×192 images. Only frozen E
development rows are decoded here:25992square and970non-square images. All60
available Cherry originals were previously source-audited at256×256. The new
cache decodes originals and applies the same square bilinear resize convention
at256. It never enlarges the128cache. The128reconstruction check matches every
development row exactly; all22186training rows lose some spatial information
under128down/up reconstruction. This does not demonstrate loss of diagnostic
information. Non-square sources undergo aspect-ratio distortion under both
policies. Supplied dimensions are not verified acquisition-native dimensions.

The frozen E manifest is inherited through a strict hashed resolution-only
view: all labels, identities, membership/order, quarantine, provenance and
limitations are identical. The native manifest has a distinct hash because
preprocessing and materialisation provenance differ. The global-row-indexed
file contains native development pixels only; sealed and quarantined rows are
unpopulated holes, and the Dataset rejects test access. Parquet reading may load
encoded payloads from mixed row groups, but excluded payloads are never decoded,
inspected or copied. No test evaluation or quarantine release is authorised.

The original preparation assertion incorrectly required every class to be
square. It stopped before training at a256×192 source. The incomplete attempt
is retained atartifacts/phase8_preparation_attempt1. Preparation was corrected
to direct original-source resizing with an explicit size-distribution audit.

CPU/Metal synthetic fixtures verify exact256resumption with sampler, optimiser,
scheduler, BN/dropout and RNG states. A batch64synthetic V1 forward/backward and
checkpoint/CPU-Metal inference preflight establishes feasibility. These are
engineering fixtures, not additional dataset fits. Initial/full-run config and
source snapshots are recorded. Observational memory samples do not alter RNG,
gradients, scheduling or selection; maximum observed allocations are not an
instrumented transient peak. The single orchestrator rejects duplicate starts.

Evaluation uses the existing comprehensive39class suite and all four Cherry
groups. The native blur uses sigma2/radius4 rather than sigma1/radius2, preserving
scale in source-image coordinates. Noise SD is matched in intensity units but
realised independently at each resolution; brightness factors and rotation
angles match. Native benchmarks use256inputs, batch1/64, ten warmups and30
synchronised repetitions. Source/config/sampler/historical integrity checks,
learning curves, class harms, calibration and exposure audits accompany metrics.

The provisional candidate ranks overall macro-F1/lowerCE/higheraccuracy, retaining
the control on an exact inter-model tie. A decline greater than.005absolute
macro-F1 is a material-regression flag. All per-class harms and false-healthy
errors are reported regardless of the global threshold. No Cherry subgroup
selects weights or prompts a policy change. Paired row streams are replayed
without image/model calls and compared over the shared epoch prefix.

This is exploratory development after extensive validation reuse. A successful
leaf63result cannot establish population generalisation or isolate fine texture
as the causal mechanism: relative receptive field, feature statistics and compute
also change. Four held-out author groups remain four subjects. Unknown physical
identities, plant/session relationships and disease verification remain limits.

The optimisation phase concludes after the measured comparison and readiness
audit. No additional fits, seeds, architecture changes, deployment, commits,
pushes or sealed-test scoring follow automatically. Vivaan owns architecture;
Zain owns training/evaluation coordination and Farhan data coordination.
