# Phase11 final decision — end local Cherry-specific optimisation

The single authorised run finished all30epochs without restarting or changing
the experiment. The fixed macro-F1 policy selected epoch27. Evaluation and CPU
reporting completed; best/last checkpoints and source snapshots are preserved.

| Metric | Phase7 | Phase11 |
|---|---:|---:|
| Accuracy | 98.7856% | 98.6600% |
| Macro-F1 | .975659 | .974201 |
| Validation CE | .048019 | .048855 |
| Cherry recall | 5/11 | 5/11 |
| Cherry precision / F1 | 1 / .625 | 1 / .625 |
| Cherry equal-group recall | 75% | 75% |
| Leaf63 | 0/6 | 0/6 |
| Cherry CE | 5.3632 | 6.2051 |
| False healthy /3682 diseased | 4 | 2 |

Leaves58,60,62 retain2/2,2/2,1/1 correct. All six leaf63 errors cross species:
Apple scab3, Citrus greening1, Pepper bacterial spot1, Tomato Target Spot1.
Correct Cherry labels remain outside top5 for all six errors. No epoch exceeds
5/11 Cherry recall. Cherry training recall remains49/49.

The in-batch objective actually received1631valid anchor appearances and974
unordered pair appearances across735batches. Every observed epoch's sampler
summary and pair/anchor counts exactly match the prior index-only replay.
All21leaf-pair types were represented. Repeated sampled appearances are not
independent observations. Same-leaf positives were excluded, exposure/batching
unchanged, no bank or extra forward passes. Original initial-state hash matches
Phase7; zero added parameters. CPU and separate MPS exact-resumption tests pass.

## Representation evidence

Training diseased cross-leaf cosine similarity changes.90943→.98980;
equal-group centroid similarity.91045→.99221. Diseased-vs-healthy training
similarity decreases.52976→.19746. Thus the objective aligned the known diseased
leaves and separated them from healthy Cherry, yet failed to transfer.

Effective rank on the combined266training Cherry photographs falls6.08→3.18,
showing more concentrated representations. Normalised feature variance increases
.000790→.001164 and healthy/diseased separation improves. This does not support
trivial all-inputs-identical collapse; it does show substantial compression.
These are limited training-subset diagnostics, not proof that all useful disease
variation is preserved or that no local dimensional collapse occurs. Near-perfect
training clustering alone is not generalisation. Active-batch contrastive loss
falls3.184 at epoch1 to.119 at epoch30; batch compositions differ, so this is a
trend description, not a fixed-cohort objective comparison.

## Other classes and cost

F1 improves for12classes, declines for13, and is unchanged for14. Largest drops:
healthy Pepper.9310→.8807 (recall90%→80%); Apple scab.9639→.9425;
healthy Cherry.9895→.9691; Tomato mosaic1→.9825; Tomato early blight.9724→.9560.
False-healthy errors improve4→2, but that does not offset the uncorrected Cherry
failure or establish a replicated improvement.

Parameters stay1,183,239; best checkpoint4,757,645bytes. Recorded epoch time26.26min
versus23.51min for Phase7 (~11.7% higher); separate runs, excludes startup/IO.
M4Pro MPS float32 forward benchmark: batch1 median.956ms; batch64 median24.111ms,
~2654images/s.10warmups,30synchronised repetitions, excludes decoding/transfers.
Inference architecture unchanged; contrastive computation is training-only.

## Decision and scope

This is a negative result for the fixed weight.1,temperature.1,parameter-free
in-batch objective. It does not disprove every contrastive approach, but provides
no justification for another local Cherry-specific search. End this experiment
series and move to coursework integration work when instructed. No Phase12,
training grid, commits, pushes or deployment was launched. Deployment reliability
for Cherry remains unresolved; software packaging must not be described as a
scientific repair. The repeatedly inspected11validation images cannot establish
independent generalisation. Original sealed test/quarantine remain untouched.

Full metrics/robustness/calibration/confusion/figures: artifacts/phase11/evaluation/.
Per-epoch table: artifacts/phase11/epochs.csv. Full comparison and feature metrics:
artifacts/phase11/comparison.json. Per-class changes: per_class_comparison.csv.
Checkpoint hashes: checkpoint_hashes.json. AI assistance covered implementation,
feasibility replay, tests, execution and interpretation; no independent botanical
verification was performed. Vivaan architecture; Zain training/evaluation.
