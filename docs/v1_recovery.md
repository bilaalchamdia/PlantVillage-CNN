# V1 recovery and completion status — 1 November 2026

Historical recovery snapshot: this precedes Phase 4. The AdamW-25 profile
described below as unexecuted has since been run; see [Phase 4](phase4.md) for
the subsequent experiments. Original results and recovery artifacts remain
preserved.

## What was actually recovered

The first unfinished task was correctness hardening, not a missing training run. The baseline and both V1 training reports explicitly record completed status, five history rows and restored-checkpoint verification. The BN refresh has a different postprocessing report schema; its checkpoint and full evaluation exist and were strictly restored. Seven saved checkpoints restored all parameters and BN buffers exactly with the corrected loaders. No expensive training was rerun.

| Model | Parameters | Best epoch | Accuracy | Macro-F1 | Validation loss | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 98,279 | 5 | 78.77% | 0.7283 | 0.7064 | 1463.7 |
| V1 no augmentation | 1,183,239 | 4 | 95.19% | 0.9338 | 0.1408 | 413.6 |
| V1 augmentation | 1,183,239 | 5 | 90.51% | 0.9024 | 0.2895 | 546.0 |
| V1 augmentation + BN refresh | 1,183,239 | 5 | 97.74% | 0.9709 | 0.0720 | 546.0 |

The BN-refresh row shares the augmented run's training time; it is not a fourth training run and extra refresh runtime was not recorded. Baseline timing was CPU, V1 timings GPU, so these are not architecture-only training-speed comparisons. The original baseline selection by validation loss remains unchanged. New V1 selection uses macro-F1, lower loss, higher accuracy, then earlier epoch.

## Corrections implemented

Final verification: **25 tests passed**. This includes real cache validation,
capped-audit handling, profile resolution, V1 substitution rejection, known-answer
metrics, perturbation immutability and exact CPU BN/optimizer/scheduler/RNG resume.
All original checkpoint/report hashes still match the recovery snapshot.

1. **Architecture substitution:** generic three-stage `CNNConfig()` cannot silently stand in for V1. Nonstandard topology needs explicit opt-in; widths/BN/dropout remain configurable. Existing four-stage checkpoints are compatible.
2. **Resume:** actual recorded architecture is constructed before state loading. Mismatching user-supplied architecture is rejected. Intentional custom architecture metadata is preserved and restored. CPU continuation with BN, dropout, AdamW, scheduler and RNG states was tested against uninterrupted execution; model parameters, BN buffers and optimiser/scheduler/RNG states match exactly. Existing GPU checkpoints restore exactly, but GPU continuation bitwise determinism was not independently established.
3. **Near duplicates:** the producer now stores the complete `flagged_validation_row_ids` independently of its capped examples. Evaluation validates the audit manifest and row membership. Legacy examples are accepted only when their unique row count proves completeness; incomplete legacy audits fail clearly. The existing audit contained all 60 pairs/43 IDs and was safely migrated to a separate complete-interface file without rerunning hashes or changing the split.
4. **Training settings:** historical experiments actually used Adam, LR 0.001, batch 64, five epochs, no scheduler and no early stopping. They have not been renamed AdamW experiments. `configs/v1_adamw25.json` explicitly records AdamW, LR 0.001, weight decay 0.01, 25 epochs and patience 5; its dry run is tested so CLI defaults cannot replace profile values. It is prepared, not executed.

## Execution status and next choice

**Completed:** architecture, full-dataset baseline and A/B training, train-only BN diagnostic, complete validation/calibration/status metrics, stress evaluations, model/latency analysis, plots, checkpoint restoration, CPU resume and regression tests. The reserved test set remains unscored.

**Not executed:** 25-epoch AdamW, a matched-seed optimiser ablation, 256-resolution training, residual/attention variants and final test evaluation. None is needed to repair an interrupted run because the existing runs completed. The longer profile is available with a new output directory; it must not be used to silently change an existing Adam continuation.

Evidence favours fixing split independence and isolating noise sensitivity before increasing model size or blindly running every suggested candidate. Noise macro-F1 remains 0.5168 versus baseline 0.6245. Train-only BN refresh raised augmented macro-F1 from 0.9024 to 0.9709 at identical weights, showing inference statistics remain important. Train/validation curves do not show a large aggregate overfitting gap, but one-seed/split evidence and confirmed near-duplicate overlap limit generalisation claims.

A defensible next experiment would hold architecture, seed, optimiser, batch size and epoch budget fixed while changing only training-noise severity, evaluating a predeclared severity sweep. A grouped split must be created and both models retrained before leaf-independent claims. Broader architecture changes are deferred because current capacity already gives high clean macro-F1.

## Reproduction and review

```bash
.venv/bin/python -m scripts.train_v1 --profile configs/v1_adamw25.json --dry-run
# New experiment only, not resumption of the completed Adam run:
.venv/bin/python -m scripts.train_v1 --profile configs/v1_adamw25.json --output artifacts/v1_adamw25_run1
```

The complete-interface audit is `artifacts/v1_near_duplicate_audit_complete.json`; pass it with `evaluate_v1 --duplicate-audit` when re-evaluating into a new output directory. Recovery state/checkpoint evidence is in `artifacts/v1_recovery_verification/report.json`. Full measured metric/robustness analysis remains in [V1 results](v1_results.md), architecture and gradient mathematics in [V1 architecture](v1_architecture.md), and usage in [V1 system](v1_system.md).

No original experiment artifacts, dataset split, checkpoints or Git history were overwritten. No commits/pushes/merges occurred.
