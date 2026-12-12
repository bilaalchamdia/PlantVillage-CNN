# Phase 8: user-terminated native-resolution experiment

The user stopped this experiment after 24 completed epochs, during the next
epoch. It is not a normally completed 30-epoch run and was not retroactively
terminated at epoch 19. Both best.pt and last.pt remain preserved, with hashes
recorded in artifacts/phase8/checkpoint_preservation_at_stop.json. No resumption
or queued final evaluation is authorised by the Phase 9 audit.

| Saved validation metric | Phase 7, 128×128 | Phase 8, 256×256 |
| --- | ---: | ---: |
| Selected epoch | 26 | 24 |
| Accuracy | 98.7856% | 98.5553% |
| Macro-F1 | .975659 | .972657 |
| Cross-entropy | .048019 | .050277 |
| Cherry recall | 5/11 | 5/11 |
| Cherry precision | 1.0000 | .8333 |
| Cherry F1 | .6250 | .5882 |
| False healthy / 3,682 diseased | 4 | 3 |
| Sum of completed epoch minutes | 23.51 | 72.91 |

Source: saved Phase 7 report and Phase 8 native256_seed42/report.json. Phase 8
accuracy is 4,707/4,776. Completed-epoch durations exclude startup, partial work
and final evaluation. No completed native-resolution epoch exceeded Cherry
recall 5/11. At the selected checkpoint, aggregate metrics and Cherry precision
are worse than Phase 7; the interrupted run does not establish what later epochs
would have achieved. There is no observed Cherry-recall benefit to justify more
resolution experiments.

Selected-checkpoint leaf-group recall, leaf 63 recall and Cherry-specific
cross-entropy were not saved in the regular training metrics. They cannot be
inferred from 5/11 recall. The queued per-image, robustness and latency evaluation
did not run. Historical Phase 7 leaf 63 recall remains 0/6; do not silently assign
that result to Phase 8. The sealed test remains unevaluated.
