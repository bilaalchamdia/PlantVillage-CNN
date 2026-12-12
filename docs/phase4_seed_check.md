# Phase 4 second-seed check

> **Independence audit update:** author metadata confirms that 6,074/8,317 historical validation images share a leaf identity with training. These scores are historical image-split results, not independent-leaf performance. See [the current handoff](INDEPENDENCE_HANDOFF.md). Full 39-class independence remains uncertified.

The estimator was fixed to cumulative training-only BN before observing seed 7. Both runs use AdamW .001/decay .01, plateau factor .5/patience 2, batch 64, maximum 25 epochs, loss-based stopping patience 5, no augmentation, V1/128 (1,183,239 parameters), and the identical official partition. Within-run checkpoint choice remains macro-F1 first.

Manifest SHA-256: `ff7d6cdc4b7fc522be5b75722d13b86870a28f9fb52e6da25d240b1fb3ccd914`. Inference hardware: Apple M4 Pro, mps, PyTorch 2.11.0.

| Model | Epoch | Accuracy | Macro-F1 | CE | ECE | False healthy |
|---|---:|---:|---:|---:|---:|---:|
| seed42_raw | 22 | 99.723% | 0.99614 | 0.01222 | 0.00117 | 0 |
| seed42_cma | 22 | 99.796% | 0.99713 | 0.01202 | 0.00107 | 0 |
| seed7_raw | 24 | 99.760% | 0.99681 | 0.01322 | 0.00116 | 0 |
| seed7_cma | 24 | 99.772% | 0.99687 | 0.01249 | 0.00098 | 0 |

CMA procedure, two seeds: accuracy mean 99.784% (sample SD 0.017 percentage points); macro-F1 mean 0.99700 (sample SD 0.00019). This is a small variability check, not a precise uncertainty estimate.

Frozen candidate: **seed42_cma**, checkpoint `artifacts/phase4_plateau_cma/best.pt`. This retains the first-study choice from before seed-7 training; the replication does not trigger best-seed switching. Highest observed clean macro-F1 among these diagnostic states: **seed42_cma**. Both seeds remain in the CMA aggregate even if a raw diagnostic ranks higher.

## Robustness (macro-F1)

| Condition | Seed 42 raw | Seed 42 CMA | Seed 7 raw | Seed 7 CMA |
|---|---:|---:|---:|---:|
| clean | 0.9961 | 0.9971 | 0.9968 | 0.9969 |
| brightness:0.75 | 0.9388 | 0.9363 | 0.9753 | 0.9721 |
| brightness:1.25 | 0.9642 | 0.9688 | 0.9630 | 0.9683 |
| rotation:-15 | 0.9905 | 0.9904 | 0.9874 | 0.9884 |
| rotation:15 | 0.9890 | 0.9895 | 0.9839 | 0.9854 |
| blur_sigma1 | 0.7342 | 0.7382 | 0.6833 | 0.6760 |
| noise_std0.05 | 0.2890 | 0.2926 | 0.3163 | 0.3091 |
| border15pct_gray | 0.7430 | 0.7562 | 0.7180 | 0.7186 |
| noise_std0.01 | 0.9960 | 0.9968 | 0.9962 | 0.9965 |
| noise_std0.03 | 0.7984 | 0.7997 | 0.7888 | 0.7936 |
| noise_std0.08 | 0.0313 | 0.0302 | 0.0445 | 0.0448 |

## Classes with the lowest recall in either CMA repeat

| Class | Same validation support per seed | Seed 42 recall | Seed 7 recall |
|---|---:|---:|---:|
| Potato___healthy | 23 | 0.9565 | 1.0000 |
| Corn___Cercospora_leaf_spot Gray_leaf_spot | 77 | 1.0000 | 0.9610 |
| Corn___Northern_Leaf_Blight | 148 | 0.9865 | 0.9797 |
| Tomato___Late_blight | 286 | 0.9825 | 0.9965 |
| Apple___Apple_scab | 94 | 1.0000 | 0.9894 |
| Pepper,_bell___healthy | 222 | 0.9910 | 0.9955 |
| Cherry___healthy | 128 | 0.9922 | 0.9922 |
| Tomato___Leaf_Mold | 143 | 0.9930 | 0.9930 |
| Potato___Early_blight | 150 | 0.9933 | 1.0000 |
| Background_without_leaves | 171 | 1.0000 | 0.9942 |

The supports are shared observations, not doubled independent evidence. Full class precision/recall/F1 and recall differences are saved in `artifacts/phase4_repeat_comparison/per_class_repeat.csv`.

Raw and refreshed states remain separate. Neither global ECE nor zero false-healthy counts would guarantee calibrated disease probabilities. Exact duplicate grouping and the 58-row hash sensitivity analysis do not establish independence between leaves. The test set is untouched; synthetic stress scores do not establish field performance. Full seed-7 train/validation losses, per-class metrics, confusion, reliability, confidence distributions, timings and checkpoint hashes are in `artifacts/phase4_seed7_evaluation/`.
