# Phase 4 measured comparison

> **Independence audit update:** author metadata confirms that 6,074/8,317 historical validation images share a leaf identity with training. These scores are historical image-split results, not independent-leaf performance. See [the current handoff](INDEPENDENCE_HANDOFF.md). Full 39-class independence remains uncertified.

Manifest SHA-256: `ff7d6cdc4b7fc522be5b75722d13b86870a28f9fb52e6da25d240b1fb3ccd914`. Pinned revision: `5ce680f815ea9fab7b6f8346ae4c71e7099696a5`.

Hardware for this inference comparison: **Apple M4 Pro**, device `mps`, PyTorch 2.11.0.

All scores use the same 8,317 validation records, RGB 128×128, bilinear resize and /255 scaling. The held-out 8,319 test records are not evaluated. All gradient runs in this table use seed 42; buffer variants inherit their source weights and use train-only shuffle seed 31415.

| Model | Accuracy | Macro-F1 | CE | ECE | Noise .05 F1 | Blur F1 | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 78.766% | 0.7283 | 0.7064 | 0.0438 | 0.6245 | 0.5775 | 1766 |
| plateau_raw | 99.723% | 0.9961 | 0.0122 | 0.0012 | 0.2890 | 0.7342 | 23 |
| v1_unaug | 95.191% | 0.9338 | 0.1408 | 0.0049 | 0.2160 | 0.5258 | 400 |
| v1_aug_raw | 90.513% | 0.9024 | 0.2895 | 0.0232 | 0.2488 | 0.8812 | 789 |
| previous_best | 97.740% | 0.9709 | 0.0720 | 0.0145 | 0.5168 | 0.7901 | 188 |
| adamw_raw | 97.703% | 0.9725 | 0.0709 | 0.0056 | 0.2980 | 0.7044 | 191 |
| adamw_cma | 98.798% | 0.9854 | 0.0354 | 0.0056 | 0.2762 | 0.6878 | 100 |
| adamw_ema | 98.858% | 0.9856 | 0.0370 | 0.0054 | 0.2715 | 0.6821 | 95 |
| adamw_last_cma | 98.305% | 0.9772 | 0.0536 | 0.0025 | 0.2540 | 0.6027 | 141 |
| plateau_cma | 99.796% | 0.9971 | 0.0120 | 0.0011 | 0.2926 | 0.7382 | 17 |
| plateau_ema | 99.772% | 0.9967 | 0.0123 | 0.0009 | 0.2789 | 0.7384 | 19 |
| noise005_raw | 92.581% | 0.9141 | 0.2158 | 0.0112 | 0.5184 | 0.8520 | 617 |
| noise005_cma | 97.403% | 0.9670 | 0.0805 | 0.0126 | 0.7156 | 0.8110 | 216 |
| avgpool_raw | 92.389% | 0.9155 | 0.2303 | 0.0081 | 0.3690 | 0.9039 | 633 |
| avgpool_cma | 97.271% | 0.9686 | 0.0857 | 0.0146 | 0.5499 | 0.8617 | 227 |

Clean macro-F1 selection: **plateau_cma**. Checkpoint: `artifacts/phase4_plateau_cma/best.pt`.

Variants named CMA/EMA change BN buffers only; their source gradient-run duration is inherited, not a second training run. CMA means cumulative batch averaging; EMA uses momentum .1. Unscheduled last-CMA is a post-hoc fixed-weight diagnostic, not selection of last epochs by default.

Training/evaluation ownership: coordinate optimiser, scheduler, augmentation, BN and metric changes with Zain. The first-pool architectural ablation belongs to Vivaan.

## Efficiency and reproducibility

The following table preserves the **original serial pass**. Its substantial
timing drift for identical V1 operations is not a BN speed-up. The subsequent
five-round interleaved benchmark gives seed-42 raw/CMA batch-1 medians
.954/.962 ms and batch-64 throughputs 2,642/2,610 images/s. Complete round
distributions are in `artifacts/phase4_interleaved_benchmark/timings.json`;
separately named interleaved columns are joined in the
[17-state final table](../artifacts/phase4_final_comparison/comparison.md).
The [second-seed check](phase4_seed_check.md) and
[overfitting diagnosis](phase4_overfitting_diagnosis.md) supersede any
interpretation of these clean development results as independent generalisation.

| Model | Epoch | Source training min | Batch-1 median ms | Batch-64 images/s | Inference MiB |
|---|---:|---:|---:|---:|---:|
| baseline | 5 | 24.40 | 0.416 | 8586.3 | 0.380 |
| plateau_raw | 22 | 33.86 | 1.753 | 1259.1 | 4.538 |
| v1_unaug | 4 | 6.89 | 1.565 | 986.2 | 4.538 |
| v1_aug_raw | 5 | 9.10 | 1.741 | 1114.9 | 4.538 |
| previous_best | 5 | 9.10 | 1.697 | 1205.6 | 4.538 |
| adamw_raw | 11 | 22.14 | 0.983 | 2603.0 | 4.538 |
| adamw_cma | 11 | 22.14 | 0.916 | 2611.7 | 4.538 |
| adamw_ema | 11 | 22.14 | 0.934 | 2606.8 | 4.538 |
| adamw_last_cma | 16 | 22.14 | 0.932 | 2604.0 | 4.538 |
| plateau_cma | 22 | 33.86 | 0.934 | 2649.5 | 4.538 |
| plateau_ema | 22 | 33.86 | 0.965 | 2641.9 | 4.538 |
| noise005_raw | 5 | 7.68 | 0.958 | 2680.2 | 4.538 |
| noise005_cma | 5 | 7.68 | 0.923 | 2685.4 | 4.538 |
| avgpool_raw | 5 | 8.38 | 0.952 | 2679.3 | 4.538 |
| avgpool_cma | 5 | 8.38 | 0.953 | 2682.4 | 4.538 |

Training duration is the measured gradient-run epoch time including epoch-end train/validation passes, excluding post-training BN refresh and the final evaluation suite. The original baseline was trained on CPU; V1/Phase 4 runs use Apple MPS, so training durations do not isolate architecture speed. Inference is timed serially with no active project training: forward only, synthetic tensors, 10 warm-ups and 30 synchronised repetitions at batch 1 and 64, medians and p95 in metrics.json. Loading, preprocessing, host transfers and UI overhead are excluded. Comparable inference exports exclude optimiser state; original checkpoint file bytes and SHA-256 are also recorded.

Full scalar results/configuration paths/checkpoint hashes: `artifacts/phase4_evaluation/summary.csv`. Every epoch: `epochs.csv`; class metrics: `per_class.csv`; class changes: `class_changes.csv`; BN buffer distributions: `bn_buffers.csv`; every condition’s per-class confusion/reliability and undefined flags: `metrics.json`. Undefined precision/recall/F1 contributes zero and remains in macro averages; empty reliability bins are null.

## Evaluation limits

Noise uses fixed CPU RNG seed 20261101, independent draws at each image, clipping to [0,1], and std .01/.03/.05/.08 on scaled RGB. Brightness factors .75/1.25, rotations ±15° (bilinear/reflection), blur 5×5 σ1, and 15%-per-edge grey masking are predefined. Masking removes leaf tissue as well as background. These perturbations do not establish field generalisation.

The dHash/pHash union flags 58 validation rows. Excluding them is a post-hoc sensitivity diagnostic only; it is never the headline score or checkpoint criterion. A verified leaf-independent split remains unavailable. Repeated use of the development validation partition can produce optimistic selection; a frozen model still needs an independently justified final evaluation. Global ECE is bin-dependent and cannot certify every disease probability or robustness condition.
