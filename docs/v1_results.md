# V1 evaluation and experimental conclusions

> **Independence audit update:** author metadata confirms that 6,074/8,317 historical validation images share a leaf identity with training. These scores are historical image-split results, not independent-leaf performance. See [the current handoff](INDEPENDENCE_HANDOFF.md). Full 39-class independence remains uncertified.

All results below were actually computed on the same 8,317 validation records. The original baseline, both training experiments and all checkpoints remain separate. The test partition was not evaluated. These are development results on a split with a demonstrated near-duplicate limitation, not an independent field benchmark.

## Primary comparison and costs

| Candidate | Accuracy | Macro-F1 | Macro precision | Macro recall | Noise macro-F1 | Blur macro-F1 | Parameters | Batch-1 median latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 78.77% | 0.7283 | 0.7492 | 0.7302 | 0.6245 | 0.5775 | 98,279 | 0.390 ms |
| v1 | 95.19% | 0.9338 | 0.9560 | 0.9281 | 0.2160 | 0.5258 | 1,183,239 | 1.000 ms |
| v1_aug | 90.51% | 0.9024 | 0.9099 | 0.9138 | 0.2488 | 0.8812 | 1,183,239 | 0.956 ms |
| v1_aug_bn_refreshed | 97.74% | 0.9709 | 0.9697 | 0.9728 | 0.5168 | 0.7901 | 1,183,239 | 0.951 ms |

Selection by clean validation macro-F1 chooses **v1_aug_bn_refreshed**. Within-run selection used higher macro-F1, lower loss, higher accuracy, then earlier epoch; no test score entered that decision. BN refresh is a separately saved, parameter-identical inference-statistics intervention, not another trained model or probability calibration.

Compared with the baseline, the selected variant has higher per-class F1 in **all 39 classes** on this partition. That is broader evidence than aggregate accuracy alone, but it is one seed and one provisional split. The first V1 changes depth, widths, BN, dropout and initialisation as a package; it cannot isolate their individual causal contributions.

## Previously weak diseases (recall)

| Disease | Support | Baseline | V1 | Augmented V1 | Augmented + BN refresh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple___Cedar_apple_rust | 41 | 19.51% | 97.56% | 100.00% | 100.00% |
| Grape___Black_rot | 177 | 40.68% | 94.35% | 100.00% | 99.44% |
| Tomato___Early_blight | 150 | 45.33% | 49.33% | 93.33% | 91.33% |

Cedar apple rust is 41/41 in the selected variant, not evidence of perfect population performance. Unaugmented V1 still missed 76/150 early-blight images: 45 were predicted late blight and 14 Septoria leaf spot. Augmentation plus BN refresh improves early-blight recall to 137/150; confusion analysis therefore supports a class-specific improvement, not just gains in frequent categories.

The unaugmented V1 improved class F1 in 38/39 classes, but Corn Cercospora/gray leaf spot fell from 0.5988 to 0.5607. After the selected augmentation/BN configuration, all class F1 values exceed baseline, yet Potato healthy remains difficult (recall 20/23, F1 0.8163), followed by Corn Cercospora recall 69/77 and Tomato Target Spot recall 190/211. These supports and remaining errors need attention in a repeated-seed study.

## False healthy predictions

| Candidate | Diseased images predicted healthy | Rate among 5,883 diseased images |
| --- | ---: | ---: |
| baseline | 179 | 3.043% |
| v1 | 47 | 0.799% |
| v1_aug | 58 | 0.986% |
| v1_aug_bn_refreshed | 10 | 0.170% |

The selected variant has ten remaining false-healthy predictions: four pepper bacterial spot, two tomato Septoria, two potato late blight, one tomato target spot and one tomato leaf mold. The three-way healthy/diseased/background confusion matrices are in the raw results; background predictions on true leaves count as errors. Auxiliary status accuracy must not substitute for disease/species classification.

## Probability reliability

| Candidate | CE loss | Top-3 | Top-5 | 15-bin ECE | Errors with max probability ≥0.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.7064 | 93.33% | 96.74% | 0.0438 | 57 |
| v1 | 0.1408 | 99.60% | 99.92% | 0.0049 | 60 |
| v1_aug | 0.2895 | 99.06% | 99.80% | 0.0232 | 179 |
| v1_aug_bn_refreshed | 0.0720 | 99.84% | 99.94% | 0.0145 | 11 |

The selected variant has lower ECE than baseline, but **higher ECE than unaugmented V1**, despite better classification. Low global ECE does not establish reliability for each disease, each probability bin or under shift. Some low-probability bins have few examples and high variance. The selected model still makes 11 incorrect predictions above 0.9 maximum softmax probability. No temperature scaling or independently held-out probability-calibration procedure was fitted. These are softmax probabilities with empirical validation reliability measurements, not guaranteed confidence.

Reliability diagrams and correct/incorrect probability distributions are saved for every variant. ECE uses 15 equal-width bins, weights by bin support and leaves empty bins null. Undefined class metrics contribute zero and are explicitly flagged rather than silently excluding classes.

## Robustness trade-offs (macro-F1)

| Perturbation | Baseline | V1 | Augmented | Augmented + BN refresh |
| --- | ---: | ---: | ---: | ---: |
| clean | 0.7283 | 0.9338 | 0.9024 | 0.9709 |
| brightness:0.75 | 0.2874 | 0.7793 | 0.8393 | 0.9075 |
| brightness:1.25 | 0.4848 | 0.8223 | 0.8380 | 0.9484 |
| rotation:-15 | 0.7159 | 0.9153 | 0.9267 | 0.9688 |
| rotation:15 | 0.7156 | 0.9167 | 0.9240 | 0.9691 |
| blur_sigma1 | 0.5775 | 0.5258 | 0.8812 | 0.7901 |
| noise_std0.05 | 0.6245 | 0.2160 | 0.2488 | 0.5168 |
| border15pct_gray | 0.1928 | 0.6810 | 0.4930 | 0.7151 |

The original V1 gains clean accuracy while deteriorating sharply under noise and slightly under blur in macro-F1. The separately trained augmentation policy improves blur robustness but has a lower clean score; raw augmented noise robustness also remains poor. Training-only BN refresh recovers clean performance and substantially improves the noise result relative to unaugmented V1, but **noise macro-F1 0.5168 is still below baseline 0.6245**. The raw augmented variant has better blur macro-F1 (0.8812) than the selected refreshed variant (0.7901). No candidate dominates every criterion.

The augmentation and buffer experiments were prompted by validation findings, so the stress conditions are development targets, not independent generalisation tests. Rotation/brightness/noise/blur severity and deterministic seed are documented in `v1_system.md`. Border masking removes about 51% of pixels, including possible leaf tissue, and is not isolated evidence of background dependence. Field robustness remains untested.

## Split limitation and sensitivity

A grayscale dHash screen found 60 Hamming-distance≤2 train/validation pairs involving 43 validation rows; no lookup queries exceeded the candidate cap. One inspected pair clearly shows the same scooter scene with minor differences across splits. No leaf-independent claim is made. Excluding all 43 flagged validation rows gives:

| Candidate | All-row macro-F1 | Excluding hash flags |
| --- | ---: | ---: |
| baseline | 0.7283 | 0.7278 |
| v1 | 0.9338 | 0.9337 |
| v1_aug | 0.9024 | 0.9022 |
| v1_aug_bn_refreshed | 0.9709 | 0.9709 |

The small changes indicate that these particular flags do not explain the measured gains. They **do not** certify the remaining records: coarse hashes can miss related leaves or flag unrelated silhouettes. The comparison preserves the original split; a future grouped split requires retraining both reference and candidates rather than silently changing only V1 validation.

## Efficiency and training budget

Benchmarks ran on Apple M4 Pro using PyTorch MPS, 128×128 FP32 inputs, eval/inference mode, ten warm-ups and thirty synchronised repetitions. Timings exclude input decoding, device transfer and UI overhead. Median and p95, batch-1 and batch-64 throughput are retained in JSON. Different benchmark sessions show timing variability; these are device-specific forward costs, not deployment service latency.

| Candidate | Comparable inference export size | Median batch-64 latency | Batch-64 throughput |
| --- | ---: | ---: | ---: |
| baseline | 0.380 MiB | 7.79 ms | 8216 images/s |
| v1 | 4.538 MiB | 24.02 ms | 2665 images/s |
| v1_aug | 4.538 MiB | 26.77 ms | 2391 images/s |
| v1_aug_bn_refreshed | 4.539 MiB | 24.57 ms | 2605 images/s |

Recorded training/evaluation durations: baseline 1463.7 s on CPU; unaugmented V1 413.6 s and augmented V1 546.0 s on GPU. These hardware differences prevent attributing training-time speedup to architecture. Extra BN-refresh runtime was not instrumented; it involved 607 training-only forward batches and zero optimiser updates.

V1 has 1,183,239 parameters (4.514 MiB raw FP32 weights), versus 98,279 (0.375 MiB). At 128, conv/linear MACs are 844,637,952 versus 165,155,712. The extra capacity is supported by broad class-metric gains on this partition, but noise fragility, compute/storage growth, one-seed evidence and split limitations prevent a universal superiority or deployment claim. Original checkpoint sizes differ in content: baseline includes optimiser state; the table uses same-format inference exports.

## What remains

Priorities are a leakage-audited grouped split, repeated-seed matched-sampler comparisons, targeted noise-robustness experiments at predeclared held-out severities, class-specific false-healthy review and independent field data. Keep the test set reserved during those choices. ClearML/remote tracking and the Gradio/deployment layer are not connected by this local research implementation. Further BN refresh policies must remain training-only and be saved separately.

The complete arrays, per-class CSV, confusion matrices, learning curves, reliability and confidence plots are in `artifacts/cnn_v1_comparison/`. Architecture derivations and exact shape tables are in `v1_architecture.md`. Runnable pipeline and resume commands are in `v1_system.md`.
