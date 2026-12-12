# First real-image training check

This records the initial 76-image check. The subsequent investigation of its
low scores and the larger validation experiment are documented in
[the performance diagnosis](performance_diagnosis.md).

On 1 November 2026, Vivaan asked to use the supplied dataset before the team's
data and training pipelines were available. The standalone
`scripts/real_data_sanity.py` now decodes images directly from
`/path/to/archive.zip` and trains on a small sample.
The source archive is read only and the full dataset is not extracted.

## Executed configuration

- Source folder: `plantvillage dataset/color/`, containing 54,305 image entries
  across 38 class folders.
- Sampling: two images per class, 76 images total, seed 42. Exact filenames and
  ZIP CRC values are saved in the report; image contents were decoded by Pillow.
- Labels: sorted actual folder names, with the mapping saved in the checkpoint.
- Input: RGB, 128×128 bilinear resize, float values divided by 255. No additional
  normalisation or augmentation.
- Model: channels 32/64/128, two convolutions per block, BN, ReLU, GAP, head
  dropout 0.2 and 38 logits; 292,358 trainable parameters.
- Optimisation: Adam, learning rate 0.001, batch size 8, three epochs and 30
  updates. The final batch in each epoch has four images.
- Environment: CPU, two threads, Python 3.12.3, PyTorch 2.11.0, Pillow 13.0.0.

## Observed results

| Stage | Training-mode mean loss during updates | Same training sample: eval-mode loss | Same training sample: eval-mode accuracy |
| --- | ---: | ---: | ---: |
| Before training | — | 3.6393 | 2.63% |
| Epoch 1 | 3.7534 | 3.6698 | 2.63% |
| Epoch 2 | 3.3678 | 3.6898 | 5.26% |
| Epoch 3 | 3.2388 | 3.6772 | 6.58% |

These numbers were measured, not estimated. The training-mode loss falls,
while the final eval-mode loss is worse than its initial value. Training and
evaluation use different BN/dropout behaviour, and training-mode loss is
collected while weights are changing. These quantities are not interchangeable.
This run establishes data flow and executable optimisation, not convergence or
useful classifier quality. All metrics come from the same small balanced
training sample; there is **no held-out performance measurement**.

Every optimisation step had finite loss and finite gradients for every trainable
parameter. Reloaded checkpoint predictions exactly matched the in-memory model
on real images. A separate forward pass decoded source images at 256×256 and
produced finite logits with the correct output shape.

## Artifacts and next work

- [Machine-readable report](../artifacts/real_data_sanity/report.json): full model
  configuration, preprocessing, source counts, selected files, seeds and metrics.
- [Sanity checkpoint](../artifacts/real_data_sanity/sanity_checkpoint.pt): model
  state, architecture config, class names/mapping and preprocessing. This is an
  early training artifact, not a trained deployment model or training-resume
  checkpoint (optimiser state is not included).

Generated artifacts stay local and are ignored by Git. Rerun instructions are
in the README. The next substantial training stage needs an agreed split with
related-image leakage checks, representative class distributions, a validation
protocol and sufficient training budget. The script intentionally loads only a
small sample into memory; a full data pipeline should stream batches instead.
