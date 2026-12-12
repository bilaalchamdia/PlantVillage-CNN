# Controlled architecture comparisons

Vivaan owns architecture choices. Agree the run protocol with Zain, data
contracts with Farhan, logging with Dzak, and test integration with Zoran.
These configurations were originally proposed as hypotheses. The first measured
development comparison of B0 and the combined two-convolution/BN/dropout
candidate is documented in [the performance diagnosis](performance_diagnosis.md).
The individual feature ablations below have not yet been completed.
The budgets below use 38 outputs, matching the class folders in the supplied archive. Farhan will establish the authoritative mapping and image variant before training.

## First comparisons

```python
from dataclasses import replace
from plant_disease_cnn import CNNConfig, PlantDiseaseCNN

b0 = CNNConfig(num_classes=38)
candidates = {
    "B0_baseline": b0,
    "B1_batch_norm": replace(b0, batch_norm=True),
    "B2_head_dropout": replace(b0, dropout=0.2),
    "C2_two_convolutions": replace(b0, convs_per_block=2),
}
model = PlantDiseaseCNN(candidates["B1_batch_norm"])
```

Train B0 first. Then B1 isolates the practical `Conv+BN` design (BN plus removal
of redundant convolution bias), while B2 isolates head dropout. Neither name
claims improvement. Keep comparisons at 128×128 initially. Only combine BN and
dropout after the individual comparisons support it; a later factorial study
can check interactions. This keeps the first round small and interpretable.
If learning curves justify more feature extraction, compare C2 directly with
B0. Only then test C2 with BN or dropout to measure their incremental effects.

## Shapes and parameter budgets for each candidate

Every row lists outputs after successive blocks, then the pooled feature
vector and classification head. Inside each block the convolution and
activation preserve spatial size; the final max pool halves it. BN and dropout
also preserve shape. Each row changes only the listed setting from B0.
Counts were computed from constructed models using
`sum(p.numel() for p in model.parameters() if p.requires_grad)`.

| Candidate | Change | Block outputs at 128 | Block outputs at 256 | GAP vector → head | Parameters |
| --- | --- | --- | --- | --- | ---: |
| B0 | Defaults | `32×64² → 64×32² → 128×16²` | `32×128² → 64×64² → 128×32²` | `128 → 38` | 98,150 |
| B1 | BN on, conv bias off | Same as B0 | Same as B0 | `128 → 38` | 98,374 |
| B2 | Head dropout 0.2 | Same as B0 | Same as B0 | `128 → 38` | 98,150 |
| C2 | Two convolutions per block | Same as B0 | Same as B0 | `128 → 38` | 291,910 |
| D4 | Channels `(32,64,128,256)` | B0 blocks then `256×8²` | B0 blocks then `256×16²` | `256 → 38` | 398,182 |
| H64 | Hidden head width 64 | Same as B0 | Same as B0 | `128 → 64 → 38` | 103,974 |
| A1 | GELU | Same as B0 | Same as B0 | `128 → 38` | 98,150 |
| K5 | Shared 5×5 kernel, pad 2 | Same as B0 | Same as B0 | `128 → 38` | 263,526 |

The batch axis is omitted in this compact table. D4/H64/A1/K5 are optional later
comparisons already expressible by configuration, not a required sweep. The
fourth convolution adds 295,168 parameters and expands local receptive field;
H64 adds a nonlinear head at a cost of 5,824 net parameters. Larger kernels
expand context while increasing convolution cost. Use the same source class
and save every resolved configuration, including defaults.

The combined `CNNConfig(convs_per_block=2, batch_norm=True, dropout=0.2)`
candidate has **292,358 parameters** and the same block shapes as C2.
This combines changes, so compare it against C2+BN (also 292,358 parameters)
to isolate dropout, and against C2 without dropout to isolate BN. It is not
the new default or a claim of higher accuracy.

## Run protocol and interpretation

Keep split membership, preprocessing/augmentation, input size, class order,
optimiser settings, batch size, training budget, early-stopping rule and
evaluation procedure fixed within a comparison. Use matched seeds across
variants and repeat promising comparisons over several seeds if compute allows.
A seed alone does not guarantee cross-device or cross-version reproducibility.

Log the full model config, trainable parameter count, dataset/split revision,
source revision, seed, resolution and training settings. Ask Zain to report
validation loss, accuracy, macro-F1, per-class behaviour, training/validation
curves and relevant latency/memory measurements. Do not infer runtime from
parameter count alone. Select metrics and the comparison rule before inspecting
candidate results; discuss uncertainty across runs rather than presenting one
seed as definitive.

Use validation results for architecture selection. Keep the held-out test set
out of iterative choices, and ask Zain to evaluate the selected model using
the agreed final procedure. Coordinate with Farhan to check class balance and
related/duplicate-image leakage across the proposed split. No split or label
mapping is created by this component.

An improvement in validation metrics is evidence for this data and protocol,
not evidence of field robustness. First select a credible architecture at
128×128, then treat 256×256 as a separate resolution comparison with its
increased compute budget recorded. Leave pooling alternatives, Dropout2d and
residual connections for a specific failure or hypothesis; they are not
implemented in this baseline.
