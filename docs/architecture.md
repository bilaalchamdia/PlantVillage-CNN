# Architecture reasoning for Vivaan

## Official coursework baseline (39 classes)

Directive 02 restores the official dataset requirement. Use
`PlantDiseaseCNN(COURSEWORK_BASELINE_CONFIG)`, with its verified metadata order
from `coursework.py`. This is a new initialisation, not a relabelled prototype.
The three blocks below are unchanged: 896 + 18,496 + 73,856 = 93,248 feature
parameters. GAP still gives `[B,128]`; the official head is
`Linear(128,39)` with `128×39+39=5,031` parameters, for **98,279 total**.
At 128 input, pooled shapes are `[B,32,64,64]`, `[B,64,32,32]`,
`[B,128,16,16]`; at 256, spatial sizes double. GAP yields `[B,128,1,1]`,
flattening gives `[B,128]`, and the head outputs `[B,39]` raw logits.
ReLU and pooling introduce no additional parameters. No advanced architecture
has been added as part of the correctness recovery.

The sections below preserve the **38-class prototype** shapes and parameter
budgets used in the historical experiments. Their results must not be presented
as official 39-class results.

## Baseline B0

The baseline uses 38 outputs, matching the 38 class folders in each variant of Vivaan's supplied ZIP archive. Farhan will define the authoritative class-to-index mapping.

Start with three convolutions so the first experiments are interpretable and
cheap enough to repeat. Each block has one spatial convolution and one pooling
operation. All weights start from PyTorch's default random initialisation;
there is no pretrained backbone. Set seeds in experiment setup, not inside the
model constructor, so model construction does not reset a teammate's RNG.

Batch dimension is `B`. Both resolutions below use the **same architecture and
parameter count**. ReLU, pooling and default dropout (`p=0`) have no parameters.

| Layer | Output for 128×128 | Output for 256×256 | Trainable parameters |
| --- | --- | --- | ---: |
| Input | `[B,3,128,128]` | `[B,3,256,256]` | 0 |
| Conv 3→32, 3×3, stride 1, pad 1 | `[B,32,128,128]` | `[B,32,256,256]` | 896 |
| ReLU | `[B,32,128,128]` | `[B,32,256,256]` | 0 |
| MaxPool 2×2, stride 2 | `[B,32,64,64]` | `[B,32,128,128]` | 0 |
| Conv 32→64, 3×3, stride 1, pad 1 | `[B,64,64,64]` | `[B,64,128,128]` | 18,496 |
| ReLU | `[B,64,64,64]` | `[B,64,128,128]` | 0 |
| MaxPool 2×2, stride 2 | `[B,64,32,32]` | `[B,64,64,64]` | 0 |
| Conv 64→128, 3×3, stride 1, pad 1 | `[B,128,32,32]` | `[B,128,64,64]` | 73,856 |
| ReLU | `[B,128,32,32]` | `[B,128,64,64]` | 0 |
| MaxPool 2×2, stride 2 | `[B,128,16,16]` | `[B,128,32,32]` | 0 |
| Adaptive average pool to 1×1 | `[B,128,1,1]` | `[B,128,1,1]` | 0 |
| Flatten spatial singleton axes | `[B,128]` | `[B,128]` | 0 |
| Dropout p=0 | `[B,128]` | `[B,128]` | 0 |
| Linear 128→38 | `[B,38]` | `[B,38]` | 4,902 |
| **Total** | | | **98,150** |

## Convolution and dimensions

A filter spans every input channel and slides over spatial positions. For each
output channel it learns a different weighted local response, shared across
locations. In PyTorch the operation is cross-correlation (the kernel is not
flipped). With channel `o` and spatial position `(i,j)`, for stride 1:

\[
y_{b,o,i,j}=b_o+\sum_c\sum_u\sum_v W_{o,c,u,v}\,
x_{b,c,i+u-p,j+v-p}.
\]

The general dimension rule is

\[
H_{out}=\left\lfloor\frac{H_{in}+2p-d(k-1)-1}{s}+1\right\rfloor.
\]

Apply the same rule to width. Here `d=1`, `s=1`, and `p=(k-1)/2` for an odd
kernel, so convolution preserves height and width. Increasing stride reduces
resolution; insufficient padding shrinks maps. See the
[Conv2d definition and dimension rules](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Conv2d.html).

For the first convolution the learned weight shape is `[32,3,3,3]`, and its
parameter count is `32×3×3×3 + 32 = 896`. The general count for our ordinary
(non-grouped) convolution is `C_out×C_in×k² + C_out` when bias is enabled.

## Nonlinearity, pooling and channels

ReLU is `max(0,x)`: it preserves shape and enables nonlinear feature
combinations at low cost. Its derivative is zero on negative inputs, so some
features can become inactive. GELU is an available later comparison; it is not
assumed to improve this dataset.

Max pooling takes a maximum from each 2×2 window. With stride 2 and no padding,
`H_out=floor(H_in/2)`. It retains strong local responses while reducing storage
and spatial detail. It can discard small lesions, so resolution and the number
of pooling stages deserve validation rather than automatic escalation.

Doubling channels after pooling gives later blocks more feature types as their
spatial grids shrink. Halving both sides while doubling channels halves the
number of stored feature values relative to keeping that earlier grid. This is
a useful capacity/compute heuristic, not a theorem that more channels improve
classification. Later filters combine earlier learned features; no individual
channel is guaranteed to represent a named disease or texture.

## Global pooling and the head

For each final channel, compute

\[
g_{b,c}=\frac{1}{H'W'}\sum_{i,j}F_{b,c,i,j}.
\]

`AdaptiveAvgPool2d((1,1))` fixes only the output spatial size. It yields
`[B,128,1,1]` for either input resolution, then flattening gives `[B,128]`.
[PyTorch adaptive average pooling](https://docs.pytorch.org/docs/2.11/generated/torch.nn.AdaptiveAvgPool2d.html).

The head computes `z = g Wᵀ + b`, with `W` shaped `[38,128]`. Thus
`128×38+38=4,902` parameters produce 38 unrestricted scores. For a class-index
target `t`, cross-entropy is `-z_t + log(sum_j exp(z_j))`; PyTorch handles the
stable log-softmax internally. Use raw logits during training and softmax only
when probabilities are needed at inference.
[PyTorch cross-entropy](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html).

Our own parameter calculation illustrates why GAP is useful: flattening the
128×16×16 feature tensor directly into a 38-class head would require
`32,768×38+38 = 1,245,222` head parameters. At 256×256 it would require
4,980,774 and a different head shape. GAP keeps 4,902 in both cases, at the cost
of discarding explicit spatial layout and potentially diluting small signals.
Changing image size is supported, but predictions are not guaranteed to be
invariant to scale or position.

## Batch normalisation and dropout candidates

The batch-normalised candidate changes each block to
`Conv(bias=False) → BatchNorm2d → ReLU → MaxPool`. Its transformation per channel
is `γ(x-μ)/sqrt(variance+ε)+β`. Training uses statistics over batch and spatial
axes and updates running estimates; evaluation uses those estimates. We retain
PyTorch defaults, including `eps=1e-5`, `momentum=0.1`, affine parameters and
tracked statistics. It may improve optimisation; benefits must be measured.
The convolution bias is redundant with the learned normalisation offset in
this construction, so it is disabled. Each BN has `2C` learned parameters;
running statistics are buffers, not trainable parameters. This changes the
baseline total by `32+64+128=224` to **98,374**, with identical tensor shapes.
[BatchNorm2d behaviour](https://docs.pytorch.org/docs/2.11/generated/torch.nn.BatchNorm2d.html).

Head dropout masks each feature independently during training with probability
`p` and scales retained features by `1/(1-p)`. In evaluation it is the identity.
It adds no parameters and may reduce overfitting; it can also impair an already
underfitting model. Here it acts immediately before the final linear layer.
With a hidden head, it follows the hidden activation. It never masks logits.
[Dropout behaviour](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Dropout.html).

The default model has neither BN nor active dropout, so its train/eval numerical
outputs agree for identical inputs. `eval()` selects layer behaviour;
`inference_mode()` or `no_grad()` separately disables gradient recording.

## Capacity, cost and limitations

Parameter count measures learned coefficients, not runtime or accuracy.
Ordinary convolution needs approximately `H_out×W_out×C_out×C_in×k²`
multiply-accumulate operations (MACs) per image, excluding bias, activation,
pooling and memory costs. For B0 the three convolutions and linear head total
**165,155,584 MACs at 128** and **660,607,744 MACs at 256**, calculated from their
shapes, not measured timing. A MAC is often counted as two FLOPs. Doubling both
input dimensions roughly quadruples spatial computation and activation memory
without changing parameter count. Backpropagation and optimiser state add costs.

For this particular convolution/pooling sequence, the final feature cell has a
theoretical 22×22 input receptive field (away from padded boundaries): starting
with receptive field `r=1` and jump `j=1`, each layer gives
`r_new=r+(k-1)j` and `j_new=j×stride`. The sequence of receptive fields is
`3,4,8,10,18,22`. GAP aggregates all cells, but a linear head cannot explicitly
model arbitrary spatial relationships between distant patches. This is an
intentional baseline limitation. At 256 the same local field covers a smaller
fraction of a leaf; more pixels alone may not improve performance.

If learning curves show underfitting, test a fourth block or, later, a second
convolution per block to expand local context. If a clear training/validation
gap appears, test dropout or capacity reduction. Residual connections are not
needed merely to make a three-convolution baseline work; revisit them only
when a deeper experiment establishes an optimisation problem.

## Two-convolution candidate C2

`CNNConfig(convs_per_block=2)` repeats `Conv → ReLU` twice before each pool.
The first convolution maps the incoming width to the block width; the second
maps that width to itself. Padding preserves spatial dimensions in both.
With BN enabled, each convolution is followed by its own BN and activation.
This extracts additional features before discarding spatial detail through
pooling, at the cost of additional computation and capacity.

The table lists convolution outputs before pooling; activations and optional
BN preserve each listed shape. The batch axis is omitted for readability.

| Operation | Shape at 128 | Shape at 256 | Parameters without BN | Parameters with BN |
| --- | --- | --- | ---: | ---: |
| Block 1 conv 3→32, activation | `32×128×128` | `32×256×256` | 896 | 928 |
| Block 1 conv 32→32, activation | `32×128×128` | `32×256×256` | 9,248 | 9,280 |
| Pool 1 | `32×64×64` | `32×128×128` | 0 | 0 |
| Block 2 conv 32→64, activation | `64×64×64` | `64×128×128` | 18,496 | 18,560 |
| Block 2 conv 64→64, activation | `64×64×64` | `64×128×128` | 36,928 | 36,992 |
| Pool 2 | `64×32×32` | `64×64×64` | 0 | 0 |
| Block 3 conv 64→128, activation | `128×32×32` | `128×64×64` | 73,856 | 73,984 |
| Block 3 conv 128→128, activation | `128×32×32` | `128×64×64` | 147,584 | 147,712 |
| Pool 3 | `128×16×16` | `128×32×32` | 0 | 0 |
| GAP → flatten → optional dropout | `128` | `128` | 0 | 0 |
| Linear head | `38` | `38` | 4,902 | 4,902 |
| **Total** | | | **291,910** | **292,358** |

The BN column includes convolution weights (without bias) plus BN's learned
scale and offset. Running statistics are excluded from trainable counts.
Head dropout can be enabled independently and does not alter these totals.

For example, block 2's added convolution costs `64×64×3×3+64=36,928`
parameters. Across all blocks, the three additional convolutions add 193,760
parameters to B0. The receptive-field sequence becomes
`3,5,6,10,14,16,24,32,36`, using the same recurrence as above. Thus each final
feature cell covers a theoretical 36×36 region, while the number of pooling
stages and minimum supported image dimensions remain unchanged.

The new setting is stored in `config.to_dict()` and reconstructed by
`CNNConfig.from_dict()`. An older configuration missing it defaults to one
convolution per block. Loading a baseline checkpoint into C2 is not a valid
continuation: C2 has additional learned layers. Use the saved architecture
configuration for checkpoint restoration and initialise comparisons separately.

## Questions to practise defending

1. Derive the second convolution's 18,496 parameters and its output dimensions.
2. Why can the 128-trained checkpoint accept 256 inputs, and why might its
   accuracy still change?
3. What does GAP remove, and how could that hurt tiny or spatially arranged lesions?
4. Why do `eval()` and `inference_mode()` solve different problems?
5. Why would adding dropout to an underfitting baseline be a poor first response?
6. How would you distinguish a genuine BN improvement from a changed split or seed?

The tests validate architecture mechanics only. Whether this model is an
effective plant disease classifier remains an experimental question.
