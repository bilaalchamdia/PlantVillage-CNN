# PlantDiseaseCNNV1 architecture

Configuration safety update: `PlantDiseaseCNNV1(CNNConfig())` is rejected because
the generic configuration describes a three-stage, one-convolution model.
Use `PlantDiseaseCNNV1()` or the complete `V1_CONFIG`. Four-stage/two-convolution
width/BN/dropout variations remain configurable; deliberate stage-count or
convolution-count ablations require `allow_custom_architecture=True` and are
recorded in checkpoints. Saved valid V1 checkpoints keep identical state keys.

## Backpropagation and optimisation

For one example, `L = -z_y + log(sum_j exp(z_j))` and
`dL/dz_j = softmax(z)_j - 1[j=y]`. A batch mean divides this by batch size.
The affine head `z=Wg+b` therefore has `dL/dW = (dL/dz) g^T`,
`dL/db=dL/dz` and `dL/dg=W^T(dL/dz)`. Softmax belongs to this loss derivative,
not to the model's forward output. An extra model softmax would change the
objective/gradients and is absent.

GAP sends each channel's incoming gradient equally to all `H*W` positions,
scaled by `1/(H*W)`. Dropout multiplies the gradient by the same training mask
divided by `1-p`; evaluation has no mask. ReLU passes gradients where its input
is positive and blocks them where negative (PyTorch uses zero at zero).
Max pooling routes the incoming gradient to the selected maximum in each
window. Consequently not every activation receives a nonzero gradient in a
given batch; this is different from a parameter having no gradient tensor.

For convolution weights, `dL/dK[o,c,u,v]` sums the product of output gradient
and corresponding input patch values over the batch and spatial positions.
Input gradients accumulate contributions from all filters/windows that used
that input. Shared kernels therefore learn from many locations rather than
allocating independent weights per pixel.

For a BN channel with `m=B*H*W` training values, `xhat=(x-mu)/sqrt(var+eps)`.
If `delta=dL/dy`, then `dL/dbeta=sum(delta)`,
`dL/dgamma=sum(delta*xhat)`, and
`dL/dx = gamma/sqrt(var+eps) * (delta - mean(delta) - xhat*mean(delta*xhat))`.
This shows why training gradients couple examples/spatial locations through
batch statistics. Running mean/variance and batch counters are buffers, not
optimised parameters; their EMA updates are state changes. Evaluation uses
these fixed buffers. Training-only BN refresh changes those statistics without
changing learned kernels, gamma/beta or classifier weights.

Adam maintains `m_t=beta1*m_(t-1)+(1-beta1)*grad` and
`v_t=beta2*v_(t-1)+(1-beta2)*grad^2`, applies bias correction, then updates
`theta -= lr*mhat/(sqrt(vhat)+eps)`. AdamW separately applies parameter decay
`theta *= (1-lr*weight_decay)` rather than coupling L2 decay into Adam's gradient
moments. Historical five-epoch runs used Adam with zero weight decay. Phase 4
has executed the explicit AdamW-25 profile; see `phase4.md` and its recorded
reports. Changing optimiser/decay and duration together is a configuration
experiment, not an isolated proof that AdamW is superior. The matched scheduler
control keeps AdamW/decay fixed and changes the learning-rate policy alone.

There are eight convolutional layers in series, with no residual shortcuts.
ReLU saturation, max-pool routing and products of layer Jacobians can restrict
gradient flow. Kaiming initialisation and BN help control scales, but do not
guarantee perfect optimisation. Actual forward/backward, finite-gradient,
train/eval and CPU deterministic-resume checks provide implementation evidence;
they do not establish that the architecture is optimal.

The V1 model reuses the tested CNN builder and remains a custom `nn.Module`; no pretrained weights, residual blocks or attention are used. Four stages each use two padded 3×3 convolutions with BN and ReLU, then 2×2 max pooling. The head is GAP, dropout 0.2 and Linear(256,39). Configurable widths, convolution count, BN, activation and dropout are inherited through `CNNConfig`.

## Measured module shapes (batch 1, 128×128)

| Layer | Input shape | Output shape | Trainable parameters |
| --- | --- | --- | ---: |
| features.0.0 (Conv2d) | `[1, 3, 128, 128]` | `[1, 32, 128, 128]` | 864 |
| features.0.1 (BatchNorm2d) | `[1, 32, 128, 128]` | `[1, 32, 128, 128]` | 64 |
| features.0.2 (ReLU) | `[1, 32, 128, 128]` | `[1, 32, 128, 128]` | 0 |
| features.0.3 (Conv2d) | `[1, 32, 128, 128]` | `[1, 32, 128, 128]` | 9,216 |
| features.0.4 (BatchNorm2d) | `[1, 32, 128, 128]` | `[1, 32, 128, 128]` | 64 |
| features.0.5 (ReLU) | `[1, 32, 128, 128]` | `[1, 32, 128, 128]` | 0 |
| features.0.6 (MaxPool2d) | `[1, 32, 128, 128]` | `[1, 32, 64, 64]` | 0 |
| features.1.0 (Conv2d) | `[1, 32, 64, 64]` | `[1, 64, 64, 64]` | 18,432 |
| features.1.1 (BatchNorm2d) | `[1, 64, 64, 64]` | `[1, 64, 64, 64]` | 128 |
| features.1.2 (ReLU) | `[1, 64, 64, 64]` | `[1, 64, 64, 64]` | 0 |
| features.1.3 (Conv2d) | `[1, 64, 64, 64]` | `[1, 64, 64, 64]` | 36,864 |
| features.1.4 (BatchNorm2d) | `[1, 64, 64, 64]` | `[1, 64, 64, 64]` | 128 |
| features.1.5 (ReLU) | `[1, 64, 64, 64]` | `[1, 64, 64, 64]` | 0 |
| features.1.6 (MaxPool2d) | `[1, 64, 64, 64]` | `[1, 64, 32, 32]` | 0 |
| features.2.0 (Conv2d) | `[1, 64, 32, 32]` | `[1, 128, 32, 32]` | 73,728 |
| features.2.1 (BatchNorm2d) | `[1, 128, 32, 32]` | `[1, 128, 32, 32]` | 256 |
| features.2.2 (ReLU) | `[1, 128, 32, 32]` | `[1, 128, 32, 32]` | 0 |
| features.2.3 (Conv2d) | `[1, 128, 32, 32]` | `[1, 128, 32, 32]` | 147,456 |
| features.2.4 (BatchNorm2d) | `[1, 128, 32, 32]` | `[1, 128, 32, 32]` | 256 |
| features.2.5 (ReLU) | `[1, 128, 32, 32]` | `[1, 128, 32, 32]` | 0 |
| features.2.6 (MaxPool2d) | `[1, 128, 32, 32]` | `[1, 128, 16, 16]` | 0 |
| features.3.0 (Conv2d) | `[1, 128, 16, 16]` | `[1, 256, 16, 16]` | 294,912 |
| features.3.1 (BatchNorm2d) | `[1, 256, 16, 16]` | `[1, 256, 16, 16]` | 512 |
| features.3.2 (ReLU) | `[1, 256, 16, 16]` | `[1, 256, 16, 16]` | 0 |
| features.3.3 (Conv2d) | `[1, 256, 16, 16]` | `[1, 256, 16, 16]` | 589,824 |
| features.3.4 (BatchNorm2d) | `[1, 256, 16, 16]` | `[1, 256, 16, 16]` | 512 |
| features.3.5 (ReLU) | `[1, 256, 16, 16]` | `[1, 256, 16, 16]` | 0 |
| features.3.6 (MaxPool2d) | `[1, 256, 16, 16]` | `[1, 256, 8, 8]` | 0 |
| global_pool (AdaptiveAvgPool2d) | `[1, 256, 8, 8]` | `[1, 256, 1, 1]` | 0 |
| flatten (functional) | `[1, 256, 1, 1]` | `[1, 256]` | 0 |
| classifier.0 (Dropout) | `[1, 256]` | `[1, 256]` | 0 |
| classifier.1 (Linear) | `[1, 256]` | `[1, 39]` | 10,023 |

The flatten between GAP and dropout has no parameters and maps `[B,256,1,1]` to `[B,256]`. At 256×256 input, pooled stage sizes are 128, 64, 32 and 16; GAP and the 39-logit head are unchanged. Layer-by-layer 256 shapes are also exported in `artifacts/cnn_v1_analysis/v1_256_layers.csv`.

## Mathematics and rationale

A convolution computes `y[b,o,i,j] = bias[o] + sum(c,u,v) W[o,c,u,v] x[b,c,i+u-p,j+v-p]`. The weights span every input channel and are shared spatially. With kernel 3, stride 1, dilation 1 and padding 1, `Hout=floor((Hin+2p-d(k-1)-1)/s+1)=Hin`. Every pair therefore extracts local features before pooling discards detail. Two 3×3 layers provide additional nonlinear composition at each stage.

A 2×2 stride-2 max pool halves each spatial dimension. Doubling channels after pooling expands feature diversity while shrinking the spatial grid. The final local receptive field is 76×76 (recurrence `r_new=r+(k-1)j`, `j_new=j*stride`), versus 22×22 in the original three-convolution baseline. This increases available context, but adds compute and does not guarantee disease semantics in any particular channel.

BN computes `gamma*(x-mean)/sqrt(var+eps)+beta` per channel. Training uses batch/spatial statistics and tracks running statistics; evaluation uses the buffers. Convolution biases are disabled because BN provides an offset. Defaults are epsilon 1e-5 and momentum 0.1. Earlier inference-statistics failures justify monitoring both train/eval curves rather than assuming BN always helps.

ReLU supplies nonlinearity. Kaiming-normal fan-in convolution initialisation accounts for its rectification; BN starts with scale 1 and offset 0. The final linear layer uses Xavier-uniform weights and zero bias. Seeds are set in experiment setup, not the constructor. This initialisation differs from the historical baseline defaults and is part of the V1 configuration package, not an isolated depth experiment.

GAP averages each feature channel over all locations, producing `[B,256]` without a large flattened head. Dropout masks this vector only during training with probability 0.2 and scales survivors by 1/0.8; evaluation is the identity. The linear head computes `z=gW^T+b`, with W shaped `[39,256]`, producing raw logits. Cross-entropy consumes these logits directly; softmax is applied only for probability analysis/inference. GAP trades explicit spatial layout for compactness, so small lesions can still be diluted.

## Parameter and compute budget

| Model | Trainable parameters | FP32 parameter storage | Conv/linear MACs at 128 | Conv/linear MACs at 256 |
| --- | ---: | ---: | ---: | ---: |
| baseline | 98,279 | 0.375 MiB | 165,155,712 | 660,607,872 |
| v1 | 1,183,239 | 4.514 MiB | 844,637,952 | 3,378,521,856 |

MACs are theoretical batch-1 operation counts computed from actual hooked shapes: conv `Hout*Wout*Cout*(Cin/groups)*Kh*Kw`, linear `in_features*out_features`. BN, activation, pooling, memory traffic and training backward costs are excluded. One MAC is often counted as two FLOPs. Raw parameter bytes exclude BN buffers and checkpoint metadata/optimizer state. Full checkpoint file sizes and measured latency are reported separately on the same device for both models.

V1 has approximately 12 times the baseline parameter count, so any gain must be assessed against per-class performance, calibration, robustness and measured speed. No claim that this depth is optimal follows from one configuration comparison.
