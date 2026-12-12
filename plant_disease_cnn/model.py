"""A small, configurable CNN; data preparation and training live elsewhere."""

from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class CNNConfig:
    """Architecture settings that can be logged and saved with model weights.

    Each channels entry creates a block with convs_per_block convolutions and
    one final pooling operation. kernel_size is
    shared across blocks; odd kernels preserve spatial size with symmetric
    padding. dropout acts on the classifier's input to its final linear layer.
    head_hidden_dim=None selects a single linear classification head.
    first_pool='avg' changes only the earliest pooling operation for controlled
    smoothing studies; subsequent stages keep max pooling.
    The default class count matches the official 39-class dataset. Historical
    Kaggle prototypes must explicitly request num_classes=38.
    """

    num_classes: int = 39
    channels: tuple[int, ...] = (32, 64, 128)
    kernel_size: int = 3
    batch_norm: bool = False
    activation: Literal["relu", "gelu"] = "relu"
    dropout: float = 0.0
    head_hidden_dim: int | None = None
    convs_per_block: int = 1
    first_pool: Literal["max", "avg"] = "max"

    def __post_init__(self) -> None:
        if type(self.num_classes) is not int or self.num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if not isinstance(self.channels, tuple) or not self.channels:
            raise ValueError("channels must be a non-empty tuple of positive integers")
        if any(type(width) is not int or width < 1 for width in self.channels):
            raise ValueError("channels must contain only positive integers")
        if type(self.convs_per_block) is not int or self.convs_per_block < 1:
            raise ValueError("convs_per_block must be a positive integer")
        if type(self.kernel_size) is not int or self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if type(self.batch_norm) is not bool:
            raise ValueError("batch_norm must be a boolean")
        if self.first_pool not in ("max", "avg"):
            raise ValueError("first_pool must be 'max' or 'avg'")
        if self.activation not in ("relu", "gelu"):
            raise ValueError("activation must be 'relu' or 'gelu'")
        if type(self.dropout) not in (int, float) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be a number in [0, 1)")
        if self.head_hidden_dim is not None and (
            type(self.head_hidden_dim) is not int or self.head_hidden_dim < 1
        ):
            raise ValueError("head_hidden_dim must be None or a positive integer")

    def to_dict(self) -> dict[str, Any]:
        """Return plain JSON-compatible values for checkpoints and ClearML."""
        values = asdict(self)
        values["channels"] = list(self.channels)
        return values

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "CNNConfig":
        """Restore saved settings; unknown keys and invalid values are rejected."""
        settings = dict(values)
        if "channels" in settings:
            settings["channels"] = tuple(settings["channels"])
        return cls(**settings)


def _activation(name: str) -> nn.Module:
    """Create a fresh activation module for each position in the network."""
    return nn.ReLU() if name == "relu" else nn.GELU()


class PlantDiseaseCNN(nn.Module):
    """Map floating-point RGB batches [B, 3, H, W] to raw [B, C] logits.

    H and W must each be at least 2**len(config.channels). All images in a
    batch share their dimensions; different calls may use different sizes.
    The caller owns normalisation, label ordering, device and dtype placement.
    """

    def __init__(self, config: CNNConfig | None = None) -> None:
        super().__init__()
        if config is not None and not isinstance(config, CNNConfig):
            raise TypeError("config must be a CNNConfig instance or None")
        self.config = config if config is not None else CNNConfig()
        self.min_input_size = 2 ** len(self.config.channels)

        blocks: list[nn.Module] = []
        in_channels = 3
        for out_channels in self.config.channels:
            layers: list[nn.Module] = []
            for _ in range(self.config.convs_per_block):
                layers.append(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=self.config.kernel_size,
                        stride=1,
                        padding=self.config.kernel_size // 2,
                        # BatchNorm supplies its own learned per-channel offset.
                        bias=not self.config.batch_norm,
                    )
                )
                if self.config.batch_norm:
                    layers.append(nn.BatchNorm2d(out_channels))
                layers.append(_activation(self.config.activation))
                in_channels = out_channels
            # Extract features at the current resolution before downsampling.
            pool = nn.AvgPool2d if not blocks and self.config.first_pool == "avg" else nn.MaxPool2d
            layers.append(pool(2, 2))
            blocks.append(nn.Sequential(*layers))

        self.features = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        head: list[nn.Module] = []
        head_width = self.config.channels[-1]
        if self.config.head_hidden_dim is not None:
            head.extend([
                nn.Linear(head_width, self.config.head_hidden_dim),
                _activation(self.config.activation),
            ])
            head_width = self.config.head_hidden_dim
        head.extend([
            nn.Dropout(self.config.dropout),
            nn.Linear(head_width, self.config.num_classes),
        ])
        self.classifier = nn.Sequential(*head)

    def forward(self, images: Tensor) -> Tensor:
        """Compute logits without resizing, normalising, or applying softmax."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("expected RGB images with shape [batch, 3, height, width]")
        if min(images.shape[-2:]) < self.min_input_size:
            raise ValueError(
                f"height and width must each be at least {self.min_input_size} "
                f"for {len(self.config.channels)} pooling blocks"
            )
        features = self.features(images)
        # Keep one value per channel so the classifier can accept different image sizes.
        pooled = torch.flatten(self.global_pool(features), start_dim=1)
        return self.classifier(pooled)
