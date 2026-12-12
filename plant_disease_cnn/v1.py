"""Four-stage custom CNN, reusing the tested configurable feature extractor."""

from torch import nn

from .model import CNNConfig, PlantDiseaseCNN

V1_CONFIG = CNNConfig(channels=(32, 64, 128, 256), convs_per_block=2,
                      batch_norm=True, dropout=0.2)


class PlantDiseaseCNNV1(PlantDiseaseCNN):
    """Conv/BN/ReLU pairs before each pool; GAP and a small linear head.

    Initialisation is explicit: Kaiming-normal convolution weights, unit BN
    scales, zero offsets, and Xavier-uniform linear weights. No pretrained
    weights or constructor-level seed resets are used.
    """

    def __init__(self, config: CNNConfig | None = None, *, allow_custom_architecture: bool = False) -> None:
        config = V1_CONFIG if config is None else config
        if (len(config.channels) != 4 or config.convs_per_block != 2) and not allow_custom_architecture:
            raise ValueError(
                "V1 requires four stages and two convolutions per stage. "
                "Use V1_CONFIG; deliberate topology ablations require allow_custom_architecture=True."
            )
        self.allow_custom_architecture = allow_custom_architecture
        super().__init__(config)
        # The caller's seed controls initialization for reproducible scratch training.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in",
                                        nonlinearity="relu" if self.config.activation == "relu" else "linear")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
