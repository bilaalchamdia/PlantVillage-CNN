"""Custom CNN architecture for the KCL PlantVillage project."""

from .model import CNNConfig, PlantDiseaseCNN
from .v1 import PlantDiseaseCNNV1, V1_CONFIG
from .coursework import (
    COURSEWORK_BASELINE_CONFIG,
    COURSEWORK_CLASS_NAMES,
    COURSEWORK_DATASET_ID,
    COURSEWORK_DATASET_REVISION,
)

__all__ = [
    "CNNConfig", "PlantDiseaseCNN", "COURSEWORK_BASELINE_CONFIG",
    "COURSEWORK_CLASS_NAMES", "COURSEWORK_DATASET_ID", "COURSEWORK_DATASET_REVISION",
    "PlantDiseaseCNNV1", "V1_CONFIG",
]
