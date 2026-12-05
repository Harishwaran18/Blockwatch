"""Dataset format, feature construction and windowing."""

from .dataset import GeneratedDataset, generate_dataset
from .features import (
    WindowIndex,
    build_window_index,
    features_from_snr,
    gather_windows,
    make_loader,
    window_labels,
)

__all__ = [
    "GeneratedDataset",
    "generate_dataset",
    "WindowIndex",
    "build_window_index",
    "features_from_snr",
    "gather_windows",
    "make_loader",
    "window_labels",
]
