"""Dimensionless conversion for aligned records, before feature extraction.

The calling code supplies a common channel schema. Temperature must already be
absolute, and normal load must be expressed as a multiple of standard gravity.
The fitted scales are private. Never publish them with the data.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .features import CHANNELS

FIELDS = (*CHANNELS, "moment")


def fit_scales(development: Iterable[pd.DataFrame]) -> pd.Series:
    """Pool development samples by channel. Keep the unity reference for normal load."""
    frames = list(development)
    if not frames:
        raise ValueError("Provide at least one development record")
    scales = {}
    for key in FIELDS:
        if key == "normal_load":
            scales[key] = 1.0
            continue
        x = np.concatenate([frame[key].to_numpy(dtype=float) for frame in frames])
        if np.isinf(x).any() or not np.isfinite(x).any():
            raise ValueError(f"No valid scale for {key}")
        magnitude = np.abs(x)
        reference = np.nanquantile(magnitude, .95)
        # Sparse control inputs may be zero over at least 95% of the samples.
        if reference == 0:
            reference = np.nanmax(magnitude)
        if reference <= 0:
            raise ValueError(f"Zero reference for {key}")
        scales[key] = reference
    return pd.Series(scales, name="reference")


def nondimensionalize(frame: pd.DataFrame, scales: pd.Series) -> pd.DataFrame:
    """Apply frozen development scales without centering, clipping or per-flight fitting."""
    if not frame.columns.is_unique or set(frame.columns) != set(FIELDS):
        raise ValueError("Expected synchronized channels and the measured moment")
    if not scales.index.is_unique or set(scales.index) != set(FIELDS):
        raise ValueError("Expected a complete set of channel references")
    if not np.isfinite(scales).all() or (scales <= 0).any() or scales.normal_load != 1:
        raise ValueError("Invalid scale or non-unit normal-load reference")
    return pd.DataFrame(
        {key: frame[key].to_numpy(dtype=float) / float(scales[key]) for key in frame},
        index=frame.index,
    )
