"""Report each flight separately before computing equal-flight averages."""

import numpy as np
import pandas as pd

from .data import Batch


def rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else np.nan


def score_trace(y, pred, maneuver) -> dict[str, float]:
    """All errors are in fractions of the common moment reference."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    maneuver = np.asarray(maneuver, dtype=bool)
    if y.ndim != 1 or not len(y) or y.shape != pred.shape or y.shape != maneuver.shape:
        raise ValueError("Expected aligned, non-empty one-dimensional arrays")
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Non-finite reference or prediction")
    error = pred - y
    peak = np.argmax(y)  # First occurrence of the largest signed measured moment.
    return {
        "rmse": rmse(error),
        "maneuver_rmse": rmse(error[maneuver]),
        "at_peak": float(error[peak]),
        "max_gap": float(pred.max() - y[peak]),
    }


def score_groups(batch: Batch, pred: np.ndarray) -> pd.DataFrame:
    if np.shape(pred) != batch.y.shape:
        raise ValueError("Predictions must match the complete batch")
    rows = {}
    for name in pd.unique(batch.groups):
        keep = batch.groups == name
        rows[name] = score_trace(batch.y[keep], pred[keep], batch.maneuver[keep])
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("group")


def summarize(scores: pd.DataFrame) -> pd.Series:
    """Absolute peak errors prevent overestimates from canceling underestimates."""
    return pd.Series({
        "groups": len(scores),
        "maneuver_groups": scores.maneuver_rmse.count(),
        "rmse": scores.rmse.mean(),
        "maneuver_rmse": scores.maneuver_rmse.mean(),
        "peak_mae": scores.at_peak.abs().mean(),
        "max_mae": scores.max_gap.abs().mean(),
    })
