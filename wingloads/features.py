"""Feature extraction for one record at a time, before combining records for fitting."""

import numpy as np
import pandas as pd

CHANNELS = (
    "altitude", "mach", "slat", "flap", "alpha", "sideslip", "bank",
    "aileron_r", "aileron_l", "stabilizer", "spoiler_r", "elevator_r",
    "elevator_l", "rudder", "axial_load", "normal_load", "side_load",
    "weight", "fuel", "roll_rate", "yaw_rate", "pitch_rate", "airspeed",
    "roll_command", "dynamic_pressure", "temperature",
)
# These channels are omitted as direct inputs. Flap still enters an interaction.
OMIT_DIRECT = {"flap", "sideslip", "bank", "rudder", "roll_rate", "yaw_rate", "roll_command"}
DIRECT = [name for name in CHANNELS if name not in OMIT_DIRECT]
THRESHOLD = 0.5
HALF_WINDOW = 8


def _segments(index: pd.Index) -> np.ndarray:
    """Start a new history at every gap. Each tick is one nominal sample."""
    if not len(index) or not pd.api.types.is_integer_dtype(index) or index.hasnans:
        raise ValueError("Expected a non-empty integer sample index")
    tick = index.to_numpy(dtype=np.int64)
    if tick[0] < 0 or np.any(np.diff(tick) <= 0):
        raise ValueError("Sample indices must be nonnegative and strictly increasing")
    return np.cumsum(np.r_[True, np.diff(tick) != 1])


def maneuver_mask(load: pd.Series) -> np.ndarray:
    """Retrospective scoring and optional training weights only. Never a predictor."""
    segment = _segments(load.index)
    if not np.isfinite(load).all():
        raise ValueError("The normal load factor is required for maneuver scoring")
    event = load.sub(1).abs().gt(THRESHOLD)
    return event.groupby(segment).transform(
        lambda s: s.rolling(2 * HALF_WINDOW + 1, center=True, min_periods=1).max()
    ).to_numpy(dtype=bool)


def features(x: pd.DataFrame, *, engineered: bool = True) -> pd.DataFrame:
    """Build 26 direct or 19 direct + 28 engineered predictors on one flight."""
    if not x.columns.is_unique or set(x.columns) != set(CHANNELS):
        raise ValueError("Pass only the expected input channels for a single record")
    segment = _segments(x.index)
    if np.isinf(x.to_numpy()).any() or x["normal_load"].isna().any():
        raise ValueError("Infinite channel values or missing normal load")
    if not engineered:
        return x.loc[:, list(CHANNELS)].astype("float32")

    load = x["normal_load"]
    q = x["dynamic_pressure"]
    history = x.groupby(segment, sort=False)
    extra = {
        "high_load": load.sub(1).abs().gt(THRESHOLD),
        "mach_weight_load": x["mach"] * x["weight"] * load,
        "mach_q_alpha": x["mach"] * q * x["alpha"],
        "weight_load": x["weight"] * load,
    }
    for name in ("alpha", "normal_load", "aileron_l"):
        extra[f"{name}_rate"] = history[name].diff(2) / 2
    for name in ("alpha", "aileron_r", "aileron_l", "spoiler_r", "slat", "flap"):
        extra[f"q_{name}"] = q * x[name]
    for name in ("alpha", "dynamic_pressure", "normal_load", "aileron_l"):
        extra[f"{name}_lag4"] = history[name].shift(4)
    for name in ("elevator_r", "spoiler_r", "aileron_r"):
        extra[f"{name}_lag1"] = history[name].shift(1)
    for name in ("alpha", "normal_load"):
        extra[f"{name}_change4"] = x[name] - extra[f"{name}_lag4"]

    for name, window in (("alpha", 20), ("normal_load", 20), ("normal_load", 6),
                         ("elevator_r", 12), ("spoiler_r", 12)):
        # Shift inside the segment so the window ends at the previous sample.
        extra[f"{name}_mean{window}"] = history[name].transform(
            lambda s, w=window: s.shift().rolling(w).mean()
        )
    extra["normal_load_std20"] = history["normal_load"].transform(
        lambda s: s.shift().rolling(20).std()
    )
    return pd.concat([x[DIRECT], pd.DataFrame(extra)], axis=1).astype("float32")
