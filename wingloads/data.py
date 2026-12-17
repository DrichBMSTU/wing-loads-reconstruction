"""Input boundary. One archive per group, with no object arrays or absolute time."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .features import CHANNELS, features, maneuver_mask


@dataclass(frozen=True)
class Batch:
    x: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    maneuver: np.ndarray

    def subset(self, rows: np.ndarray) -> "Batch":
        return Batch(self.x.iloc[rows], self.y[rows], self.groups[rows], self.maneuver[rows])


def read_records(folder: Path) -> Iterable[tuple[str, pd.DataFrame]]:
    """Load anonymous arrays. Optional sample ticks mark gaps in the recording."""
    expected = set(CHANNELS) | {"moment"}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) - {"sample"} != expected:
                raise ValueError(f"Unexpected channel schema in {path.name}")
            frame = pd.DataFrame({key: data[key] for key in data.files})
            if "sample" in frame:
                frame = frame.set_index("sample")
            yield path.stem, frame


def assemble(records: Iterable[tuple[str, pd.DataFrame]], *, engineered: bool = True) -> Batch:
    """Extract histories within each group. Keep IDs, target and scoring mask separate."""
    blocks, targets, masks, names = [], [], [], []
    for name, frame in records:
        if not name or name in names:
            raise ValueError("Group identifiers must be unique and non-empty")
        if "moment" not in frame or not np.isfinite(frame["moment"]).all():
            raise ValueError("Expected finite reference moments")
        blocks.append(features(frame.drop(columns="moment"), engineered=engineered))
        masks.append(maneuver_mask(frame["normal_load"]))
        targets.append(frame["moment"].to_numpy(dtype=np.float64))
        names.append(name)
    if not names:
        raise ValueError("No recording groups found")
    return Batch(
        pd.concat(blocks, ignore_index=True),
        np.concatenate(targets),
        np.repeat(np.array(names, dtype=object), [len(t) for t in targets]),
        np.concatenate(masks),
    )
