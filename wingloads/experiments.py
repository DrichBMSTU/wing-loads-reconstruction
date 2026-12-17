"""Development-only comparisons. These functions never open the holdout directory."""

from pathlib import Path

import pandas as pd

from .data import assemble, read_records
from .metrics import rmse, score_groups, summarize
from .models import out_of_fold


def compare_models(folder: Path, *, folds=None, models=("ridge", "catboost", "lightgbm", "xgboost")):
    """Return one row per model and feature/weight setting. Defaults to LOGO."""
    rows = []
    for engineered in (False, True):
        dev = assemble(read_records(folder), engineered=engineered)
        for weight in ((1, 30) if engineered else (1,)):
            for name in models:
                pred = out_of_fold(dev, name, folds=folds, weight=weight)
                scores = score_groups(dev, pred)
                rows.append(dict(model=name, inputs=dev.x.shape[1], weight=weight,
                                 **summarize(scores), rmse_sd=scores.rmse.std(ddof=0)))
    return pd.DataFrame(rows)


def compare_borders(folder: Path, *, folds=12):
    """Match the selection criterion, which pools samples within each regime."""
    dev = assemble(read_records(folder))
    rows = []
    for method in ("standard", "refined"):
        pred = out_of_fold(dev, method, folds=folds)
        errors = pred - dev.y
        full, event = rmse(errors), rmse(errors[dev.maneuver])
        rows.append(dict(model=method, pooled_rmse=full, pooled_maneuver_rmse=event,
                         peak_mae=score_groups(dev, pred).at_peak.abs().mean(),
                         objective=(full + event) / 2))
    return pd.DataFrame(rows)
