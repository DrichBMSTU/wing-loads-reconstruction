"""Fixed model specifications and whole-record validation."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Batch

SEED = 42
# Fixed before the holdout run. The two variants differ only in split resolution.
SELECTED = dict(iterations=1100, depth=6, learning_rate=0.143904,
                l2_leaf_reg=5.117785, random_strength=1.187453)
SPLIT_FEATURES = ("normal_load", "weight_load")


def model_for(name, columns):
    fill = SimpleImputer(strategy="mean", keep_empty_features=True)
    if name == "ridge":
        return make_pipeline(fill, StandardScaler(), Ridge(alpha=10))
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        fill.set_output(transform="pandas")
        regressor = LGBMRegressor(n_estimators=500, learning_rate=.05, random_state=SEED,
                                  min_child_samples=20, reg_lambda=1, n_jobs=2, verbosity=-1)
    elif name == "xgboost":
        from xgboost import XGBRegressor

        regressor = XGBRegressor(n_estimators=500, learning_rate=.05, max_depth=6,
                                 tree_method="hist", random_state=SEED, n_jobs=2)
    elif name in {"catboost", "standard", "refined", "demo"}:
        from catboost import CatBoostRegressor

        params = dict(iterations=500, depth=6, learning_rate=.05, l2_leaf_reg=3)
        if name == "demo":
            params.update(iterations=100, depth=5, learning_rate=.1)
        if name in {"standard", "refined"}:
            params.update(SELECTED)
        if name == "refined":
            params["per_float_feature_quantization"] = [
                f"{columns.get_loc(key)}:border_count=512,border_type=UniformAndQuantiles"
                for key in SPLIT_FEATURES
            ]
        regressor = CatBoostRegressor(**params, random_seed=SEED, thread_count=4,
                                      verbose=False, allow_writing_files=False)
    else:
        raise ValueError(f"Unknown model {name!r}")
    return make_pipeline(fill, regressor)


def fit_predict(train: Batch, test: Batch, model="refined", *, weight=1.0) -> np.ndarray:
    """Fit on complete training groups. Test targets and masks never enter the pipeline."""
    if set(train.groups).intersection(test.groups):
        raise ValueError("A recording group occurs on both sides of the split")
    if not train.x.columns.equals(test.x.columns):
        raise ValueError("Inconsistent predictor sets")
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("Training weight must be positive")
    pipeline = model_for(model, train.x.columns)
    options = {}
    if weight != 1:
        step = pipeline.steps[-1][0]
        options[f"{step}__sample_weight"] = np.where(train.maneuver, weight, 1.0)
    pipeline.fit(train.x, train.y, **options)
    return pipeline.predict(test.x)


def out_of_fold(dev: Batch, model="catboost", *, folds=None, weight=1.0) -> np.ndarray:
    """Leave one group out by default. Every validation sample gets one prediction."""
    split = LeaveOneGroupOut() if folds is None else GroupKFold(folds)
    prediction = np.full(dev.y.shape, np.nan)
    for train, valid in split.split(dev.x, groups=dev.groups):
        prediction[valid] = fit_predict(
            dev.subset(train), dev.subset(valid), model, weight=weight
        )
    if not np.isfinite(prediction).all():
        raise ValueError("Missing or non-finite out-of-fold predictions")
    return prediction
