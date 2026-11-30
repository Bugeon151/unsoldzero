"""Global LightGBM quantile model on scale-normalised demand."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl

from uz.features import CATEGORICAL, FEATURES

QUANTILES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975)
PARAMS = {
    "objective": "quantile",
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "max_bin": 127,
    "cat_smooth": 20,
    "verbose": -1,
    "seed": 0,
}


def matrix(df: pl.DataFrame, features: list[str] = FEATURES) -> np.ndarray:
    return df.select(features).to_numpy().astype(np.float32)


def fit(
    df: pl.DataFrame,
    alpha: float,
    rounds: int = 200,
    threads: int = 0,
    features: list[str] = FEATURES,
) -> lgb.Booster:
    """Fit one quantile of demand / scale on rows with a demand value, weighted by scale
    so the loss matches volume-weighted unsold and lost units."""
    df = df.filter(pl.col("demand").is_not_null())
    scale = df["scale"].to_numpy().astype(np.float64)
    data = lgb.Dataset(
        matrix(df, features),
        label=df["demand"].to_numpy().astype(np.float64) / scale,
        weight=scale,
        feature_name=features,
        categorical_feature=[c for c in CATEGORICAL if c in features],
        free_raw_data=True,
    )
    return lgb.train({**PARAMS, "alpha": alpha, "num_threads": threads}, data, rounds)


def predict(booster: lgb.Booster, df: pl.DataFrame) -> np.ndarray:
    """Order quantity in the units of `sale_amount`."""
    x = matrix(df, booster.feature_name())
    return np.maximum(booster.predict(x), 0.0) * df["scale"].to_numpy()
