"""
features.py
Builds the lagged feature matrix for the neural volatility forecaster.
Every feature at time t-1 predicts the target at time t — strictly
lagged to prevent look-ahead bias.
"""

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    r = df["return"]

    out["abs_return_lag1"] = r.shift(1).abs()
    out["sq_return_lag1"]  = r.shift(1) ** 2
    out["realized_vol_5"]  = r.rolling(5).std().shift(1)
    out["realized_vol_21"] = r.rolling(21).std().shift(1)
    out["realized_vol_63"] = r.rolling(63).std().shift(1)
    out["rolling_skew_21"] = r.rolling(21).skew().shift(1)
    out["rolling_kurt_21"] = r.rolling(21).kurt().shift(1)

    if "vix" in df.columns:
        out["vix_lag1"] = df["vix"].shift(1)

    out["target_sq_return"] = r ** 2
    return out.dropna()


def get_feature_columns(feat_df: pd.DataFrame) -> list:
    return [c for c in feat_df.columns if c != "target_sq_return"]