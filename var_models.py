"""
var_models.py
Constructs the four VaR forecast series:
  1. Normal VaR   — rolling mean/std, Gaussian quantile (naive baseline)
  2. Static EVT   — single GPD on raw training returns, never updates
  3. GARCH-EVT    — classical conditional EVT
  4. Neural-EVT   — AI-augmented conditional EVT (built in main.py from
                     the pieces here)
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from evt_tail import fit_gpd_tail, gpd_var_multiplier


def normal_var_rolling(all_returns, test_index, window=252, confidence=0.99):
    roll_mean = all_returns.rolling(window).mean()
    roll_std  = all_returns.rolling(window).std()
    z = norm.ppf(1 - confidence)
    var = -(roll_mean + z * roll_std)
    return var.reindex(test_index)


def static_evt_var(train_returns, test_index, confidence=0.99):
    gpd_params = fit_gpd_tail(train_returns.values, threshold_q=0.90)
    var_value  = gpd_var_multiplier(gpd_params, confidence)
    return pd.Series(var_value, index=test_index, name="static_evt_var"), gpd_params


def conditional_evt_var(train_returns, train_sigma2, full_sigma2,
                        test_index, confidence=0.99, threshold_q=0.90):
    std_resid_train = (train_returns / np.sqrt(train_sigma2)).dropna()
    gpd_params = fit_gpd_tail(std_resid_train.values, threshold_q=threshold_q)
    multiplier = gpd_var_multiplier(gpd_params, confidence)

    sigma_test = np.sqrt(full_sigma2.reindex(test_index))
    var_series = multiplier * sigma_test
    var_series.name = "conditional_evt_var"
    return var_series, gpd_params