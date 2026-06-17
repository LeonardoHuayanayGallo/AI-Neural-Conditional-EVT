"""
evt_tail.py
Fits a Generalized Pareto Distribution to the tail of a STANDARDIZED
residual series via the Peaks Over Threshold method. The tail shape is
fit once on the training period; only the volatility scaling that
feeds into it varies daily — this is the core conditional EVT logic
(McNeil & Frey).
"""

import numpy as np
from scipy.stats import genpareto


def fit_gpd_tail(standardized_returns: np.ndarray, threshold_q: float = 0.90):
    losses = -standardized_returns
    threshold = np.quantile(losses, threshold_q)
    exceedances = losses[losses > threshold] - threshold

    if len(exceedances) < 20:
        raise ValueError(f"Only {len(exceedances)} exceedances — lower threshold_q")

    xi, loc, beta = genpareto.fit(exceedances, floc=0)

    print(f"[EVT] GPD fit on standardized residuals:")
    print(f"      threshold={threshold:.4f}  xi={xi:.4f}  beta={beta:.4f}  "
          f"exceedances={len(exceedances)}")

    return {"xi": xi, "beta": beta, "threshold": threshold,
            "n": len(losses), "n_exceed": len(exceedances)}


def gpd_var_multiplier(gpd_params: dict, confidence: float = 0.99) -> float:
    xi, beta, u = gpd_params["xi"], gpd_params["beta"], gpd_params["threshold"]
    n, Nu = gpd_params["n"], gpd_params["n_exceed"]

    if xi == 0:
        return u - beta * np.log((n/Nu) * (1-confidence))
    return u + (beta/xi) * (((n/Nu) * (1-confidence)) ** (-xi) - 1)