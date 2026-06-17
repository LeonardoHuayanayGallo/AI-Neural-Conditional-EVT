"""
garch_baseline.py
GARCH(1,1) fit via Gaussian quasi-maximum likelihood, implemented
directly with scipy.optimize — no external GARCH package dependency,
by design, to avoid binary-wheel compilation risk on this machine.

This is the classical conditional EVT benchmark (McNeil & Frey, 2000).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _neg_log_likelihood(params, returns):
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or (alpha + beta) >= 0.999:
        return 1e10

    n = len(returns)
    sigma2 = np.zeros(n)
    sigma2[0] = np.var(returns)

    for t in range(1, n):
        sigma2[t] = omega + alpha * returns[t-1] ** 2 + beta * sigma2[t-1]

    sigma2 = np.maximum(sigma2, 1e-12)
    log_l = -0.5 * np.sum(np.log(2*np.pi) + np.log(sigma2) + returns**2 / sigma2)
    return -log_l


def fit_garch(train_returns: pd.Series) -> dict:
    r = train_returns.values
    var_r = np.var(r)

    x0 = [var_r * 0.05, 0.05, 0.90]
    bounds = [(1e-10, var_r), (1e-6, 0.5), (1e-6, 0.999)]

    result = minimize(_neg_log_likelihood, x0, args=(r,),
                      method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 1000})

    omega, alpha, beta = result.x
    persistence = alpha + beta

    print(f"[GARCH] Fitted via QMLE on training period:")
    print(f"        omega={omega:.8f}  alpha={alpha:.4f}  beta={beta:.4f}")
    print(f"        Persistence (alpha+beta) = {persistence:.4f}")

    long_run_var = omega / (1 - persistence) if persistence < 0.999 else var_r

    return {"omega": omega, "alpha": alpha, "beta": beta,
            "long_run_var": long_run_var}


def recursive_garch_forecast(garch_params: dict, all_returns: pd.Series,
                             train_end_date=None) -> pd.Series:
    omega, alpha, beta = (garch_params["omega"], garch_params["alpha"],
                          garch_params["beta"])
    r = all_returns.values
    n = len(r)
    sigma2 = np.zeros(n)
    sigma2[0] = garch_params["long_run_var"]

    for t in range(1, n):
        sigma2[t] = omega + alpha * r[t-1]**2 + beta * sigma2[t-1]

    return pd.Series(sigma2, index=all_returns.index, name="garch_var")