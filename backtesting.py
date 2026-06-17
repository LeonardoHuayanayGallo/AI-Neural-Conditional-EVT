"""
backtesting.py
Kupiec (1995) unconditional coverage test, Christoffersen (1998)
independence test, and the combined conditional coverage test — the
same statistical tests used in regulatory VaR model validation.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2

EPS = 1e-10


def get_violations(returns, var_series):
    aligned = returns.reindex(var_series.index)
    return (aligned < -var_series).astype(int)


def kupiec_test(violations, confidence=0.99):
    n = len(violations)
    x = violations.sum()
    p = 1 - confidence
    p_hat = x / n if n > 0 else 0

    p_hat_c = np.clip(p_hat, EPS, 1-EPS)
    p_c     = np.clip(p, EPS, 1-EPS)

    ll_null = (n-x)*np.log(1-p_c) + x*np.log(p_c)
    ll_alt  = (n-x)*np.log(1-p_hat_c) + x*np.log(p_hat_c)

    lr_uc = -2 * (ll_null - ll_alt)
    p_value = 1 - chi2.cdf(lr_uc, df=1)

    return {"n_obs": n, "n_violations": int(x),
            "expected_violations": round(n*p, 1),
            "violation_rate": round(p_hat*100, 3),
            "expected_rate": round(p*100, 3),
            "LR_uc": round(lr_uc, 4), "p_value_uc": round(p_value, 4),
            "reject_at_5pct": p_value < 0.05}


def christoffersen_independence_test(violations):
    v = violations.values
    n00=n01=n10=n11=0
    for i in range(1, len(v)):
        prev, curr = v[i-1], v[i]
        if prev==0 and curr==0: n00+=1
        elif prev==0 and curr==1: n01+=1
        elif prev==1 and curr==0: n10+=1
        elif prev==1 and curr==1: n11+=1

    n0_total, n1_total = n00+n01, n10+n11
    pi01 = n01/n0_total if n0_total>0 else 0
    pi11 = n11/n1_total if n1_total>0 else 0
    pi   = (n01+n11)/(n00+n01+n10+n11) if (n00+n01+n10+n11)>0 else 0

    def slog(x): return np.log(np.clip(x, EPS, 1-EPS))

    ll_null = (n00+n10)*slog(1-pi) + (n01+n11)*slog(pi)
    ll_alt  = (n00*slog(1-pi01) + n01*slog(pi01) +
              n10*slog(1-pi11) + n11*slog(pi11))

    lr_ind = -2 * (ll_null - ll_alt)
    p_value = 1 - chi2.cdf(lr_ind, df=1)

    return {"LR_ind": round(lr_ind, 4), "p_value_ind": round(p_value, 4),
            "reject_at_5pct": p_value < 0.05}


def christoffersen_conditional_coverage(kupiec_result, independence_result):
    lr_cc = kupiec_result["LR_uc"] + independence_result["LR_ind"]
    p_value = 1 - chi2.cdf(lr_cc, df=2)
    return {"LR_cc": round(lr_cc, 4), "p_value_cc": round(p_value, 4),
            "reject_at_5pct": p_value < 0.05}


def full_backtest(returns, var_series, confidence, model_name):
    violations = get_violations(returns, var_series)
    kupiec = kupiec_test(violations, confidence)
    indep  = christoffersen_independence_test(violations)
    cc     = christoffersen_conditional_coverage(kupiec, indep)

    print(f"\n[BACKTEST] {model_name} @ {confidence*100:.0f}% confidence")
    print(f"   Violations: {kupiec['n_violations']}/{kupiec['n_obs']} "
          f"(expected {kupiec['expected_violations']})")
    print(f"   Kupiec p:          {kupiec['p_value_uc']:.4f}  "
          f"{'REJECTED' if kupiec['reject_at_5pct'] else 'PASS'}")
    print(f"   Independence p:    {indep['p_value_ind']:.4f}  "
          f"{'REJECTED' if indep['reject_at_5pct'] else 'PASS'}")
    print(f"   Cond. coverage p:  {cc['p_value_cc']:.4f}  "
          f"{'REJECTED' if cc['reject_at_5pct'] else 'PASS'}")

    return {"model": model_name, "confidence": confidence, **kupiec,
            **{f"indep_{k}": v for k,v in indep.items()},
            **{f"cc_{k}": v for k,v in cc.items()}}