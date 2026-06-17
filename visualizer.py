"""
visualizer.py
Charts comparing the four VaR models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {"Normal": "#9E9E9E", "Static EVT": "#2196F3",
         "GARCH-EVT": "#FF9800", "Neural-EVT": "#F44336"}


def plot_var_overlay(test_returns, var_dict, save_dir="output"):
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(test_returns.index, test_returns*100, color="#1F3864",
            linewidth=0.6, alpha=0.6, label="Daily Return")
    for name, var_series in var_dict.items():
        ax.plot(var_series.index, -var_series*100, color=COLORS.get(name),
                linewidth=1.3, label=f"{name} VaR (99%)")
    ax.set_title("Out-of-Sample VaR Forecasts vs Realized Returns",
                fontweight="bold", fontsize=13)
    ax.set_ylabel("Daily Return (%)")
    ax.legend(fontsize=9, ncol=3)
    plt.tight_layout()
    path = os.path.join(save_dir, "01_var_overlay.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {path}")


def plot_volatility_comparison(garch_vol, neural_vol, realized_vol, save_dir="output"):
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(realized_vol.index, realized_vol*100, color="gray",
            linewidth=0.8, alpha=0.6, label="21-day Realized Vol")
    ax.plot(garch_vol.index, garch_vol*100, color=COLORS["GARCH-EVT"],
            linewidth=1.3, label="GARCH(1,1) Forecast")
    ax.plot(neural_vol.index, neural_vol*100, color=COLORS["Neural-EVT"],
            linewidth=1.3, label="Neural Net Forecast")
    ax.set_title("Volatility Forecast Comparison — Test Period", fontweight="bold")
    ax.set_ylabel("Daily Volatility (%)")
    ax.legend(fontsize=10)
    plt.tight_layout()
    path = os.path.join(save_dir, "02_volatility_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {path}")


def plot_backtest_summary(results_df, save_dir="output"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    models = results_df["model"]
    x = np.arange(len(models))

    axes[0].bar(x-0.2, results_df["violation_rate"], width=0.4,
               label="Observed", color="#F44336")
    axes[0].bar(x+0.2, results_df["expected_rate"], width=0.4,
               label="Expected", color="#1F3864")
    axes[0].set_xticks(x); axes[0].set_xticklabels(models, rotation=15)
    axes[0].set_title("Violation Rate: Observed vs Expected", fontweight="bold")
    axes[0].set_ylabel("Violation Rate (%)")
    axes[0].legend()

    cc_p = results_df["cc_p_value_cc"]
    colors = ["#4CAF50" if p > 0.05 else "#F44336" for p in cc_p]
    axes[1].bar(x, cc_p, color=colors)
    axes[1].axhline(0.05, color="black", linestyle="--", linewidth=1,
                    label="5% significance")
    axes[1].set_xticks(x); axes[1].set_xticklabels(models, rotation=15)
    axes[1].set_title("Conditional Coverage p-value\n(green = passes)",
                      fontweight="bold")
    axes[1].set_ylabel("p-value")
    axes[1].legend()

    plt.suptitle("VaR Model Backtest Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "03_backtest_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {path}")