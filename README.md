# AI-Augmented Extreme Value Theory: Neural Conditional Tail Risk Engine

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Data](https://img.shields.io/badge/Data-yfinance%20free-brightgreen)


Hi there 👋

This project asks a direct question rather than assuming the answer: does conditioning Extreme Value Theory on a neural network actually improve tail risk forecasts over a classical GARCH model? I built both, backtested them with the same regulatory-standard tests banks use, and reported what I found — including where the AI model didn't win. The full research memo is in this repo.


## Overview

Extends classical Extreme Value Theory with a machine-learning
volatility forecaster, producing a regime-aware conditional tail risk
model, and rigorously tests whether it outperforms both Normal VaR
and classical GARCH-EVT (McNeil & Frey, 2000) on formal statistical
backtests — not just on a chart.

Four models, built and backtested out-of-sample:
1. **Normal VaR** — naive Gaussian baseline
2. **Static EVT** — fixed GPD tail, never updates
3. **GARCH-EVT** — classical conditional EVT (GARCH fit via Gaussian QMLE, implemented from scratch)
4. **Neural-EVT** — AI-augmented: neural net volatility forecaster + same GPD tail framework

## Methodology

Trained 2005–2014 (includes the 2008 crisis), tested strictly
out-of-sample 2015–2024 (includes COVID 2020, the 2022 rate shock).
Backtested with the Kupiec (1995) unconditional coverage test and the
Christoffersen (1998) independence and conditional coverage tests —
the same tests used in regulatory model validation.

## Output

![Image Alt](https://github.com/LeonardoHuayanayGallo/AI-Neural-Conditional-EVT/blob/7eaeb4c6d1e665c6d2a44a8ae1138dd39acc0259/01_var_overlay.png)

![Image Alt](https://github.com/LeonardoHuayanayGallo/AI-Neural-Conditional-EVT/blob/7eaeb4c6d1e665c6d2a44a8ae1138dd39acc0259/02_volatility_comparison.png)

![Image Alt](https://github.com/LeonardoHuayanayGallo/AI-Neural-Conditional-EVT/blob/7eaeb4c6d1e665c6d2a44a8ae1138dd39acc0259/03_backtest_summary.png)

