"""
data_loader.py
Downloads SPY and VIX via yfinance, splits chronologically into
training (2005-2014) and out-of-sample test (2015-2024) periods.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os
import time


def download_series(ticker, start, end, max_attempts=3):
    for attempt in range(max_attempts):
        try:
            df = yf.download(ticker, start=start, end=end,
                              auto_adjust=True, progress=False, ignore_tz=True)
            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    return df[("Close", ticker)].dropna()
                return df["Close"].dropna()
        except Exception as e:
            print(f"[DATA] {ticker} attempt {attempt+1} failed: {e}")
        print(f"[DATA] Retrying {ticker} in 20s...")
        time.sleep(20)
    raise ValueError(f"Could not download {ticker} after {max_attempts} attempts")


def load_data(
    ticker="SPY", vix_ticker="^VIX",
    start="2005-01-01", end="2024-12-31", train_end="2014-12-31",
    save_dir="data"
):
    os.makedirs(save_dir, exist_ok=True)

    print(f"[DATA] Downloading {ticker}...")
    price = download_series(ticker, start, end)
    print(f"[DATA] {ticker}: {len(price)} observations")

    print(f"[DATA] Downloading {vix_ticker}...")
    try:
        vix = download_series(vix_ticker, start, end)
        print(f"[DATA] {vix_ticker}: {len(vix)} observations")
    except Exception as e:
        print(f"[DATA] VIX unavailable ({e}) — proceeding without it")
        vix = None

    returns = np.log(price / price.shift(1)).dropna()
    returns.name = "return"

    df = pd.DataFrame({"return": returns})
    if vix is not None:
        df["vix"] = vix.reindex(df.index).ffill()
    df = df.dropna()

    train = df[df.index <= train_end]
    test  = df[df.index > train_end]

    print(f"\n[DATA] Train: {train.index[0].date()} to {train.index[-1].date()} "
          f"({len(train)} obs)")
    print(f"[DATA] Test : {test.index[0].date()} to {test.index[-1].date()} "
          f"({len(test)} obs)")

    df.to_csv(os.path.join(save_dir, "spy_data.csv"))
    return train, test, df