# Direction_Predictor.py

NumPy implementation of an L2-regularized logistic regression model for predicting next-day equity direction (`Close[t+1] > Close[t]`) using backward-looking price and volume features.

## How it works

* `fetch_yahoo_daily` — Pulls daily OHLCV data from Yahoo Finance's chart API with retry backoff, validates the JSON response, and caches it locally in `market_cache/`.
* `build_features_and_target` — Builds stationary technical features from historical prices and volume: 1-day and 5-day log returns, 10-day and 20-day rolling volatility, SMA ratios (`px_to_sma10`, `px_to_sma20`, `sma10_to_sma50`), 14-day Wilder RSI (`compute_rsi`), and relative volume.
* `run_experiment` — Uses a chronological 75/25 train/test split (no shuffling), fits feature scaling on the training set only, trains the classifier via gradient descent, and evaluates out-of-sample accuracy and gross long/flat return against buy-and-hold and majority-class baselines.

## Setup & Usage

Requires Python 3.10+, `numpy`, and `pandas`:

```bash
pip install numpy pandas
python Direction_Predictor.py
```

By default, running the script evaluates `SPY` from `2012-01-01` onward:

```text
Symbol        : SPY (2024-03-01 to 2026-11-01, N_test=33)
Test Accuracy : 51.52% (Train-majority baseline: 57.58%)
Buy & Hold Ret: +39.30% | Long/Flat Signal Ret (gross): +31.62%
```
