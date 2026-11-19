# Daily Stock Direction Predictor

A Python script (`Direction_Predictor.py`) that pulls daily OHLCV market data, engineers backward-looking price and volume features, and trains an L2-regularized logistic regression classifier in NumPy to predict next-day directional returns on a chronological train/test split.

## What It Does

* **Cached Data Ingestion (`fetch_yahoo_daily`):** Downloads daily OHLCV series from Yahoo Finance's chart endpoint with retry backoff and validates JSON payloads before caching locally in `market_cache/`.
* **Stationary Feature Engineering (`build_features_and_target`):** Computes 1-day and 5-day log returns, 10-day and 20-day rolling return volatility, normalized moving-average ratios (`px_to_sma10`, `px_to_sma20`, `sma10_to_sma50`), 14-day Wilder-style RSI (`compute_rsi`), and relative volume metrics, aligned strictly against next-day direction ($\text{Close}[t+1] > \text{Close}[t]$).
* **Leak-Free Training & Evaluation (`run_experiment`):** Splits data chronologically (75% train / 25% test without shuffling), standardizes features using training-set mean and standard deviation only, fits an L2-regularized logistic regression model via gradient descent, and compares out-of-sample accuracy and gross long/flat cumulative return against train-majority and buy-and-hold baselines.

## Requirements

* Python 3.10+
* `numpy`
* `pandas`

Install dependencies via:

```bash
pip install numpy pandas
```

## Usage

Run the script directly to evaluate the default `SPY` benchmark starting from `2012-01-01`:

```bash
python Direction_Predictor.py
```

### Example Output

```text
Symbol        : SPY (2024-03-01 to 2026-11-01, N_test=33)
Test Accuracy : 51.52% (Train-majority baseline: 57.58%)
Buy & Hold Ret: +39.30% | Long/Flat Signal Ret (gross): +31.62%
```

## Assumptions & Limitations

* **Zero Transaction Costs:** Reported long/flat strategy returns are gross of commissions, bid-ask spread, and slippage—all of which materially impact daily turnover strategies.
* **Single Chronological Split:** Evaluates a single static train/test cut rather than rolling walk-forward retraining, so test performance reflects one specific out-of-sample regime.
* **Low Signal-to-Noise Ratio:** Daily equity direction from lagging price/volume indicators alone is noisy and frequently trails simple buy-and-hold drift in upward-trending markets.
