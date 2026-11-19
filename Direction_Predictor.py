from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


CACHE_DIR = Path("market_cache")


def fetch_yahoo_daily(
    symbol: str = "SPY",
    start_date: str = "2012-01-01",
    timeout: int = 30,
    retries: int = 3,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Download daily OHLCV data from Yahoo Finance chart JSON with validation and caching."""
    CACHE_DIR.mkdir(exist_ok=True)
    clean_symbol = symbol.strip().upper()
    cache_file = CACHE_DIR / f"{clean_symbol.lower()}_daily.json"

    payload: dict | None = None

    if use_cache and cache_file.exists():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            payload = None

    if payload is None:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{clean_symbol}?range=max&interval=1d"
        last_err: Exception | None = None

        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                        "Accept": "application/json",
                    },
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw_text = resp.read().decode("utf-8")

                parsed = json.loads(raw_text)
                result_list = parsed.get("chart", {}).get("result") or []
                if not result_list:
                    err_info = parsed.get("chart", {}).get("error")
                    raise ValueError(f"Empty chart result for {clean_symbol}: {err_info}")

                payload = parsed
                if use_cache:
                    cache_file.write_text(raw_text, encoding="utf-8")
                break
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2 ** attempt)

        if payload is None:
            raise RuntimeError(f"Failed to fetch {clean_symbol} after {retries} attempts.") from last_err

    res = payload["chart"]["result"][0]
    timestamps = res.get("timestamp") or []
    quote = (res.get("indicators", {}).get("quote") or [{}])[0]

    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize(),
            "Open": quote.get("open"),
            "High": quote.get("high"),
            "Low": quote.get("low"),
            "Close": quote.get("close"),
            "Volume": quote.get("volume"),
        }
    )

    if df.empty or "Date" not in df.columns:
        raise ValueError(f"Unexpected payload structure for {clean_symbol}; missing Date rows.")

    df = df.dropna(subset=["Date", "Close", "Volume"]).sort_values("Date")
    df = df.drop_duplicates(subset=["Date"], keep="last").set_index("Date")
    df[["Open", "High", "Low", "Close", "Volume"]] = df[
        ["Open", "High", "Low", "Close", "Volume"]
    ].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Close", "Volume"])
    return df.loc[start_date:].copy()


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-style Relative Strength Index (0 to 100) using only past/current closes."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(avg_gain != 0.0, 0.0)
    return rsi


def build_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Engineer stationary price/volume features and next-day binary up/down target."""
    out = pd.DataFrame(index=df.index)

    close = df["Close"]
    volume = df["Volume"].replace(0.0, np.nan)

    # Return and volatility features (backward-looking up to day t)
    ret_1d = np.log(close / close.shift(1))
    out["ret_1d"] = ret_1d
    out["ret_5d"] = np.log(close / close.shift(5))
    out["vol_10d"] = ret_1d.rolling(10).std()
    out["vol_20d"] = ret_1d.rolling(20).std()

    # Moving average ratios (normalized price distances)
    sma_10 = close.rolling(10).mean()
    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()
    out["px_to_sma10"] = (close / sma_10) - 1.0
    out["px_to_sma20"] = (close / sma_20) - 1.0
    out["sma10_to_sma50"] = (sma_10 / sma_50) - 1.0

    # RSI (14-day)
    out["rsi_14"] = compute_rsi(close, window=14)

    # Volume features
    vol_sma20 = volume.rolling(20).mean()
    out["vol_ratio_20"] = (volume / vol_sma20) - 1.0
    out["vol_chg_1d"] = np.log(volume / volume.shift(1))

    # Next-day return and binary target: 1 if Close[t+1] > Close[t], else 0
    next_ret = ret_1d.shift(-1)
    target = (next_ret > 0.0).astype(int)

    valid_mask = out.notna().all(axis=1) & next_ret.notna()
    return out.loc[valid_mask], target.loc[valid_mask], next_ret.loc[valid_mask]


def run_experiment(symbol: str = "SPY", start_date: str = "2012-01-01", test_frac: float = 0.25) -> None:
    """Train and evaluate a logistic regression baseline on chronological split."""
    raw = fetch_yahoo_daily(symbol=symbol, start_date=start_date)
    X, y, next_ret = build_features_and_target(raw)

    split_idx = int(len(X) * (1.0 - test_frac))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    ret_test = next_ret.iloc[split_idx:]

    # Standardize using ONLY training mean/std to avoid data leakage
    mu = X_train.mean()
    sd = X_train.std().replace(0.0, 1.0)
    Z_train = ((X_train - mu) / sd).to_numpy()
    Z_test = ((X_test - mu) / sd).to_numpy()

    # L2-regularized Logistic Regression via gradient descent
    n_samples, n_features = Z_train.shape
    Z_tr_b = np.column_stack([np.ones(n_samples), Z_train])
    Z_te_b = np.column_stack([np.ones(len(Z_test)), Z_test])

    w = np.zeros(n_features + 1)
    lr = 0.05
    reg = 1e-2
    y_tr_arr = y_train.to_numpy(dtype=float)

    for _ in range(1500):
        logits = np.clip(Z_tr_b @ w, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = (Z_tr_b.T @ (probs - y_tr_arr)) / n_samples
        grad[1:] += reg * w[1:]
        w -= lr * grad

    test_probs = 1.0 / (1.0 + np.exp(-np.clip(Z_te_b @ w, -30.0, 30.0)))
    test_preds = (test_probs >= 0.5).astype(int)

    acc = (test_preds == y_test.to_numpy()).mean()
    majority_class = int(y_train.mean() >= 0.5)
    baseline_acc = (y_test.to_numpy() == majority_class).mean()

    strat_ret = np.where(test_preds == 1, ret_test.to_numpy(), 0.0)
    bh_cum = np.exp(ret_test.to_numpy().sum()) - 1.0
    strat_cum = np.exp(strat_ret.sum()) - 1.0

    print(f"Symbol        : {symbol} ({X_test.index[0].date()} to {X_test.index[-1].date()}, N_test={len(X_test)})")
    print(f"Test Accuracy : {acc:.2%} (Train-majority baseline: {baseline_acc:.2%})")
    print(f"Buy & Hold Ret: {bh_cum:+.2%} | Long/Flat Signal Ret (gross): {strat_cum:+.2%}")


if __name__ == "__main__":
    run_experiment(symbol="SPY", start_date="2012-01-01", test_frac=0.25)