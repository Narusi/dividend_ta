"""
Technical indicator calculations for financial time series.

All functions accept pandas Series or DataFrames with datetime index.
Returns Series or DataFrame with same index and NaN for insufficient data.
"""

import numpy as np
import pandas as pd


def calculate_macd(
    close_prices: pd.Series,
    short_window: int = 12,
    long_window: int = 26,
    signal_window: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Moving Average Convergence Divergence (MACD).

    Args:
        close_prices: Close price series.
        short_window: EMA span for short term (default 12).
        long_window: EMA span for long term (default 26).
        signal_window: EMA span for signal line (default 9).

    Returns:
        (macd_line, signal_line, histogram)
        - macd_line: MACD = short_EMA - long_EMA
        - signal_line: EMA of MACD
        - histogram: MACD - Signal_line
    """
    if close_prices.empty:
        raise ValueError("close_prices cannot be empty")

    short_ema = close_prices.ewm(span=short_window, adjust=False).mean()
    long_ema = close_prices.ewm(span=long_window, adjust=False).mean()
    macd_line = short_ema - long_ema
    signal_line = macd_line.ewm(span=signal_window, adjust=False).mean()
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


def calculate_rsi(close_prices: pd.Series, window: int = 14) -> pd.Series:
    """
    Relative Strength Index (RSI).

    Measures momentum on scale 0–100. Values > 70 = overbought, < 30 = oversold.

    Args:
        close_prices: Close price series.
        window: Lookback period (default 14).

    Returns:
        RSI series (0–100).
    """
    if close_prices.empty:
        raise ValueError("close_prices cannot be empty")
    if window < 2:
        raise ValueError("window must be >= 2")

    delta = close_prices.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.rolling(window=window, min_periods=1).mean()
    avg_loss = loss.rolling(window=window, min_periods=1).mean()

    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    return rsi


def calculate_bollinger_bands(
    close_prices: pd.Series,
    window: int = 20,
    num_std_dev: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Bollinger Bands.

    Args:
        close_prices: Close price series.
        window: Rolling window (default 20).
        num_std_dev: Standard deviations for band width (default 2.0).

    Returns:
        (middle_band, upper_band, lower_band)
        - middle_band: SMA
        - upper_band: SMA + (std * num_std_dev)
        - lower_band: SMA - (std * num_std_dev)
    """
    if close_prices.empty:
        raise ValueError("close_prices cannot be empty")

    middle = close_prices.rolling(window=window).mean()
    std = close_prices.rolling(window=window).std()
    upper = middle + std * num_std_dev
    lower = middle - std * num_std_dev

    return middle, upper, lower


def calculate_moving_average(
    close_prices: pd.Series,
    window: int = 20,
    method: str = "sma",
) -> pd.Series:
    """
    Moving average (SMA or EMA).

    Args:
        close_prices: Close price series.
        window: Lookback window (default 20).
        method: "sma" (simple) or "ema" (exponential).

    Returns:
        Moving average series.
    """
    if close_prices.empty:
        raise ValueError("close_prices cannot be empty")
    if window < 1:
        raise ValueError("window must be >= 1")

    if method.lower() == "sma":
        return close_prices.rolling(window=window).mean()
    elif method.lower() == "ema":
        return close_prices.ewm(span=window, adjust=False).mean()
    else:
        raise ValueError(f"method must be 'sma' or 'ema', got {method}")


def calculate_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    Average True Range (ATR) — volatility measure.

    Args:
        high: High price series.
        low: Low price series.
        close: Close price series.
        window: Lookback window (default 14).

    Returns:
        ATR series.
    """
    if high.empty or low.empty or close.empty:
        raise ValueError("OHLC series cannot be empty")

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=window).mean()

    return atr


def calculate_all_indicators(
    close: pd.Series,
    high: pd.Series = None,
    low: pd.Series = None,
    volume: pd.Series = None,
    macd_params: dict = None,
    rsi_window: int = 14,
    bb_window: int = 20,
    ma_windows: dict = None,
) -> dict:
    """
    Calculate all common indicators at once.

    Args:
        close: Close price series.
        high: High price (optional, for ATR).
        low: Low price (optional, for ATR).
        volume: Volume (optional, not used currently).
        macd_params: dict with keys short_window, long_window, signal_window.
        rsi_window: RSI window (default 14).
        bb_window: Bollinger Bands window (default 20).
        ma_windows: dict with keys like "ma50", "ma100" → window numbers.

    Returns:
        dict with keys: macd, signal, histogram, rsi, bb_middle, bb_upper, bb_lower, ma_*
    """
    if close.empty:
        raise ValueError("close cannot be empty")

    results = {}

    # MACD
    macd_p = macd_params or {}
    macd, signal, hist = calculate_macd(
        close,
        short_window=macd_p.get("short_window", 12),
        long_window=macd_p.get("long_window", 26),
        signal_window=macd_p.get("signal_window", 9),
    )
    results["macd"] = macd
    results["signal"] = signal
    results["histogram"] = hist

    # RSI
    results["rsi"] = calculate_rsi(close, window=rsi_window)

    # Bollinger Bands
    middle, upper, lower = calculate_bollinger_bands(close, window=bb_window)
    results["bb_middle"] = middle
    results["bb_upper"] = upper
    results["bb_lower"] = lower

    # Moving averages
    if ma_windows:
        for name, window in ma_windows.items():
            results[name] = calculate_moving_average(close, window=window, method="sma")

    # ATR (if high/low provided)
    if high is not None and low is not None:
        results["atr"] = calculate_atr(high, low, close)

    return results
