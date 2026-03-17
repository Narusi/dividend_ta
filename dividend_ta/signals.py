"""
Signal generation from technical indicators.

Returns boolean DataFrames indicating buy/sell signals per ticker/date.
"""

import pandas as pd
import numpy as np
from . import indicators


def macd_buy_signal(
    close_prices: pd.Series,
    short_window: int = 12,
    long_window: int = 26,
    signal_window: int = 9,
) -> pd.Series:
    """
    MACD-based buy signal.

    Signal triggered when:
    - MACD crosses above signal line, OR
    - Signal line crosses above 0 AND MACD is bullish

    Args:
        close_prices: Close price series.
        short_window, long_window, signal_window: MACD parameters.

    Returns:
        Boolean series (True = buy signal on that day).
    """
    macd, signal, _ = indicators.calculate_macd(
        close_prices,
        short_window=short_window,
        long_window=long_window,
        signal_window=signal_window,
    )

    # MACD crosses above signal line
    crossover = (macd > signal) & (macd.shift(1) <= signal.shift(1))

    # Signal crosses above 0 while bullish (MACD > signal)
    signal_bullish = (signal > 0) & (signal.shift(1) <= 0) & (macd > signal)

    # Signal was below 0 in past 5 days
    signal_recently_low = (
        (signal.shift(1) <= 0)
        | (signal.shift(2) <= 0)
        | (signal.shift(3) <= 0)
        | (signal.shift(4) <= 0)
        | (signal.shift(5) <= 0)
    )

    return crossover | (signal_bullish & signal_recently_low)


def rsi_buy_signal(close_prices: pd.Series, window: int = 14) -> pd.Series:
    """
    RSI-based buy signal.

    Signal triggered when RSI crosses above 30 after being oversold.

    Args:
        close_prices: Close price series.
        window: RSI window (default 14).

    Returns:
        Boolean series (True = buy signal).
    """
    rsi = indicators.calculate_rsi(close_prices, window=window)

    # RSI crosses above 30
    crosses_30 = (rsi >= 30) & (rsi.shift(1) < 30)

    # RSI was oversold (< 30) in past 5 days
    was_oversold = rsi.rolling(window=5).max().shift(1) < 30

    return crosses_30 & was_oversold


def bollinger_buy_signal(
    close_prices: pd.Series,
    window: int = 20,
    num_std_dev: float = 2.0,
) -> pd.Series:
    """
    Bollinger Bands buy signal.

    Signal triggered when price crosses above lower band (after touching/crossing below).

    Args:
        close_prices: Close price series.
        window, num_std_dev: Bollinger Bands parameters.

    Returns:
        Boolean series (True = buy signal).
    """
    _, upper, lower = indicators.calculate_bollinger_bands(
        close_prices,
        window=window,
        num_std_dev=num_std_dev,
    )

    # Price crosses above lower band
    return (close_prices > lower) & (close_prices.shift(1) <= lower.shift(1))


def ma_golden_cross_signal(
    close_prices: pd.Series,
    short_window: int = 50,
    long_window: int = 100,
) -> pd.Series:
    """
    Golden Cross / MA crossover signal.

    Signal when short MA crosses above long MA.

    Args:
        close_prices: Close price series.
        short_window: Short MA window (default 50).
        long_window: Long MA window (default 100).

    Returns:
        Boolean series (True = buy signal).
    """
    ma_short = indicators.calculate_moving_average(
        close_prices, window=short_window, method="sma"
    )
    ma_long = indicators.calculate_moving_average(
        close_prices, window=long_window, method="sma"
    )

    return (ma_short > ma_long) & (ma_short.shift(1) <= ma_long.shift(1))


def price_above_ma_signal(
    close_prices: pd.Series,
    ma_window: int = 50,
) -> pd.Series:
    """
    Price crosses above moving average signal.

    Args:
        close_prices: Close price series.
        ma_window: MA window (default 50).

    Returns:
        Boolean series (True = buy signal).
    """
    ma = indicators.calculate_moving_average(
        close_prices, window=ma_window, method="sma"
    )

    return (close_prices > ma) & (close_prices.shift(1) <= ma.shift(1))


def composite_signal(
    close_prices: pd.Series,
    high_prices: pd.Series = None,
    low_prices: pd.Series = None,
    use_macd: bool = True,
    use_rsi: bool = True,
    use_bollinger: bool = True,
    use_ma_cross: bool = True,
    required_conditions: int = 2,
) -> pd.Series:
    """
    Composite buy signal combining multiple conditions.

    Returns True when at least N conditions are met (default 2).

    Args:
        close_prices: Close price series.
        high_prices, low_prices: For additional indicators (optional).
        use_macd, use_rsi, use_bollinger, use_ma_cross: Enable/disable signals.
        required_conditions: Minimum number of conditions to trigger (default 2).

    Returns:
        Boolean series (True = composite buy signal).
    """
    conditions = []

    if use_macd:
        conditions.append(macd_buy_signal(close_prices))
    if use_rsi:
        conditions.append(rsi_buy_signal(close_prices))
    if use_bollinger:
        conditions.append(bollinger_buy_signal(close_prices))
    if use_ma_cross:
        conditions.append(ma_golden_cross_signal(close_prices))

    if not conditions:
        raise ValueError("At least one signal type must be enabled")

    if required_conditions > len(conditions):
        raise ValueError(
            f"required_conditions ({required_conditions}) > available conditions ({len(conditions)})"
        )

    # Count conditions met per row
    combined = pd.concat(conditions, axis=1).astype(int).sum(axis=1)
    return combined >= required_conditions


def signal_score(
    close_prices: pd.Series,
    rsi_window: int = 14,
    macd_short: int = 12,
    macd_long: int = 26,
) -> pd.Series:
    """
    Composite score (-3 to +3) based on multiple indicators.

    Returns a numeric score: positive = bullish, negative = bearish.

    Args:
        close_prices: Close price series.
        rsi_window: RSI window.
        macd_short, macd_long: MACD parameters.

    Returns:
        Integer series with scores in [-3, 3].
    """
    rsi = indicators.calculate_rsi(close_prices, window=rsi_window)
    macd, signal, _ = indicators.calculate_macd(
        close_prices,
        short_window=macd_short,
        long_window=macd_long,
    )

    score = pd.Series(0, index=close_prices.index)

    # RSI component
    score[rsi < 30] += 1  # Oversold
    score[rsi > 70] -= 1  # Overbought

    # MACD component
    score[macd > signal] += 1  # Bullish
    score[macd < signal] -= 1  # Bearish

    # Trend component (price vs 100-day MA)
    ma100 = indicators.calculate_moving_average(close_prices, window=100, method="sma")
    score[close_prices > ma100] += 1  # Above long-term trend
    score[close_prices < ma100] -= 1  # Below long-term trend

    return score


def signals_dataframe(
    close_df: pd.DataFrame,
    signal_types: list = None,
) -> pd.DataFrame:
    """
    Generate signals for multiple tickers (columns) at once.

    Args:
        close_df: DataFrame with ticker symbols as columns, dates as index.
        signal_types: List of signal names to calculate.
                     Options: "macd", "rsi", "bollinger", "ma_cross", "composite"
                     Default: ["macd", "rsi", "bollinger"]

    Returns:
        DataFrame with signal indicator columns for each ticker+signal combo.
    """
    if close_df.empty:
        raise ValueError("close_df cannot be empty")

    if signal_types is None:
        signal_types = ["macd", "rsi", "bollinger"]

    results = {}

    for ticker in close_df.columns:
        close = close_df[ticker]

        for sig_type in signal_types:
            col_name = f"{ticker}_{sig_type}"

            if sig_type == "macd":
                results[col_name] = macd_buy_signal(close)
            elif sig_type == "rsi":
                results[col_name] = rsi_buy_signal(close)
            elif sig_type == "bollinger":
                results[col_name] = bollinger_buy_signal(close)
            elif sig_type == "ma_cross":
                results[col_name] = ma_golden_cross_signal(close)
            elif sig_type == "composite":
                results[col_name] = composite_signal(close)
            else:
                raise ValueError(f"Unknown signal type: {sig_type}")

    return pd.DataFrame(results)
