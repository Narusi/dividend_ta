"""
dividend_ta: Technical Analysis for Portfolio Construction

A lightweight, composable library for calculating indicators and generating
trading signals. Assumes user provides price data; focuses on indicator quality
and signal robustness.

Example:
    >>> import pandas as pd
    >>> import dividend_ta as dt
    >>>
    >>> close = pd.Series([100, 101, 102, 103, 104], ...)
    >>>
    >>> # Indicators
    >>> rsi = dt.calculate_rsi(close)
    >>> macd, signal, hist = dt.calculate_macd(close)
    >>>
    >>> # Signals
    >>> buy_signal = dt.rsi_buy_signal(close)
    >>> composite = dt.composite_signal(close)
    >>>
    >>> # Portfolio
    >>> weights = dt.max_sharpe_weights(returns_df)
"""

__version__ = "0.1.0"

# Indicators
from .indicators import (
    calculate_macd,
    calculate_rsi,
    calculate_bollinger_bands,
    calculate_moving_average,
    calculate_atr,
    calculate_all_indicators,
)

# Signals
from .signals import (
    macd_buy_signal,
    rsi_buy_signal,
    bollinger_buy_signal,
    ma_golden_cross_signal,
    price_above_ma_signal,
    composite_signal,
    signal_score,
    signals_dataframe,
)

# Portfolio
from .portfolio import (
    equal_weight,
    signal_weight,
    max_sharpe_weights,
    min_variance_weights,
    portfolio_stats,
    rebalance_portfolio,
)

__all__ = [
    # Indicators
    "calculate_macd",
    "calculate_rsi",
    "calculate_bollinger_bands",
    "calculate_moving_average",
    "calculate_atr",
    "calculate_all_indicators",
    # Signals
    "macd_buy_signal",
    "rsi_buy_signal",
    "bollinger_buy_signal",
    "ma_golden_cross_signal",
    "price_above_ma_signal",
    "composite_signal",
    "signal_score",
    "signals_dataframe",
    # Portfolio
    "equal_weight",
    "signal_weight",
    "max_sharpe_weights",
    "min_variance_weights",
    "portfolio_stats",
    "rebalance_portfolio",
]
