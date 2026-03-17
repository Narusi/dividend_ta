"""
Unit tests for signal generation.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dividend_ta as dt


@pytest.fixture
def sample_price_series():
    """Sample price series."""
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(252) * 2)
    dates = pd.date_range("2023-01-01", periods=252, freq="D")
    return pd.Series(prices, index=dates)


@pytest.fixture
def mock_trend_data():
    """Mock price series with clear trend."""
    dates = pd.date_range("2023-01-01", periods=252, freq="D")

    # Create clear uptrend then downtrend
    prices = np.concatenate([
        np.linspace(100, 150, 126),  # Uptrend
        np.linspace(150, 100, 126),  # Downtrend
    ])

    return pd.Series(prices, index=dates)


def test_macd_signal_returns_boolean(sample_price_series):
    """Test MACD signal returns boolean series."""
    signal = dt.macd_buy_signal(sample_price_series)

    assert len(signal) == len(sample_price_series)
    assert signal.dtype == bool


def test_rsi_signal_returns_boolean(sample_price_series):
    """Test RSI signal returns boolean series."""
    signal = dt.rsi_buy_signal(sample_price_series)

    assert len(signal) == len(sample_price_series)
    assert signal.dtype == bool


def test_rsi_signal_with_volatility(sample_price_series):
    """Test RSI signal on volatile data."""
    signal = dt.rsi_buy_signal(sample_price_series, window=14)

    # Should have some signals due to volatility
    # (actual triggers depend on the random data, so just check it's boolean)
    assert signal.dtype == bool
    assert len(signal) == len(sample_price_series)


def test_bollinger_signal_returns_boolean(sample_price_series):
    """Test Bollinger Bands signal returns boolean."""
    signal = dt.bollinger_buy_signal(sample_price_series)

    assert len(signal) == len(sample_price_series)
    assert signal.dtype == bool


def test_ma_golden_cross_returns_boolean(sample_price_series):
    """Test MA crossover signal returns boolean."""
    signal = dt.ma_golden_cross_signal(sample_price_series)

    assert len(signal) == len(sample_price_series)
    assert signal.dtype == bool


def test_price_above_ma_signal(sample_price_series):
    """Test price-above-MA signal."""
    signal = dt.price_above_ma_signal(sample_price_series, ma_window=50)

    assert len(signal) == len(sample_price_series)
    assert signal.dtype == bool


def test_composite_signal_default(sample_price_series):
    """Test composite signal with defaults."""
    signal = dt.composite_signal(sample_price_series)

    assert len(signal) == len(sample_price_series)
    assert signal.dtype == bool


def test_composite_signal_custom_required(sample_price_series):
    """Test composite signal with custom requirements."""
    sig1 = dt.composite_signal(sample_price_series, required_conditions=1)
    sig2 = dt.composite_signal(sample_price_series, required_conditions=2)
    sig3 = dt.composite_signal(sample_price_series, required_conditions=3)

    # More required conditions = fewer signals
    count1 = sig1.sum()
    count2 = sig2.sum()
    count3 = sig3.sum()

    assert count1 >= count2 >= count3


def test_composite_signal_disable_some(sample_price_series):
    """Test disabling signal types."""
    sig_all = dt.composite_signal(
        sample_price_series,
        use_macd=True,
        use_rsi=True,
        use_bollinger=True,
        use_ma_cross=True,
        required_conditions=1,
    )

    sig_only_rsi = dt.composite_signal(
        sample_price_series,
        use_rsi=True,
        use_macd=False,
        use_bollinger=False,
        use_ma_cross=False,
        required_conditions=1,
    )

    # Single signal type should have fewer triggers than all combined
    assert sig_only_rsi.sum() <= sig_all.sum()


def test_composite_signal_validation(sample_price_series):
    """Test composite signal parameter validation."""
    # All signals disabled
    with pytest.raises(ValueError):
        dt.composite_signal(
            sample_price_series,
            use_macd=False,
            use_rsi=False,
            use_bollinger=False,
            use_ma_cross=False,
        )

    # More required than available
    with pytest.raises(ValueError):
        dt.composite_signal(sample_price_series, required_conditions=10)


def test_signal_score_range(sample_price_series):
    """Test signal score is in expected range."""
    score = dt.signal_score(sample_price_series)

    assert len(score) == len(sample_price_series)
    # Score should be in [-3, 3]
    assert (score >= -3).all()
    assert (score <= 3).all()


def test_signal_score_trends(mock_trend_data):
    """Test signal score reflects trends."""
    score = dt.signal_score(mock_trend_data)

    # Uptrend portion should have higher average score than downtrend
    uptrend_score = score.iloc[50:120].mean()
    downtrend_score = score.iloc[150:220].mean()

    assert uptrend_score > downtrend_score


def test_signals_dataframe_basic():
    """Test signals_dataframe with multiple tickers."""
    dates = pd.date_range("2023-01-01", periods=100, freq="D")

    # Create price data for 3 tickers
    prices = pd.DataFrame(
        {
            "AAPL": 100 + np.cumsum(np.random.randn(100) * 1),
            "MSFT": 200 + np.cumsum(np.random.randn(100) * 1.5),
            "GOOG": 150 + np.cumsum(np.random.randn(100) * 1.2),
        },
        index=dates,
    )

    signals_df = dt.signals_dataframe(prices, signal_types=["rsi"])

    assert "AAPL_rsi" in signals_df.columns
    assert "MSFT_rsi" in signals_df.columns
    assert "GOOG_rsi" in signals_df.columns
    assert len(signals_df) == len(prices)


def test_signals_dataframe_multiple_types():
    """Test signals_dataframe with multiple signal types."""
    dates = pd.date_range("2023-01-01", periods=100, freq="D")

    prices = pd.DataFrame(
        {
            "A": 100 + np.cumsum(np.random.randn(100) * 1),
            "B": 100 + np.cumsum(np.random.randn(100) * 1),
        },
        index=dates,
    )

    signals_df = dt.signals_dataframe(
        prices, signal_types=["macd", "rsi", "bollinger"]
    )

    # Should have 2 tickers × 3 signal types = 6 columns
    assert len(signals_df.columns) == 6


def test_signals_dataframe_unknown_type():
    """Test signals_dataframe with unknown signal type."""
    dates = pd.date_range("2023-01-01", periods=100, freq="D")
    prices = pd.DataFrame(
        {"A": 100 + np.cumsum(np.random.randn(100) * 1)},
        index=dates,
    )

    with pytest.raises(ValueError):
        dt.signals_dataframe(prices, signal_types=["unknown"])


def test_signals_dataframe_empty():
    """Test signals_dataframe with empty input."""
    with pytest.raises(ValueError):
        dt.signals_dataframe(pd.DataFrame(dtype=float))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
