"""
Unit tests for indicator calculations.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add parent to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dividend_ta as dt


@pytest.fixture
def sample_price_series():
    """Sample price series for testing."""
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(252) * 2)
    dates = pd.date_range("2023-01-01", periods=252, freq="D")
    return pd.Series(prices, index=dates)


@pytest.fixture
def sample_ohlc():
    """Sample OHLC data."""
    np.random.seed(42)
    n = 252
    close = 100 + np.cumsum(np.random.randn(n) * 2)
    high = close + np.abs(np.random.randn(n) * 1)
    low = close - np.abs(np.random.randn(n) * 1)
    open_ = close + np.random.randn(n) * 1

    dates = pd.date_range("2023-01-01", periods=n, freq="D")

    return {
        "open": pd.Series(open_, index=dates),
        "high": pd.Series(high, index=dates),
        "low": pd.Series(low, index=dates),
        "close": pd.Series(close, index=dates),
    }


def test_macd_basic(sample_price_series):
    """Test MACD calculation produces series of same length."""
    macd, signal, hist = dt.calculate_macd(sample_price_series)

    assert len(macd) == len(sample_price_series)
    assert len(signal) == len(sample_price_series)
    assert len(hist) == len(sample_price_series)
    assert isinstance(macd, pd.Series)


def test_macd_relationships(sample_price_series):
    """Test MACD properties: histogram = macd - signal."""
    macd, signal, hist = dt.calculate_macd(sample_price_series)

    # Where all three are defined, histogram should equal macd - signal
    valid_idx = ~(macd.isna() | signal.isna() | hist.isna())
    if valid_idx.sum() > 0:
        diff = macd[valid_idx] - signal[valid_idx]
        np.testing.assert_allclose(hist[valid_idx].values, diff.values, rtol=1e-5)


def test_macd_custom_params(sample_price_series):
    """Test MACD with custom parameters."""
    macd1, _, _ = dt.calculate_macd(sample_price_series, short_window=10)
    macd2, _, _ = dt.calculate_macd(sample_price_series, short_window=15)

    # Different parameters should produce different results
    diff = (macd1 - macd2).abs().sum()
    assert diff > 0


def test_rsi_range(sample_price_series):
    """Test RSI stays in [0, 100] range."""
    rsi = dt.calculate_rsi(sample_price_series)

    # After warm-up period, RSI should be in [0, 100]
    valid_rsi = rsi[20:]  # Skip initial NaN
    assert (valid_rsi >= 0).all()
    assert (valid_rsi <= 100).all()


def test_rsi_extreme_values(sample_price_series):
    """Test RSI with extreme price movements."""
    # Monotonic increase → RSI near 100
    increasing = pd.Series(np.arange(1, 100), index=sample_price_series.index[:99])
    rsi_inc = dt.calculate_rsi(increasing, window=14)
    assert rsi_inc.iloc[-1] > 90  # Should be overbought

    # Monotonic decrease → RSI near 0
    decreasing = pd.Series(np.arange(100, 1, -1), index=sample_price_series.index[:99])
    rsi_dec = dt.calculate_rsi(decreasing, window=14)
    assert rsi_dec.iloc[-1] < 10  # Should be oversold


def test_rsi_invalid_window():
    """Test RSI validation."""
    prices = pd.Series([100, 101, 102])
    with pytest.raises(ValueError):
        dt.calculate_rsi(prices, window=1)


def test_rsi_empty():
    """Test RSI with empty input."""
    with pytest.raises(ValueError):
        dt.calculate_rsi(pd.Series(dtype=float))


def test_bollinger_bands_structure(sample_price_series):
    """Test Bollinger Bands output."""
    middle, upper, lower = dt.calculate_bollinger_bands(sample_price_series)

    assert len(middle) == len(sample_price_series)
    assert len(upper) == len(sample_price_series)
    assert len(lower) == len(sample_price_series)


def test_bollinger_bands_order(sample_price_series):
    """Test that upper > middle > lower."""
    middle, upper, lower = dt.calculate_bollinger_bands(sample_price_series)

    # After warm-up, bands should be ordered correctly
    valid_idx = ~(middle.isna() | upper.isna() | lower.isna())
    if valid_idx.sum() > 0:
        assert (upper[valid_idx] >= middle[valid_idx]).all()
        assert (middle[valid_idx] >= lower[valid_idx]).all()


def test_bollinger_bands_width(sample_price_series):
    """Test band width scales with volatility."""
    # High std deviation
    _, upper1, lower1 = dt.calculate_bollinger_bands(
        sample_price_series, window=20, num_std_dev=2
    )
    # Low std deviation
    _, upper2, lower2 = dt.calculate_bollinger_bands(
        sample_price_series, window=20, num_std_dev=1
    )

    width1 = (upper1 - lower1).mean()
    width2 = (upper2 - lower2).mean()

    # Wider bands with higher std dev
    assert width1 > width2


def test_moving_average_sma(sample_price_series):
    """Test SMA calculation."""
    ma = dt.calculate_moving_average(sample_price_series, window=20, method="sma")

    assert len(ma) == len(sample_price_series)
    # SMA at window position should be mean of first window
    expected = sample_price_series.iloc[:20].mean()
    actual = ma.iloc[19]
    assert abs(expected - actual) < 0.01


def test_moving_average_ema(sample_price_series):
    """Test EMA calculation."""
    ema = dt.calculate_moving_average(sample_price_series, window=20, method="ema")

    assert len(ema) == len(sample_price_series)
    assert isinstance(ema, pd.Series)


def test_moving_average_invalid_method(sample_price_series):
    """Test MA with invalid method."""
    with pytest.raises(ValueError):
        dt.calculate_moving_average(sample_price_series, method="invalid")


def test_atr_basic(sample_ohlc):
    """Test ATR calculation."""
    atr = dt.calculate_atr(
        sample_ohlc["high"], sample_ohlc["low"], sample_ohlc["close"]
    )

    assert len(atr) == len(sample_ohlc["close"])
    # ATR should be non-negative (ignoring NaN warm-up period)
    assert (atr.dropna() >= 0).all()


def test_all_indicators(sample_price_series, sample_ohlc):
    """Test batch indicator calculation."""
    results = dt.calculate_all_indicators(
        sample_price_series,
        high=sample_ohlc["high"],
        low=sample_ohlc["low"],
        ma_windows={"ma50": 50, "ma100": 100},
    )

    assert "macd" in results
    assert "signal" in results
    assert "histogram" in results
    assert "rsi" in results
    assert "bb_upper" in results
    assert "bb_lower" in results
    assert "ma50" in results
    assert "ma100" in results
    assert "atr" in results


def test_all_indicators_custom_params(sample_price_series):
    """Test batch indicators with custom parameters."""
    results = dt.calculate_all_indicators(
        sample_price_series,
        macd_params={"short_window": 10, "long_window": 20},
        rsi_window=21,
        bb_window=30,
    )

    assert len(results["rsi"]) == len(sample_price_series)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
