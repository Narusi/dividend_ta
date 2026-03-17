"""
Unit tests for portfolio functions.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dividend_ta as dt


@pytest.fixture
def sample_returns():
    """Sample return series for 3 assets."""
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=252, freq="D")
    returns = pd.DataFrame(
        {
            "AAPL": np.random.randn(252) * 0.02 + 0.0005,
            "MSFT": np.random.randn(252) * 0.018 + 0.0004,
            "GOOG": np.random.randn(252) * 0.022 + 0.0003,
        },
        index=dates,
    )
    return returns


@pytest.fixture
def sample_prices():
    """Sample price series for 3 assets."""
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=252, freq="D")
    prices = pd.DataFrame(
        {
            "AAPL": 100 + np.cumsum(np.random.randn(252) * 2),
            "MSFT": 200 + np.cumsum(np.random.randn(252) * 3),
            "GOOG": 150 + np.cumsum(np.random.randn(252) * 2.5),
        },
        index=dates,
    )
    return prices


def test_equal_weight_list():
    """Test equal weight with list."""
    w = dt.equal_weight(["AAPL", "MSFT", "GOOG"])

    assert len(w) == 3
    np.testing.assert_allclose(w, [1/3, 1/3, 1/3])
    np.testing.assert_allclose(w.sum(), 1.0)


def test_equal_weight_integer():
    """Test equal weight with integer."""
    w = dt.equal_weight(5)

    assert len(w) == 5
    np.testing.assert_allclose(w.sum(), 1.0)


def test_signal_weight_linear():
    """Test signal-based weights (linear method)."""
    signals = pd.Series([1, -1, 2, 0])
    w = dt.signal_weight(signals, method="linear")

    assert len(w) == 4
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w >= 0)


def test_signal_weight_softmax():
    """Test signal-based weights (softmax method)."""
    signals = pd.Series([1.0, -1.0, 2.0, 0.0])
    w = dt.signal_weight(signals, method="softmax")

    assert len(w) == 4
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w >= 0)


def test_signal_weight_bounds():
    """Test weight bounds are respected."""
    signals = pd.Series([1, -1, 2, 0])
    w = dt.signal_weight(signals, method="linear", floor_weight=0.05, ceil_weight=0.5)

    assert np.all(w >= 0.05)
    assert np.all(w <= 0.5)
    assert np.isclose(w.sum(), 1.0)


def test_signal_weight_invalid_method():
    """Test signal weight with invalid method."""
    signals = pd.Series([1, 2, 3])
    with pytest.raises(ValueError):
        dt.signal_weight(signals, method="invalid")


def test_max_sharpe_weights(sample_returns):
    """Test Sharpe-optimized weights."""
    w = dt.max_sharpe_weights(sample_returns)

    assert len(w) == 3
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w >= 0)


def test_max_sharpe_weights_bounds(sample_returns):
    """Test Sharpe weights with bounds."""
    w = dt.max_sharpe_weights(sample_returns, min_weight=0.1, max_weight=0.6)

    assert np.all(w >= 0.1)
    assert np.all(w <= 0.6)
    assert np.isclose(w.sum(), 1.0)


def test_min_variance_weights(sample_returns):
    """Test minimum-variance weights."""
    w = dt.min_variance_weights(sample_returns)

    assert len(w) == 3
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w >= 0)


def test_min_variance_bounds(sample_returns):
    """Test min-var with bounds."""
    w = dt.min_variance_weights(sample_returns, min_weight=0.1, max_weight=0.5)

    assert np.all(w >= 0.1)
    assert np.all(w <= 0.5)
    assert np.isclose(w.sum(), 1.0)


def test_portfolio_stats_basic():
    """Test portfolio statistics calculation."""
    equity = pd.Series(
        [10000, 10100, 10200, 10300, 10400],
        index=pd.date_range("2023-01-01", periods=5, freq="D"),
    )

    stats = dt.portfolio_stats(equity)

    assert "total_return" in stats
    assert "cagr" in stats
    assert "annual_volatility" in stats
    assert "sharpe_ratio" in stats
    assert "max_drawdown" in stats

    # Total return should be positive
    assert stats["total_return"] > 0


def test_portfolio_stats_with_drawdown():
    """Test portfolio stats captures drawdown."""
    # Equity with clear drawdown
    equity = pd.Series(
        [10000, 11000, 10000, 11000, 10000],
        index=pd.date_range("2023-01-01", periods=5, freq="D"),
    )

    stats = dt.portfolio_stats(equity)

    # Max drawdown should be negative and significant
    assert stats["max_drawdown"] < 0
    assert abs(stats["max_drawdown"]) > 0.05  # At least 5% drawdown


def test_rebalance_portfolio(sample_prices):
    """Test portfolio rebalancing."""
    # Create return series
    returns = sample_prices.pct_change().dropna()

    weights_history = dt.rebalance_portfolio(
        sample_prices,
        weight_func=dt.equal_weight,
        rebalance_freq="BME",
    )

    assert len(weights_history) == len(sample_prices)
    assert list(weights_history.columns) == list(sample_prices.columns)

    # Each row should sum to 1
    valid_rows = weights_history[~weights_history.isna().all(axis=1)]
    for idx, row in valid_rows.iterrows():
        if not row.isna().all():
            assert np.isclose(row.sum(), 1.0)


def test_rebalance_with_sharpe(sample_prices):
    """Test rebalancing with Sharpe optimization."""
    weights_history = dt.rebalance_portfolio(
        sample_prices,
        weight_func=dt.max_sharpe_weights,
        rebalance_freq="BME",
    )

    assert len(weights_history) == len(sample_prices)
    # Weights should vary over time due to rebalancing
    weight_changes = weights_history.diff().abs().sum(axis=1)
    assert weight_changes.max() > 0  # Some rebalancing occurred


def test_rebalance_empty():
    """Test rebalance with empty input."""
    with pytest.raises(ValueError):
        dt.rebalance_portfolio(
            pd.DataFrame(dtype=float),
            weight_func=dt.equal_weight,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
