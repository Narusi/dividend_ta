"""
Integration test: Full portfolio workflow.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dividend_ta as dt


def test_full_workflow():
    """
    Test: User has price data for 3 assets, generates signals,
    calculates portfolio weights, and computes performance stats.
    """
    # === SETUP: Simulate user's price data ===
    np.random.seed(42)
    n_days = 252
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")

    close_df = pd.DataFrame(
        {
            "AAPL": 100 + np.cumsum(np.random.randn(n_days) * 2),
            "MSFT": 200 + np.cumsum(np.random.randn(n_days) * 3),
            "GOOG": 150 + np.cumsum(np.random.randn(n_days) * 2.5),
        },
        index=dates,
    )

    # === STEP 1: Calculate indicators for each ticker ===
    indicators_by_ticker = {}
    for ticker in close_df.columns:
        indicators = dt.calculate_all_indicators(
            close_df[ticker],
            rsi_window=14,
            bb_window=20,
            ma_windows={"ma50": 50, "ma100": 100},
        )
        indicators_by_ticker[ticker] = indicators

    # Verify indicators are present
    for ticker in close_df.columns:
        assert "rsi" in indicators_by_ticker[ticker]
        assert "macd" in indicators_by_ticker[ticker]
        assert "bb_upper" in indicators_by_ticker[ticker]

    # === STEP 2: Generate signals for each ticker ===
    signals_df = dt.signals_dataframe(
        close_df,
        signal_types=["macd", "rsi", "bollinger"],
    )

    assert signals_df.shape[1] == 9  # 3 tickers * 3 signals
    assert (signals_df.dtypes == bool).all()

    # === STEP 3: Calculate signal scores ===
    signal_scores = {}
    for ticker in close_df.columns:
        score = dt.signal_score(close_df[ticker])
        signal_scores[ticker] = score

    latest_scores = pd.Series(
        {ticker: score.iloc[-1] for ticker, score in signal_scores.items()}
    )

    assert (-3 <= latest_scores).all() and (latest_scores <= 3).all()

    # === STEP 4: Calculate portfolio weights (3 methods) ===
    returns = close_df.pct_change().dropna()

    # Method 1: Equal weight
    w_equal = dt.equal_weight(close_df.columns)
    assert np.isclose(w_equal.sum(), 1.0)

    # Method 2: Signal-based
    w_signal = dt.signal_weight(latest_scores, method="linear")
    assert np.isclose(w_signal.sum(), 1.0)

    # Method 3: Sharpe-optimized
    w_sharpe = dt.max_sharpe_weights(returns)
    assert np.isclose(w_sharpe.sum(), 1.0)

    # === STEP 5: Simulate portfolio performance ===
    # Equal-weight portfolio
    port_ret_equal = returns @ w_equal
    equity_equal = (1 + port_ret_equal).cumprod() * 10000

    # Signal-weighted portfolio
    port_ret_signal = returns @ w_signal
    equity_signal = (1 + port_ret_signal).cumprod() * 10000

    # Sharpe-optimized portfolio
    port_ret_sharpe = returns @ w_sharpe
    equity_sharpe = (1 + port_ret_sharpe).cumprod() * 10000

    # === STEP 6: Compute performance statistics ===
    stats_equal = dt.portfolio_stats(equity_equal)
    stats_signal = dt.portfolio_stats(equity_signal)
    stats_sharpe = dt.portfolio_stats(equity_sharpe)

    # All should have required keys
    for stats in [stats_equal, stats_signal, stats_sharpe]:
        assert "total_return" in stats
        assert "cagr" in stats
        assert "annual_volatility" in stats
        assert "sharpe_ratio" in stats
        assert "max_drawdown" in stats

    # Sharpe-optimized should have higher Sharpe ratio (on average)
    assert stats_sharpe["sharpe_ratio"] >= stats_equal["sharpe_ratio"] - 0.5


def test_batch_processing_multiple_assets():
    """Test processing 10 assets at once."""
    np.random.seed(123)
    n_tickers = 10
    n_days = 100

    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    tickers = [f"TICK{i}" for i in range(n_tickers)]

    # Generate synthetic price data
    close_df = pd.DataFrame(
        {ticker: 100 + np.cumsum(np.random.randn(n_days) * 1.5) for ticker in tickers},
        index=dates,
    )

    # === Batch processing ===
    # All signals at once
    signals = dt.signals_dataframe(close_df)
    assert signals.shape[1] == n_tickers * 3  # 3 default signal types

    # All weights
    returns = close_df.pct_change().dropna()
    weights = dt.max_sharpe_weights(returns)
    assert len(weights) == n_tickers
    assert np.isclose(weights.sum(), 1.0)

    # Rebalance monthly
    weights_history = dt.rebalance_portfolio(
        close_df,
        weight_func=dt.max_sharpe_weights,
        rebalance_freq="BME",
    )
    assert weights_history.shape[0] == len(close_df)
    assert weights_history.shape[1] == n_tickers


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
