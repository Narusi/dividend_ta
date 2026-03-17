"""
Portfolio weight calculations and helpers.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def equal_weight(tickers, **kwargs) -> np.ndarray:
    """
    Equal-weight portfolio (1/N).

    Args:
        tickers: List of ticker symbols, pandas Index, DataFrame, or integer length.
                 If DataFrame (e.g., returns), uses number of columns.
        **kwargs: Ignored; allows use with rebalance_portfolio.

    Returns:
        Numpy array with equal weights (sum=1).
    """
    if isinstance(tickers, int):
        n = tickers
    elif isinstance(tickers, (list, tuple)):
        n = len(tickers)
    elif hasattr(tickers, "shape"):  # DataFrame, Series, Index, or array-like
        if len(tickers.shape) > 1:
            # 2D (DataFrame)
            n = tickers.shape[1]
        else:
            # 1D (Series, Index, or 1D array)
            n = tickers.shape[0]
    else:
        # Handle any other sequence
        n = len(tickers)
    return np.ones(n) / n


def signal_weight(
    signals: pd.Series,
    method: str = "linear",
    floor_weight: float = 0.0,
    ceil_weight: float = 1.0,
) -> np.ndarray:
    """
    Convert signal strength to portfolio weights.

    Args:
        signals: Series of signal scores (e.g., -3 to +3).
        method: "linear" - scores directly, "softmax" - exponential smoothing.
        floor_weight: Minimum weight per asset (default 0, allow zero).
        ceil_weight: Maximum weight per asset (default 1.0, allow 100%).

    Returns:
        Numpy array of weights (sum=1).
    """
    if signals.empty:
        raise ValueError("signals cannot be empty")

    if method == "linear":
        # Shift to [0, inf), then scale
        w = signals.values - signals.min() + 1.0
    elif method == "softmax":
        # Exponential scaling
        exp_sig = np.exp(signals.values / signals.std())
        w = exp_sig
    else:
        raise ValueError(f"method must be 'linear' or 'softmax', got {method}")

    # Clip to [floor, ceil]
    w = np.clip(w, floor_weight, ceil_weight)

    # Normalise to sum to 1
    w = w / w.sum()

    return w


def max_sharpe_weights(
    returns: pd.DataFrame,
    risk_free: float = 0.05 / 252,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> np.ndarray:
    """
    Maximise Sharpe ratio via mean-variance optimisation.

    Args:
        returns: DataFrame of daily returns (columns = tickers).
        risk_free: Risk-free rate (annualised, default 5%/252 days).
        min_weight: Minimum weight per asset (default 0, allow zero).
        max_weight: Maximum weight per asset (default 1.0).

    Returns:
        Numpy array of optimal weights.
    """
    if returns.empty:
        raise ValueError("returns cannot be empty")

    n = returns.shape[1]
    mean_ret = returns.mean().values
    cov = returns.cov().values

    def neg_sharpe(w):
        port_ret = w @ mean_ret
        port_risk = np.sqrt(w @ cov @ w)
        return -(port_ret - risk_free) / (port_risk + 1e-10)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(min_weight, max_weight)] * n
    w0 = np.ones(n) / n

    result = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 1000},
    )

    return result.x if result.success else w0


def min_variance_weights(
    returns: pd.DataFrame,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> np.ndarray:
    """
    Minimise portfolio variance.

    Args:
        returns: DataFrame of daily returns.
        min_weight, max_weight: Weight bounds.

    Returns:
        Numpy array of optimal weights.
    """
    if returns.empty:
        raise ValueError("returns cannot be empty")

    n = returns.shape[1]
    cov = returns.cov().values

    def variance(w):
        return w @ cov @ w

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(min_weight, max_weight)] * n
    w0 = np.ones(n) / n

    result = minimize(
        variance,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    return result.x if result.success else w0


def portfolio_stats(
    equity_series: pd.Series,
    risk_free_annual: float = 0.05,
) -> dict:
    """
    Calculate portfolio performance statistics.

    Args:
        equity_series: Time series of portfolio values.
        risk_free_annual: Annual risk-free rate (default 5%).

    Returns:
        Dictionary with keys: total_return, cagr, annual_volatility,
                              sharpe_ratio, max_drawdown
    """
    if equity_series.empty:
        raise ValueError("equity_series cannot be empty")

    # Total return
    total_ret = equity_series.iloc[-1] / equity_series.iloc[0] - 1

    # CAGR
    n_years = len(equity_series) / 252
    cagr = (equity_series.iloc[-1] / equity_series.iloc[0]) ** (1 / n_years) - 1

    # Volatility
    returns = equity_series.pct_change().dropna()
    annual_vol = returns.std() * np.sqrt(252)

    # Sharpe
    annual_ret = returns.mean() * 252
    sharpe = (annual_ret - risk_free_annual) / (annual_vol + 1e-10)

    # Max drawdown
    rolling_max = equity_series.cummax()
    drawdown = (equity_series - rolling_max) / rolling_max
    max_dd = drawdown.min()

    return {
        "total_return": total_ret,
        "cagr": cagr,
        "annual_volatility": annual_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
    }


def rebalance_portfolio(
    close_df: pd.DataFrame,
    weight_func,
    rebalance_freq: str = "BME",
    **weight_kwargs,
) -> pd.DataFrame:
    """
    Time-varying portfolio weights via periodic rebalancing.

    Args:
        close_df: DataFrame of close prices (columns = tickers, index = dates).
        weight_func: Function(returns_df) -> weights array. E.g., max_sharpe_weights.
        rebalance_freq: Pandas frequency string (default "BME" = business month end).
        **weight_kwargs: Additional arguments passed to weight_func.

    Returns:
        DataFrame with portfolio weights over time (columns = tickers).
        Index matches close_df (first row is NaN as no returns available).
    """
    if close_df.empty:
        raise ValueError("close_df cannot be empty")

    tickers = close_df.columns
    returns = close_df.pct_change().dropna()
    rebalance_dates = pd.date_range(returns.index[0], returns.index[-1], freq=rebalance_freq)

    # Initialize with close_df index so output length matches input
    weights_history = pd.DataFrame(
        index=close_df.index,
        columns=tickers,
        dtype=float,
    )

    current_w = np.ones(len(tickers)) / len(tickers)

    # Skip first date (no returns data)
    for date in returns.index:
        if date in rebalance_dates or weights_history.loc[:date].iloc[1:].isna().all().all():
            # Rebalance: use data up to this date
            past_returns = returns.loc[:date]
            if len(past_returns) >= 20:  # Need minimum history
                try:
                    current_w = weight_func(past_returns, **weight_kwargs)
                except Exception:
                    # Fall back to equal weight if optimisation fails
                    current_w = np.ones(len(tickers)) / len(tickers)

        weights_history.loc[date] = current_w

    return weights_history
