# dividend_ta

A lightweight, composable technical analysis library for portfolio construction and trading signal generation.

**Focus:** Indicator quality and signal robustness. User provides price data; library handles calculations.

## Features

- **Indicators:** MACD, RSI, Bollinger Bands, Moving Averages, ATR
- **Signals:** Individual + composite buy signals based on multiple conditions
- **Portfolio:** Weight optimization (Sharpe, min-variance), rebalancing, performance stats
- **Clean API:** Import what you need; no side effects on import

## Installation

```bash
pip install -e .
```

## Quick Start

```python
import pandas as pd
import dividend_ta as dt

# Assume you have price data
close_prices = pd.Series([...])  # Your close prices

# Calculate indicators
rsi = dt.calculate_rsi(close_prices)
macd, signal, hist = dt.calculate_macd(close_prices)
middle, upper, lower = dt.calculate_bollinger_bands(close_prices)

# Generate signals
buy_signal = dt.rsi_buy_signal(close_prices)
composite = dt.composite_signal(close_prices, required_conditions=2)

# Portfolio weights
returns = close_prices.pct_change()
weights = dt.max_sharpe_weights(returns)

# Portfolio stats
equity = (1 + returns).cumprod() * 10000
stats = dt.portfolio_stats(equity)
print(stats)
```

## API Overview

### Indicators

- `calculate_macd(close, short_window=12, long_window=26, signal_window=9)`
- `calculate_rsi(close, window=14)`
- `calculate_bollinger_bands(close, window=20, num_std_dev=2.0)`
- `calculate_moving_average(close, window=20, method="sma")`
- `calculate_atr(high, low, close, window=14)`
- `calculate_all_indicators(close, high=None, low=None, ...)`

### Signals

- `macd_buy_signal(close, ...)`
- `rsi_buy_signal(close, ...)`
- `bollinger_buy_signal(close, ...)`
- `ma_golden_cross_signal(close, ...)`
- `price_above_ma_signal(close, ...)`
- `composite_signal(close, use_macd=True, use_rsi=True, ..., required_conditions=2)`
- `signal_score(close)` — Returns -3 to +3 composite score
- `signals_dataframe(close_df, signal_types=["macd", "rsi", "bollinger"])` — Batch signals for multiple tickers

### Portfolio

- `equal_weight(tickers)` — 1/N allocation
- `signal_weight(signals, method="linear")` — Weights from signal scores
- `max_sharpe_weights(returns, risk_free=0.05/252)` — Optimize Sharpe ratio
- `min_variance_weights(returns)` — Minimize portfolio variance
- `portfolio_stats(equity_series, risk_free_annual=0.05)` — Return, volatility, Sharpe, max drawdown
- `rebalance_portfolio(close_df, weight_func, rebalance_freq="BME")`

## Usage Patterns

### Single Ticker Analysis

```python
# Indicator analysis on one ticker
rsi = dt.calculate_rsi(df['AAPL'])
buy = dt.rsi_buy_signal(df['AAPL'])
score = dt.signal_score(df['AAPL'])
```

### Multiple Tickers (Batch)

```python
# All tickers in one DataFrame (columns = tickers, index = dates)
close_df = pd.DataFrame({'AAPL': [...], 'MSFT': [...], 'GOOG': [...]})

# Generate all signals
signals = dt.signals_dataframe(close_df, signal_types=["macd", "rsi", "bollinger"])
print(signals)  # Columns: AAPL_macd, AAPL_rsi, AAPL_bollinger, ...
```

### Portfolio Construction

```python
# Optimize weights from historical returns
returns = close_df.pct_change().dropna()
weights = dt.max_sharpe_weights(returns)

# Or from signal scores
scores = pd.Series({ticker: dt.signal_score(close_df[ticker]).iloc[-1]
                    for ticker in close_df.columns})
weights = dt.signal_weight(scores)

# Backtest with rebalancing
weights_history = dt.rebalance_portfolio(
    close_df,
    weight_func=dt.max_sharpe_weights,
    rebalance_freq="BME"  # Monthly
)
```

## Testing

```bash
pytest tests/ -v
```

All functions have unit tests covering:
- Happy path (valid inputs)
- Edge cases (empty data, extreme values)
- Validation (parameter ranges)
- Mathematical properties (e.g., RSI ∈ [0, 100])

## Design Principles

1. **No side effects on import** — Import functions without triggering downloads or I/O
2. **User provides data** — Library does NOT download prices, assumes input is clean
3. **Vectorised operations** — Use pandas/numpy vectorization over loops where possible
4. **Input validation** — Catch errors early with clear messages
5. **Composable** — Functions combine cleanly; no hidden state
6. **Sensible defaults** — Functions work with minimal arguments; customize as needed

## Known Limitations

- No machine learning models (the original script had ARIMA/ML; these were removed as out-of-scope for a TA library)
- No portfolio backtesting framework (just weight calculation + stats)
- Performance optimizations for 10k+ ticker portfolios not implemented
- No caching of indicator calculations

## Version

0.1.0

## License

MIT
