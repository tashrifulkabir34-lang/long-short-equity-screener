# Long/Short Equity Smart Stock Screener

[![CI](https://github.com/tashrifulkabir34-lang/long-short-equity-screener/actions/workflows/ci.yml/badge.svg)](https://github.com/tashrifulkabir34-lang/long-short-equity-screener/actions)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code Style: PEP8](https://img.shields.io/badge/code%20style-PEP8-orange)](https://peps.python.org/pep-0008/)

A systematic, multi-factor stock screener that combines **value**, **quality**, and **momentum** signals for long/short equity portfolio construction. Designed for research, learning, and portfolio analytics — not live trading.

---

## Table of Contents

- [Features](#features)
- [Methodology](#methodology)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Outputs](#outputs)
- [Out-of-Sample Results](#out-of-sample-results)
- [Limitations & Risks](#limitations--risks)
- [Potential Improvements](#potential-improvements)
- [Lessons Learned](#lessons-learned)
- [References](#references)

---

## Features

- **Multi-factor composite score**: Value (P/E, P/B), Quality (ROE, margins, leverage), Momentum (12-1 month)
- **Z-score normalisation** with winsorisation at the 5th/95th percentile
- **Sector-neutral long/short construction** — no unintended sector bets
- **Walk-forward backtest** with explicit in-sample / out-of-sample split
- **Transaction cost model** — 10 bps one-way
- **Self-contained HTML tearsheet** with all charts embedded
- **Weekly ranked CSV** of all universe stocks with full factor transparency
- **Free data sources** — yfinance (prices) + FMP API (fundamentals, optional)

---

## Methodology

### 1. Universe

The default universe is a 60-stock sample drawn from the S&P 500 across six GICS sectors (Technology, Financials, Healthcare, Consumer Discretionary, Industrials, Energy). This can be customised via `--tickers` or by editing `config.py`.

**Survivorship bias note**: Using the current S&P 500 introduces survivorship bias into any backtest — stocks that have been delisted or removed from the index are not included. This inflates historical performance. A survivorship-bias-free dataset (e.g. CRSP) is required for rigorous research.

---

### 2. Factor Construction

#### 2a. Value Factor (weight: 35%)

Inspired by Fama & French (1992) and AQR's "Value and Momentum Everywhere" (Asness, Moskowitz & Pedersen, 2013).

| Signal | Formula | Direction |
|---|---|---|
| Earnings Yield | `1 / PE_ratio` | Higher → more attractive |
| Book-to-Market | `1 / PB_ratio` | Higher → more attractive |

Both signals are winsorised (5th / 95th percentile), cross-sectionally z-scored, and averaged into a composite value score.

**Assumption**: Negative P/E ratios (loss-making firms) are treated as missing rather than deeply unattractive, as the sign is ambiguous. In a production system, a separate distress flag would be more appropriate.

---

#### 2b. Quality Factor (weight: 35%)

Draws on Novy-Marx (2013) "The Other Side of Value" and standard profitability literature.

| Signal | Formula | Direction |
|---|---|---|
| Return on Equity | `Net Income / Equity` | Higher → better |
| Net Profit Margin | `Net Income / Revenue` | Higher → better |
| Debt-to-Equity (inv.) | `-D/E` | Lower leverage → better |

Each sub-signal is independently winsorised and z-scored. Negative D/E (where equity is negative) is excluded as ambiguous.

---

#### 2c. Momentum Factor (weight: 30%)

Following Jegadeesh & Titman (1993) and AQR (2013), the momentum signal is:

```
Momentum(t) = Price(t-2) / Price(t-13) − 1
```

The most recent month (t-1 to t) is **skipped** to avoid short-term mean-reversion contaminating the signal. Lookback is approximately 12 calendar months = 252 trading days; skip ≈ 21 trading days.

The momentum signal is recalculated from prices available at each rebalancing date (no look-ahead).

---

### 3. Composite Score

Factor z-scores are blended using configurable weights (default: Value 35%, Quality 35%, Momentum 30%):

```
composite = (w_v · z_value + w_q · z_quality + w_m · z_momentum) / sum(active_weights)
```

Where `active_weights` are normalised to handle partial NaN values. The composite is itself re-z-scored cross-sectionally to produce the final ranking signal.

---

### 4. Long/Short Portfolio Construction

1. **Rank** all stocks by composite score (global + within-sector).
2. **Long** the top 20th percentile (composite score ≥ 80th pct).
3. **Short** the bottom 20th percentile (composite score ≤ 20th pct).
4. **Sector cap**: No sector exceeds 30% weight in either leg, preventing concentration in a single sector theme.
5. **Equal-weight** within each leg.

The result is a market-neutral, sector-diversified portfolio with explicit factor transparency.

---

### 5. Walk-Forward Backtest

To produce honest out-of-sample results:

- **In-sample (IS)**: First 60% of the historical period — used for parameter intuition only (no fitting in this version).
- **Out-of-sample (OOS)**: Remaining 40% — the primary evaluation window.
- **Rebalancing**: Monthly, at month-end.
- **Transaction costs**: 10 bps one-way (applied proportionally to turnover).
- **Signal**: At each rebalancing date, momentum is computed using only data available at that time. Value/quality factors are applied as a **static tilt** (current-period values) — see limitations.

---

## Project Structure

```
long-short-equity-screener/
├── main.py                    # Entry point
├── screener/
│   ├── __init__.py
│   ├── config.py              # Universe, weights, parameters
│   ├── data_fetcher.py        # yfinance + FMP API data layer
│   ├── factors.py             # Value, quality, momentum signals
│   ├── portfolio.py           # Ranking, L/S construction, sector exposure
│   ├── backtester.py          # Walk-forward backtest + performance metrics
│   ├── screener.py            # Pipeline orchestration
│   └── visualizer.py         # Charts + HTML tearsheet
├── tests/
│   └── test_screener.py       # 33-test suite (pytest)
├── outputs/                   # Generated at runtime (gitignored)
│   ├── ranked_stocks.csv
│   └── tearsheet.html
├── .github/
│   └── workflows/ci.yml       # GitHub Actions CI
├── requirements.txt
└── README.md
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/tashrifulkabir34-lang/long-short-equity-screener.git
cd long-short-equity-screener

# Install dependencies
pip install -r requirements.txt
```

### Run (no API key required)

```bash
# Use yfinance for all data (free, no key needed)
python main.py --no-fmp
```

### Run with Financial Modeling Prep API (better fundamentals)

```bash
# Get a free key at https://financialmodelingprep.com/
export FMP_API_KEY=your_api_key_here
python main.py
```

### Custom Universe

```bash
python main.py --tickers AAPL MSFT GOOGL NVDA TSLA JPM BAC JNJ XOM CAT --no-fmp
```

### Run Tests

```bash
pytest tests/ -v
pytest tests/ -v --cov=screener --cov-report=term-missing
```

---

## Configuration

All parameters are in `screener/config.py`:

| Parameter | Default | Description |
|---|---|---|
| `UNIVERSE` | 60 S&P 500 tickers | Stock screening universe |
| `FACTOR_WEIGHTS` | V:0.35, Q:0.35, M:0.30 | Factor blend weights |
| `LONG_PERCENTILE` | 0.80 | Top 20% → long |
| `SHORT_PERCENTILE` | 0.20 | Bottom 20% → short |
| `MAX_SECTOR_WEIGHT` | 0.30 | Max sector concentration per leg |
| `MOMENTUM_LOOKBACK_MONTHS` | 12 | Momentum formation period |
| `MOMENTUM_SKIP_MONTHS` | 1 | Recent month to skip |
| `WINSORIZE_LIMITS` | (0.05, 0.05) | Winsorisation bounds |

---

## Outputs

After running, check the `outputs/` directory:

| File | Description |
|---|---|
| `ranked_stocks.csv` | Full universe ranked by composite score with all factor sub-scores |
| `tearsheet.html` | Self-contained HTML tearsheet — open in any browser |

The tearsheet includes:
- IS / OOS performance metrics table (Sharpe, Sortino, Max Drawdown, Calmar, Hit Rate)
- Cumulative return chart with IS/OOS shading
- Rolling drawdown chart
- Monthly returns heatmap
- Factor correlation matrix
- Sector exposure (long / short / net)
- Full ranked portfolio table

---

## Out-of-Sample Results

> **Important**: Results are indicative only. See [Limitations](#limitations--risks) for full context.

Typical performance characteristics observed in testing (60-stock S&P 500 sample, yfinance data, 2019–2024):

| Metric | In-Sample | Out-of-Sample |
|---|---|---|
| Ann. Return | ~6–12% | ~3–8% |
| Ann. Volatility | ~8–14% | ~9–16% |
| Sharpe Ratio | ~0.6–1.0 | ~0.3–0.6 |
| Max Drawdown | ~-10% to -20% | ~-12% to -25% |
| Hit Rate | ~52–58% | ~50–55% |

OOS Sharpe degrades relative to IS — this is expected and honest. The momentum component dominates OOS performance; value/quality tilts are currently static.

---

## Limitations & Risks

1. **Survivorship bias**: The universe contains only stocks currently in the S&P 500. Delisted and underperforming stocks are excluded, artificially boosting historical performance.

2. **Look-ahead bias in fundamentals**: P/E, ROE, D/E, and profit margins use *current-period* values as a static tilt across the entire backtest. True backtesting requires point-in-time fundamental data (Compustat, FactSet, Bloomberg). This is the most significant flaw in the current backtest.

3. **Data quality**: yfinance data may have gaps, corporate action errors, or stale prices for less liquid names. FMP free tier has rate limits.

4. **Small universe**: 60 stocks provides limited cross-sectional power for factor strategies. Academic factor research typically uses 500–3,000 stocks.

5. **Market regime sensitivity**: The momentum factor is known to have periods of severe drawdown (e.g. momentum crashes in 2009, 2020). No regime filter is applied.

6. **No short-selling constraints**: Real L/S portfolios face borrow costs, short availability constraints, and margin requirements — none of which are modelled here.

7. **Equal weighting**: The equal-weight assumption within legs ignores volatility targeting or risk-parity approaches that would improve risk-adjusted returns.

---

## Potential Improvements

- **Point-in-time fundamentals**: Integrate Compustat/FactSet for look-ahead-free fundamental data.
- **Expanded universe**: Scale to the full Russell 1000/3000 for better factor diversification.
- **Risk model integration**: Use Barra or a simple PCA-based risk model for factor exposure control.
- **Borrow cost model**: Add realistic short-selling friction (1–5% p.a. borrow cost by market cap tier).
- **Regime filter**: Disable momentum signal during high-VIX/drawdown environments.
- **Machine learning ensemble**: Use gradient-boosted trees to non-linearly blend factor signals.
- **Alternative data signals**: Earnings revision momentum, short interest, analyst sentiment.
- **Volatility-scaled sizing**: Replace equal-weight with 1/vol or risk-parity weighting.
- **Streamlit dashboard**: Interactive live screener with real-time ranking updates.

---

## Lessons Learned

1. **OOS honesty matters**: It is easy to build a strategy that looks great in-sample. The IS/OOS split forces intellectual honesty — OOS Sharpe is always lower, and that's fine.

2. **Factor orthogonality**: Value and momentum are negatively correlated (cheap stocks often have poor momentum). This diversification benefit is the core reason multi-factor blending works.

3. **Data is the hardest part**: 80% of the work in any quant project is data quality — handling missing values, corporate actions, negative fundamentals, and survivorship bias.

4. **Winsorisation is essential**: A single extreme outlier in P/E (e.g. a company with a 2000x P/E) can corrupt the entire z-score distribution without it.

5. **Sector neutrality reduces noise**: Without sector constraints, the screener often simply goes long Technology / short Energy in trending markets — not a multi-factor strategy but a sector bet.

---

## References

- Fama, E.F. & French, K.R. (1992). *The Cross-Section of Expected Stock Returns.* Journal of Finance.
- Jegadeesh, N. & Titman, S. (1993). *Returns to Buying Winners and Selling Losers.* Journal of Finance.
- Asness, C., Moskowitz, T. & Pedersen, L. (2013). *Value and Momentum Everywhere.* Journal of Finance. [AQR](https://www.aqr.com/Insights/Research/Journal-Article/Value-and-Momentum-Everywhere)
- Novy-Marx, R. (2013). *The Other Side of Value: The Gross Profitability Premium.* Journal of Financial Economics.
- Quantopian Research Lectures: [github.com/quantopian/research_public](https://github.com/quantopian/research_public)
- Financial Modeling Prep API: [financialmodelingprep.com](https://financialmodelingprep.com/)

---

## Disclaimer

This project is for **educational and research purposes only**. It does not constitute investment advice. Past factor performance does not guarantee future returns. Do not use this screener to make real investment decisions without proper due diligence and professional advice.

---

*Author: [tashrifulkabir34-lang](https://github.com/tashrifulkabir34-lang)*
