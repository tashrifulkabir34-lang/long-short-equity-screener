"""
backtester.py
-------------
Out-of-sample backtest of the long/short composite factor strategy.

Design:
  - Walk-forward monthly rebalancing (no look-ahead bias)
  - Separate in-sample (IS) and out-of-sample (OOS) periods
  - Transaction costs: 10 bps one-way (5 bps per leg)
  - Performance metrics: Sharpe, Sortino, Max Drawdown, Calmar, Hit Rate

OOS methodology:
  The model is built on price signals only (no fundamental re-fitting in
  the backtest loop) — momentum signals are recalculated each period using
  only data available at that point in time.

Important Limitation:
  Fundamental factors (P/E, ROE, D/E) use *today's* values as a proxy for
  the entire backtest window. This is a survivorship & look-ahead bias.
  The backtest therefore reflects momentum-only dynamics over historical
  prices, with value/quality as a static tilt. True point-in-time
  fundamental data would require a paid database (e.g. Compustat/FactSet).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Transaction cost assumptions
ONE_WAY_TC_BPS: float = 10.0  # basis points per one-way trip


# ---------------------------------------------------------------------------
# Return computation
# ---------------------------------------------------------------------------

def compute_monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Resample daily prices to month-end and compute simple monthly returns.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily adjusted close prices (date index, ticker columns).

    Returns
    -------
    pd.DataFrame
        Monthly returns (date index = month-end, ticker columns).
    """
    monthly = prices.resample("ME").last()
    returns = monthly.pct_change().iloc[1:]  # drop first NaN row
    return returns


# ---------------------------------------------------------------------------
# Walk-Forward Backtest
# ---------------------------------------------------------------------------

def run_backtest(
    prices: pd.DataFrame,
    factor_scores: pd.DataFrame,
    long_pct: float = 0.80,
    short_pct: float = 0.20,
    oos_start_idx: Optional[int] = None,
    tc_bps: float = ONE_WAY_TC_BPS,
) -> pd.DataFrame:
    """
    Run a monthly walk-forward long/short backtest using momentum signals.

    At each month-end:
      1. Compute 12-1 month momentum for all tickers (no look-ahead).
      2. Select top/bottom quintile as long/short.
      3. Hold for one month, then rebalance.
      4. Apply transaction costs on turnover.

    Note: Value and quality factor tilts are applied as a static overlay
    from the cross-sectional composite score, since point-in-time
    fundamental data is unavailable in the free-tier data sources.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily prices (full history).
    factor_scores : pd.DataFrame
        Current-period composite scores (used as static quality/value tilt).
    long_pct : float
        Long threshold percentile.
    short_pct : float
        Short threshold percentile.
    oos_start_idx : int, optional
        Row index in monthly_returns where OOS period begins.
        If None, defaults to 60% of the data (IS) / 40% (OOS).
    tc_bps : float
        One-way transaction cost in basis points.

    Returns
    -------
    pd.DataFrame
        Columns: long_return, short_return, ls_return, cumulative_ls,
                 is_oos (True = out-of-sample).
    """
    monthly_ret = compute_monthly_returns(prices)
    universe = list(set(prices.columns) & set(factor_scores.index))
    monthly_ret = monthly_ret[universe]

    if oos_start_idx is None:
        oos_start_idx = int(len(monthly_ret) * 0.60)

    logger.info(
        "Backtest: %d months total, IS=%d, OOS=%d, universe=%d tickers",
        len(monthly_ret), oos_start_idx,
        len(monthly_ret) - oos_start_idx, len(universe),
    )

    records = []
    prev_longs: set = set()
    prev_shorts: set = set()
    tc_scalar = tc_bps / 10_000

    for i in range(13, len(monthly_ret)):  # need 12-1 months of history
        date = monthly_ret.index[i]
        is_oos = i >= oos_start_idx

        # --- Signal construction (only using data available at time i) ---
        hist_prices = prices.loc[:monthly_ret.index[i - 1]]  # up to prior month-end
        if len(hist_prices) < 250:
            continue

        # 12-1 month momentum
        skip_idx = max(0, len(hist_prices) - 21)
        form_idx = max(0, len(hist_prices) - 252)
        p_skip = hist_prices.iloc[skip_idx][universe]
        p_form = hist_prices.iloc[form_idx][universe]

        mom = (p_skip / p_form) - 1.0
        mom = mom.dropna()

        # Static composite score tilt (value + quality)
        static_tilt = factor_scores.loc[
            factor_scores.index.intersection(mom.index), "composite_score"
        ]

        # Blend: 70% momentum (dynamic) + 30% composite tilt (static)
        blended = mom.reindex(static_tilt.index) * 0.70 + static_tilt * 0.30
        blended = blended.dropna()

        if len(blended) < 10:
            continue

        # Rank and select
        pct = blended.rank(pct=True)
        longs = set(pct[pct >= long_pct].index)
        shorts = set(pct[pct <= short_pct].index)

        if not longs or not shorts:
            continue

        # --- Holding period returns ---
        period_ret = monthly_ret.iloc[i]
        long_ret = period_ret[list(longs)].mean()
        short_ret = period_ret[list(shorts)].mean()

        # Transaction cost: apply on turnover (new positions / total positions)
        long_turnover = len(longs - prev_longs) / max(len(longs), 1)
        short_turnover = len(shorts - prev_shorts) / max(len(shorts), 1)
        tc = (long_turnover + short_turnover) * tc_scalar

        ls_ret = long_ret - short_ret - tc

        records.append({
            "date": date,
            "long_return": long_ret,
            "short_return": short_ret,
            "ls_return": ls_ret,
            "n_long": len(longs),
            "n_short": len(shorts),
            "is_oos": is_oos,
            "long_turnover": long_turnover,
            "short_turnover": short_turnover,
        })

        prev_longs = longs
        prev_shorts = shorts

    if not records:
        logger.warning("Backtest produced no records — insufficient history or universe overlap.")
        return pd.DataFrame(columns=[
            "long_return", "short_return", "ls_return",
            "n_long", "n_short", "is_oos", "long_turnover",
            "short_turnover", "cumulative_ls",
        ])

    df = pd.DataFrame(records).set_index("date")
    df["cumulative_ls"] = (1 + df["ls_return"]).cumprod()

    logger.info(
        "Backtest complete. IS periods: %d, OOS periods: %d",
        df["is_oos"].eq(False).sum(),
        df["is_oos"].eq(True).sum(),
    )
    return df


# ---------------------------------------------------------------------------
# Performance Metrics
# ---------------------------------------------------------------------------

def compute_performance_metrics(
    backtest: pd.DataFrame,
    periods_per_year: int = 12,
) -> pd.DataFrame:
    """
    Compute annualised performance metrics for IS and OOS separately.

    Parameters
    ----------
    backtest : pd.DataFrame
        Output of run_backtest.
    periods_per_year : int
        12 for monthly data.

    Returns
    -------
    pd.DataFrame
        Rows = ['In-Sample', 'Out-of-Sample', 'Full Period'].
        Columns = metric names.
    """
    def _metrics(returns: pd.Series, label: str) -> dict:
        if len(returns) < 3:
            return {"Period": label}
        ann_ret = returns.mean() * periods_per_year
        ann_vol = returns.std() * np.sqrt(periods_per_year)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan

        neg_ret = returns[returns < 0]
        downside_vol = neg_ret.std() * np.sqrt(periods_per_year) if len(neg_ret) > 1 else np.nan
        sortino = ann_ret / downside_vol if downside_vol and downside_vol > 0 else np.nan

        cum = (1 + returns).cumprod()
        roll_max = cum.cummax()
        dd = (cum - roll_max) / roll_max
        max_dd = dd.min()
        calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.nan

        hit_rate = (returns > 0).mean()

        return {
            "Period": label,
            "Ann. Return (%)": round(ann_ret * 100, 2),
            "Ann. Volatility (%)": round(ann_vol * 100, 2),
            "Sharpe Ratio": round(sharpe, 3),
            "Sortino Ratio": round(sortino, 3),
            "Max Drawdown (%)": round(max_dd * 100, 2),
            "Calmar Ratio": round(calmar, 3),
            "Hit Rate (%)": round(hit_rate * 100, 2),
            "Months": len(returns),
        }

    is_ret = backtest.loc[~backtest["is_oos"], "ls_return"]
    oos_ret = backtest.loc[backtest["is_oos"], "ls_return"]
    full_ret = backtest["ls_return"]

    rows = [
        _metrics(is_ret, "In-Sample"),
        _metrics(oos_ret, "Out-of-Sample ★"),
        _metrics(full_ret, "Full Period"),
    ]
    return pd.DataFrame(rows).set_index("Period")
