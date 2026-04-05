"""
factors.py
----------
Constructs and normalises value, quality, and momentum factor signals.

Methodology references:
  - Value: Earnings Yield (Fama & French, 1992), Book-to-Market
  - Quality: ROE, Gross Profitability (Novy-Marx, 2013), Leverage
  - Momentum: 12-1 month cross-sectional momentum (Jegadeesh & Titman, 1993)
              as also used in AQR "Value and Momentum Everywhere" (2013)

All raw signals are winsorised, cross-sectionally z-scored (mean=0, std=1),
and then blended with configurable weights.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from screener.config import (
    FACTOR_WEIGHTS,
    MOMENTUM_LOOKBACK_MONTHS,
    MOMENTUM_SKIP_MONTHS,
    WINSORIZE_LIMITS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Winsorization & Z-scoring
# ---------------------------------------------------------------------------

def winsorize_series(s: pd.Series, limits: tuple = WINSORIZE_LIMITS) -> pd.Series:
    """
    Winsorize a Series at the specified lower/upper quantile limits.

    Parameters
    ----------
    s : pd.Series
        Raw factor values.
    limits : tuple
        (lower_fraction, upper_fraction) to clip.

    Returns
    -------
    pd.Series
        Winsorized series with original index.
    """
    valid = s.dropna()
    if len(valid) < 4:
        return s
    low = valid.quantile(limits[0])
    high = valid.quantile(1 - limits[1])
    return s.clip(lower=low, upper=high)


def zscore_series(s: pd.Series) -> pd.Series:
    """
    Cross-sectional z-score: (x - mean) / std, ignoring NaN.

    Parameters
    ----------
    s : pd.Series
        Factor values after winsorization.

    Returns
    -------
    pd.Series
        Z-scored series; NaN positions preserved.
    """
    mean = s.mean(skipna=True)
    std = s.std(skipna=True)
    if std == 0 or np.isnan(std):
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mean) / std


def normalise_factor(raw: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """
    Full normalisation pipeline: winsorize → z-score → optional sign flip.

    Parameters
    ----------
    raw : pd.Series
        Raw factor signal indexed by ticker.
    higher_is_better : bool
        If False, invert sign so that high z-score = good.

    Returns
    -------
    pd.Series
        Normalised factor score.
    """
    w = winsorize_series(raw)
    z = zscore_series(w)
    return z if higher_is_better else -z


# ---------------------------------------------------------------------------
# Value Factor
# ---------------------------------------------------------------------------

def compute_value_factor(fundamentals: pd.DataFrame) -> pd.Series:
    """
    Construct the value composite signal.

    Components:
      1. Earnings Yield  = 1 / P/E ratio   (higher = cheaper = better)
      2. Book-to-Market  = 1 / P/B ratio   (higher = cheaper = better)

    Both components are normalised individually and averaged.

    Parameters
    ----------
    fundamentals : pd.DataFrame
        DataFrame with columns ['pe_ratio', 'pb_ratio'].

    Returns
    -------
    pd.Series
        Value z-score, indexed by ticker.
    """
    logger.info("Computing value factor...")

    # Earnings yield: inverse of P/E (handle negatives → NaN)
    pe = fundamentals["pe_ratio"].copy()
    pe[pe <= 0] = np.nan
    earnings_yield = 1.0 / pe

    # Book-to-market: inverse of P/B (handle negatives → NaN)
    pb = fundamentals["pb_ratio"].copy()
    pb[pb <= 0] = np.nan
    book_to_market = 1.0 / pb

    ey_z = normalise_factor(earnings_yield, higher_is_better=True)
    bm_z = normalise_factor(book_to_market, higher_is_better=True)

    # Equal-weight the two sub-factors
    value_score = (ey_z + bm_z) / 2
    value_score.name = "value_score"

    logger.info("Value factor — valid obs: %d / %d",
                value_score.notna().sum(), len(value_score))
    return value_score


# ---------------------------------------------------------------------------
# Quality Factor
# ---------------------------------------------------------------------------

def compute_quality_factor(fundamentals: pd.DataFrame) -> pd.Series:
    """
    Construct the quality composite signal.

    Components:
      1. Return on Equity (ROE)       — profitability
      2. Net Profit Margin            — earnings quality
      3. Debt-to-Equity (inverted)    — lower leverage = higher quality

    All three components are normalised and averaged.

    Parameters
    ----------
    fundamentals : pd.DataFrame
        DataFrame with columns ['roe', 'profit_margin', 'debt_to_equity'].

    Returns
    -------
    pd.Series
        Quality z-score, indexed by ticker.
    """
    logger.info("Computing quality factor...")

    roe_z = normalise_factor(fundamentals["roe"], higher_is_better=True)
    margin_z = normalise_factor(fundamentals["profit_margin"], higher_is_better=True)

    # Debt-to-equity: lower is better → invert sign
    de = fundamentals["debt_to_equity"].copy()
    de[de < 0] = np.nan  # negative D/E is ambiguous — treat as missing
    de_z = normalise_factor(de, higher_is_better=False)  # inverted

    quality_score = (roe_z + margin_z + de_z) / 3
    quality_score.name = "quality_score"

    logger.info("Quality factor — valid obs: %d / %d",
                quality_score.notna().sum(), len(quality_score))
    return quality_score


# ---------------------------------------------------------------------------
# Momentum Factor
# ---------------------------------------------------------------------------

def compute_momentum_factor(
    prices: pd.DataFrame,
    lookback_months: int = MOMENTUM_LOOKBACK_MONTHS,
    skip_months: int = MOMENTUM_SKIP_MONTHS,
) -> pd.Series:
    """
    Construct the 12-1 month cross-sectional price momentum signal.

    Following Jegadeesh & Titman (1993) and AQR (2013):
      - Formation period: t-12 to t-2 (skip most recent month)
      - Signal: cumulative return over formation period

    Parameters
    ----------
    prices : pd.DataFrame
        Wide DataFrame of adjusted close prices (date index, ticker columns).
    lookback_months : int
        Total lookback in months (default 12).
    skip_months : int
        Recent months to skip to avoid short-term reversal (default 1).

    Returns
    -------
    pd.Series
        Momentum z-score, indexed by ticker.
    """
    logger.info("Computing momentum factor (%d-%d month)...",
                lookback_months, skip_months)

    # Convert months to approximate trading days
    lookback_days = lookback_months * 21
    skip_days = skip_months * 21

    if len(prices) < lookback_days:
        logger.warning("Insufficient price history for momentum: %d rows", len(prices))
        return pd.Series(dtype=float)

    # Use most recent available close as t
    price_t = prices.iloc[-1]
    # t - skip_months
    idx_skip = max(0, len(prices) - skip_days - 1)
    price_skip = prices.iloc[idx_skip]
    # t - lookback_months (formation start)
    idx_form = max(0, len(prices) - lookback_days - 1)
    price_form = prices.iloc[idx_form]

    # Cumulative return over [t-12, t-1]
    momentum_raw = (price_skip / price_form) - 1.0
    momentum_raw.name = "momentum_raw"

    momentum_score = normalise_factor(momentum_raw, higher_is_better=True)
    momentum_score.name = "momentum_score"

    logger.info("Momentum factor — valid obs: %d / %d",
                momentum_score.notna().sum(), len(momentum_score))
    return momentum_score


# ---------------------------------------------------------------------------
# Composite Score
# ---------------------------------------------------------------------------

def compute_composite_score(
    value: pd.Series,
    quality: pd.Series,
    momentum: pd.Series,
    weights: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Blend individual factor z-scores into a weighted composite score.

    Parameters
    ----------
    value : pd.Series    Value factor z-scores.
    quality : pd.Series  Quality factor z-scores.
    momentum : pd.Series Momentum factor z-scores.
    weights : dict       Factor weights; defaults to config.FACTOR_WEIGHTS.

    Returns
    -------
    pd.DataFrame
        Columns: value_score, quality_score, momentum_score, composite_score.
        Indexed by ticker. Rows with all-NaN sub-scores are dropped.
    """
    if weights is None:
        weights = FACTOR_WEIGHTS

    assert abs(sum(weights.values()) - 1.0) < 1e-9, "Factor weights must sum to 1.0"

    df = pd.DataFrame({
        "value_score": value,
        "quality_score": quality,
        "momentum_score": momentum,
    })

    # Composite: weighted average, robust to partial NaN (normalise weight sum)
    def _weighted_mean(row: pd.Series) -> float:
        active_w = {
            "value_score": weights["value"],
            "quality_score": weights["quality"],
            "momentum_score": weights["momentum"],
        }
        total_w = sum(w for k, w in active_w.items() if not np.isnan(row[k]))
        if total_w == 0:
            return np.nan
        return sum(
            row[k] * w for k, w in active_w.items() if not np.isnan(row[k])
        ) / total_w

    df["composite_score"] = df.apply(_weighted_mean, axis=1)

    # Final cross-sectional z-score on composite
    df["composite_score"] = zscore_series(df["composite_score"])

    # Drop rows with no usable data
    df = df.dropna(subset=["composite_score"])

    logger.info("Composite scores computed for %d tickers.", len(df))
    return df
