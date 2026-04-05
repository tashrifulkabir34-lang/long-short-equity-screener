"""
portfolio.py
------------
Sector-neutral long/short portfolio construction from factor scores.

Methodology:
  1. Rank stocks by composite score within each sector.
  2. Select top decile as LONG candidates, bottom decile as SHORT candidates.
  3. Apply sector-weight cap to prevent single-sector concentration.
  4. Equal-weight within each leg.

References:
  - AQR "Value and Momentum Everywhere", Asness, Moskowitz & Pedersen (2013)
  - Quantopian Lecture Series: Factor Analysis & Portfolio Construction
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from screener.config import (
    LONG_PERCENTILE,
    SHORT_PERCENTILE,
    MAX_SECTOR_WEIGHT,
    SECTOR_MAP,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def rank_stocks(scores: pd.DataFrame, sector_map: dict = None) -> pd.DataFrame:
    """
    Rank stocks globally and within sectors by composite score.

    Parameters
    ----------
    scores : pd.DataFrame
        Output of compute_composite_score — indexed by ticker.
    sector_map : dict
        Maps ticker → sector string.

    Returns
    -------
    pd.DataFrame
        Input scores with added columns:
        'sector', 'global_rank', 'sector_rank', 'percentile'.
    """
    if sector_map is None:
        sector_map = SECTOR_MAP

    df = scores.copy()
    df["sector"] = df.index.map(lambda t: sector_map.get(t, "Unknown"))

    # Global percentile rank (high score → high percentile)
    df["percentile"] = df["composite_score"].rank(pct=True)
    df["global_rank"] = df["composite_score"].rank(ascending=False).astype(int)

    # Within-sector rank
    df["sector_rank"] = (
        df.groupby("sector")["composite_score"]
        .rank(ascending=False)
        .astype(int)
    )

    # Total stocks per sector
    df["sector_size"] = df.groupby("sector")["sector"].transform("count")

    df.sort_values("global_rank", inplace=True)
    logger.info("Ranked %d stocks across %d sectors.",
                len(df), df["sector"].nunique())
    return df


# ---------------------------------------------------------------------------
# Long/Short Selection
# ---------------------------------------------------------------------------

def select_long_short(
    ranked: pd.DataFrame,
    long_pct: float = LONG_PERCENTILE,
    short_pct: float = SHORT_PERCENTILE,
    max_sector_weight: float = MAX_SECTOR_WEIGHT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Select long and short candidates with sector-weight caps.

    Parameters
    ----------
    ranked : pd.DataFrame
        Output of rank_stocks.
    long_pct : float
        Percentile threshold above which a stock is long candidate (e.g. 0.80).
    short_pct : float
        Percentile threshold below which a stock is short candidate (e.g. 0.20).
    max_sector_weight : float
        Maximum fraction of a single sector in each portfolio leg.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (longs_df, shorts_df) — subsets of ranked with position/weight columns.
    """
    longs = ranked[ranked["percentile"] >= long_pct].copy()
    shorts = ranked[ranked["percentile"] <= short_pct].copy()

    longs = _apply_sector_cap(longs, max_sector_weight)
    shorts = _apply_sector_cap(shorts, max_sector_weight)

    # Equal-weight within each leg
    longs["weight"] = 1.0 / len(longs) if len(longs) > 0 else 0.0
    shorts["weight"] = 1.0 / len(shorts) if len(shorts) > 0 else 0.0

    longs["side"] = "LONG"
    shorts["side"] = "SHORT"

    logger.info("Portfolio: %d longs, %d shorts", len(longs), len(shorts))
    return longs, shorts


def _apply_sector_cap(
    df: pd.DataFrame,
    max_sector_weight: float,
) -> pd.DataFrame:
    """
    Remove excess stocks from overweight sectors, keeping highest-ranked.

    Within each sector, keep at most floor(max_sector_weight * total) stocks.

    Parameters
    ----------
    df : pd.DataFrame
        Pre-selected long or short candidates.
    max_sector_weight : float
        Max allowable sector fraction.

    Returns
    -------
    pd.DataFrame
        Capped DataFrame.
    """
    max_per_sector = max(1, int(np.floor(len(df) * max_sector_weight)))
    return (
        df.groupby("sector", group_keys=False)
        .apply(lambda g: g.nsmallest(max_per_sector, "sector_rank"))
    )


# ---------------------------------------------------------------------------
# Portfolio Summary
# ---------------------------------------------------------------------------

def build_portfolio_summary(
    longs: pd.DataFrame,
    shorts: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine long and short legs into a single ranked portfolio table.

    Parameters
    ----------
    longs : pd.DataFrame
        Long leg from select_long_short.
    shorts : pd.DataFrame
        Short leg from select_long_short.

    Returns
    -------
    pd.DataFrame
        Unified portfolio with side, weight, and all factor scores.
    """
    portfolio = pd.concat([longs, shorts], axis=0)
    portfolio = portfolio.sort_values(["side", "composite_score"],
                                      ascending=[True, False])

    # Display-ready score columns rounded to 3 dp
    for col in ["value_score", "quality_score", "momentum_score", "composite_score"]:
        if col in portfolio.columns:
            portfolio[col] = portfolio[col].round(3)

    portfolio["weight_pct"] = (portfolio["weight"] * 100).round(2)
    return portfolio


# ---------------------------------------------------------------------------
# Sector Exposure Report
# ---------------------------------------------------------------------------

def sector_exposure(
    longs: pd.DataFrame,
    shorts: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute net sector exposure (long weight - short weight).

    Parameters
    ----------
    longs : pd.DataFrame
    shorts : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Columns: long_weight, short_weight, net_exposure (all in %).
    """
    # Ensure sector column exists in both legs
    if "sector" not in longs.columns:
        longs = longs.copy()
        longs["sector"] = "Unknown"
    if "sector" not in shorts.columns:
        shorts = shorts.copy()
        shorts["sector"] = "Unknown"

    long_exp = longs.groupby("sector")["weight"].sum().rename("long_weight")
    short_exp = shorts.groupby("sector")["weight"].sum().rename("short_weight")
    exp = pd.concat([long_exp, short_exp], axis=1).fillna(0.0)
    exp["net_exposure"] = exp["long_weight"] - exp["short_weight"]
    exp = exp * 100  # convert to percentage
    return exp.round(2)
