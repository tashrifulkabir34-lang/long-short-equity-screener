"""
data_fetcher.py
---------------
Fetches price history and fundamental data for the stock universe.
Supports yfinance (free) and Financial Modeling Prep API (fundamentals).

Sources:
  - Price/Return data  : yfinance
  - Fundamentals (P/E, ROE, D/E, margins) : FMP API with yfinance fallback
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import pandas as pd
import numpy as np
import requests
import yfinance as yf

from screener.config import (
    FMP_API_KEY,
    FMP_BASE_URL,
    PRICE_LOOKBACK_DAYS,
    MIN_DATA_COVERAGE,
    UNIVERSE,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Price Data
# ---------------------------------------------------------------------------

def fetch_price_history(
    tickers: list[str],
    lookback_days: int = PRICE_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """
    Download adjusted closing prices for all tickers via yfinance.

    Parameters
    ----------
    tickers : list[str]
        List of ticker symbols.
    lookback_days : int
        Number of calendar days of history to retrieve.

    Returns
    -------
    pd.DataFrame
        Wide DataFrame indexed by date, columns = tickers.
        Tickers with >MIN_DATA_COVERAGE missing are dropped.
    """
    import datetime as dt
    end = dt.date.today()
    start = end - dt.timedelta(days=lookback_days + 30)  # buffer for weekends

    logger.info("Fetching price history for %d tickers from yfinance...", len(tickers))
    raw = yf.download(
        tickers,
        start=str(start),
        end=str(end),
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers[:1]

    # Drop tickers with insufficient coverage
    coverage = prices.notna().mean()
    valid = coverage[coverage >= MIN_DATA_COVERAGE].index.tolist()
    dropped = set(tickers) - set(valid)
    if dropped:
        logger.warning("Dropped %d tickers due to insufficient data: %s", len(dropped), dropped)

    prices = prices[valid].dropna(how="all")
    logger.info("Price history shape: %s", prices.shape)
    return prices


# ---------------------------------------------------------------------------
# Fundamental Data (FMP API)
# ---------------------------------------------------------------------------

def _fmp_get(endpoint: str, params: Optional[dict] = None) -> dict | list:
    """Low-level FMP GET with error handling and rate limiting."""
    url = f"{FMP_BASE_URL}/{endpoint}"
    p = {"apikey": FMP_API_KEY}
    if params:
        p.update(params)
    try:
        r = requests.get(url, params=p, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException as exc:
        logger.debug("FMP request failed for %s: %s", endpoint, exc)
        return {}


def fetch_fundamentals_fmp(ticker: str) -> dict:
    """
    Fetch fundamental metrics for a single ticker from FMP.

    Retrieves the most recent annual income statement, balance sheet,
    and key metrics to extract P/E, ROE, D/E, and profit margin.

    Parameters
    ----------
    ticker : str
        Ticker symbol.

    Returns
    -------
    dict
        Keys: pe_ratio, roe, debt_to_equity, profit_margin, pb_ratio.
        Missing values are NaN.
    """
    result = {
        "pe_ratio": np.nan,
        "roe": np.nan,
        "debt_to_equity": np.nan,
        "profit_margin": np.nan,
        "pb_ratio": np.nan,
    }

    # Key metrics endpoint (most efficient — single call)
    data = _fmp_get(f"key-metrics/{ticker}", {"limit": 1, "period": "annual"})
    if isinstance(data, list) and data:
        km = data[0]
        result["pe_ratio"] = _safe_float(km.get("peRatio"))
        result["roe"] = _safe_float(km.get("roe"))
        result["debt_to_equity"] = _safe_float(km.get("debtToEquity"))
        result["profit_margin"] = _safe_float(km.get("netProfitMargin"))
        result["pb_ratio"] = _safe_float(km.get("pbRatio"))

    return result


def fetch_fundamentals_yfinance(ticker: str) -> dict:
    """
    Fetch fundamental metrics for a single ticker via yfinance (fallback).

    Parameters
    ----------
    ticker : str
        Ticker symbol.

    Returns
    -------
    dict
        Same keys as fetch_fundamentals_fmp.
    """
    result = {
        "pe_ratio": np.nan,
        "roe": np.nan,
        "debt_to_equity": np.nan,
        "profit_margin": np.nan,
        "pb_ratio": np.nan,
    }
    try:
        info = yf.Ticker(ticker).info
        result["pe_ratio"] = _safe_float(info.get("trailingPE"))
        result["roe"] = _safe_float(info.get("returnOnEquity"))
        result["debt_to_equity"] = _safe_float(info.get("debtToEquity"))
        result["profit_margin"] = _safe_float(info.get("profitMargins"))
        result["pb_ratio"] = _safe_float(info.get("priceToBook"))
    except Exception as exc:  # pylint: disable=broad-except
        logger.debug("yfinance fundamentals failed for %s: %s", ticker, exc)
    return result


def fetch_all_fundamentals(
    tickers: list[str],
    use_fmp: bool = True,
    rate_limit_delay: float = 0.25,
) -> pd.DataFrame:
    """
    Fetch fundamentals for all tickers, FMP first with yfinance fallback.

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols.
    use_fmp : bool
        If True, attempt FMP first; fall back to yfinance if data missing.
    rate_limit_delay : float
        Seconds to pause between API calls.

    Returns
    -------
    pd.DataFrame
        Indexed by ticker, columns = fundamental metrics.
    """
    logger.info("Fetching fundamentals for %d tickers...", len(tickers))
    records: dict[str, dict] = {}

    for ticker in tickers:
        if use_fmp and FMP_API_KEY != "demo":
            row = fetch_fundamentals_fmp(ticker)
            # If FMP returned all NaN, try yfinance
            if all(np.isnan(v) for v in row.values()):
                row = fetch_fundamentals_yfinance(ticker)
        else:
            row = fetch_fundamentals_yfinance(ticker)

        records[ticker] = row
        time.sleep(rate_limit_delay)

    df = pd.DataFrame.from_dict(records, orient="index")
    logger.info("Fundamentals shape: %s  (NaN rate: %.1f%%)",
                df.shape, df.isna().mean().mean() * 100)
    return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(value) -> float:
    """Convert a value to float, returning NaN on failure."""
    try:
        f = float(value)
        return f if np.isfinite(f) else np.nan
    except (TypeError, ValueError):
        return np.nan
