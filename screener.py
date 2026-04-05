"""
screener.py
-----------
Main orchestration module for the Long/Short Equity Smart Stock Screener.

Runs the full pipeline:
  1. Fetch price history and fundamental data
  2. Compute value, quality, and momentum factor signals
  3. Normalise and blend into composite score
  4. Rank stocks and construct sector-neutral L/S portfolio
  5. Run walk-forward backtest (IS + OOS)
  6. Generate ranked CSV and self-contained HTML tearsheet

Usage:
    python main.py
    python main.py --no-fmp          # Use yfinance-only fundamentals
    python main.py --universe AAPL MSFT GOOGL ...
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from screener.config import (
    UNIVERSE,
    OUTPUT_DIR,
    RANKED_LIST_FILENAME,
    FACTOR_WEIGHTS,
)
from screener.data_fetcher import fetch_price_history, fetch_all_fundamentals
from screener.factors import (
    compute_value_factor,
    compute_quality_factor,
    compute_momentum_factor,
    compute_composite_score,
)
from screener.portfolio import rank_stocks, select_long_short, build_portfolio_summary, sector_exposure
from screener.backtester import run_backtest, compute_performance_metrics
from screener.visualizer import generate_tearsheet

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a clean format."""
    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


def run_screener(
    universe: list[str] = UNIVERSE,
    use_fmp: bool = True,
    save_outputs: bool = True,
) -> dict:
    """
    Execute the full Long/Short screener pipeline.

    Parameters
    ----------
    universe : list[str]
        Tickers to screen. Defaults to config.UNIVERSE.
    use_fmp : bool
        If True, attempt FMP API for fundamentals; fall back to yfinance.
    save_outputs : bool
        If True, save CSV and HTML tearsheet to OUTPUT_DIR.

    Returns
    -------
    dict
        Keys: 'scores', 'portfolio', 'backtest', 'metrics', 'exposure'.
        All are DataFrames for further programmatic use.
    """
    setup_logging()
    logger.info("=" * 60)
    logger.info("  Long/Short Equity Smart Stock Screener")
    logger.info("  github.com/tashrifulkabir34-lang")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Step 1 — Data ingestion
    # ------------------------------------------------------------------
    logger.info("[1/6] Fetching price history...")
    prices = fetch_price_history(universe)
    available_tickers = prices.columns.tolist()

    logger.info("[2/6] Fetching fundamental data...")
    fundamentals = fetch_all_fundamentals(available_tickers, use_fmp=use_fmp)

    # ------------------------------------------------------------------
    # Step 2 — Factor construction
    # ------------------------------------------------------------------
    logger.info("[3/6] Computing factor signals...")
    value = compute_value_factor(fundamentals)
    quality = compute_quality_factor(fundamentals)
    momentum = compute_momentum_factor(prices)

    # Align to common index
    common = value.index.intersection(quality.index).intersection(momentum.index)
    value = value.reindex(common)
    quality = quality.reindex(common)
    momentum = momentum.reindex(common)

    # ------------------------------------------------------------------
    # Step 3 — Composite score and ranking
    # ------------------------------------------------------------------
    logger.info("[4/6] Computing composite scores...")
    scores = compute_composite_score(value, quality, momentum)

    ranked = rank_stocks(scores)
    longs, shorts = select_long_short(ranked)
    portfolio = build_portfolio_summary(longs, shorts)
    exposure = sector_exposure(longs, shorts)

    # ------------------------------------------------------------------
    # Step 4 — Backtest (walk-forward, IS + OOS)
    # ------------------------------------------------------------------
    logger.info("[5/6] Running walk-forward backtest...")
    backtest = run_backtest(prices, scores)
    metrics = compute_performance_metrics(backtest)

    logger.info("\n%s", metrics.to_string())

    # ------------------------------------------------------------------
    # Step 5 — Save outputs
    # ------------------------------------------------------------------
    if save_outputs:
        logger.info("[6/6] Saving outputs...")
        Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

        # Ranked stock list CSV
        csv_path = os.path.join(OUTPUT_DIR, RANKED_LIST_FILENAME)
        ranked.to_csv(csv_path)
        logger.info("Ranked list saved → %s", csv_path)

        # HTML tearsheet
        tearsheet_path = generate_tearsheet(
            scores=scores,
            portfolio=portfolio,
            backtest=backtest,
            metrics=metrics,
            exposure=exposure,
        )
        logger.info("Tearsheet saved → %s", tearsheet_path)

    logger.info("=" * 60)
    logger.info("  Screener run complete.")
    logger.info("=" * 60)

    return {
        "scores": scores,
        "ranked": ranked,
        "portfolio": portfolio,
        "backtest": backtest,
        "metrics": metrics,
        "exposure": exposure,
    }
