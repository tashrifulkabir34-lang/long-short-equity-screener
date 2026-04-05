"""
tests/test_screener.py
----------------------
Comprehensive test suite for the Long/Short Equity Smart Stock Screener.
Covers data fetching utilities, factor construction, portfolio construction,
backtesting, and integration.

Run:
    pytest tests/ -v
    pytest tests/ -v --tb=short
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_prices() -> pd.DataFrame:
    """Synthetic price history for 10 tickers over 300 trading days."""
    np.random.seed(42)
    n_days, n_tickers = 300, 10
    tickers = [f"TK{i:02d}" for i in range(n_tickers)]
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    # Random walk with drift
    log_rets = np.random.normal(0.0003, 0.015, (n_days, n_tickers))
    prices = 100 * np.exp(log_rets.cumsum(axis=0))

    return pd.DataFrame(prices, index=dates, columns=tickers)


@pytest.fixture
def sample_fundamentals() -> pd.DataFrame:
    """Synthetic fundamentals for 10 tickers."""
    np.random.seed(7)
    tickers = [f"TK{i:02d}" for i in range(10)]
    return pd.DataFrame({
        "pe_ratio": np.random.uniform(8, 40, 10),
        "pb_ratio": np.random.uniform(1, 8, 10),
        "roe": np.random.uniform(0.05, 0.35, 10),
        "profit_margin": np.random.uniform(0.02, 0.30, 10),
        "debt_to_equity": np.random.uniform(0.0, 2.0, 10),
    }, index=tickers)


@pytest.fixture
def sample_scores(sample_fundamentals, sample_prices) -> pd.DataFrame:
    """Compute factor scores from synthetic data."""
    from screener.factors import (
        compute_value_factor,
        compute_quality_factor,
        compute_momentum_factor,
        compute_composite_score,
    )
    value = compute_value_factor(sample_fundamentals)
    quality = compute_quality_factor(sample_fundamentals)
    momentum = compute_momentum_factor(sample_prices)

    common = value.index.intersection(quality.index).intersection(momentum.index)
    return compute_composite_score(
        value.reindex(common),
        quality.reindex(common),
        momentum.reindex(common),
    )


# ---------------------------------------------------------------------------
# data_fetcher.py
# ---------------------------------------------------------------------------

class TestDataFetcher:

    def test_safe_float_valid(self):
        from screener.data_fetcher import _safe_float
        assert _safe_float(12.5) == pytest.approx(12.5)

    def test_safe_float_string_number(self):
        from screener.data_fetcher import _safe_float
        assert _safe_float("3.14") == pytest.approx(3.14)

    def test_safe_float_none(self):
        from screener.data_fetcher import _safe_float
        assert np.isnan(_safe_float(None))

    def test_safe_float_invalid_string(self):
        from screener.data_fetcher import _safe_float
        assert np.isnan(_safe_float("N/A"))

    def test_safe_float_inf(self):
        from screener.data_fetcher import _safe_float
        assert np.isnan(_safe_float(float("inf")))

    def test_safe_float_negative(self):
        from screener.data_fetcher import _safe_float
        assert _safe_float(-5.0) == pytest.approx(-5.0)


# ---------------------------------------------------------------------------
# factors.py — winsorize / zscore
# ---------------------------------------------------------------------------

class TestNormalization:

    def test_zscore_mean_zero(self):
        from screener.factors import zscore_series
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        z = zscore_series(s)
        assert abs(z.mean()) < 1e-10

    def test_zscore_std_one(self):
        from screener.factors import zscore_series
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        z = zscore_series(s)
        assert abs(z.std() - 1.0) < 1e-10

    def test_zscore_preserves_nan(self):
        from screener.factors import zscore_series
        s = pd.Series([1.0, np.nan, 3.0, 4.0])
        z = zscore_series(s)
        assert np.isnan(z.iloc[1])

    def test_winsorize_clips_extremes(self):
        from screener.factors import winsorize_series
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
        w = winsorize_series(s, limits=(0.0, 0.10))
        assert w.max() < 100.0

    def test_winsorize_preserves_middle(self):
        from screener.factors import winsorize_series
        s = pd.Series(range(1, 21), dtype=float)
        w = winsorize_series(s, limits=(0.05, 0.05))
        # Interior values unchanged
        assert w.iloc[5] == s.iloc[5]

    def test_normalise_higher_is_better(self):
        from screener.factors import normalise_factor
        s = pd.Series([1.0, 2.0, 3.0, 4.0], index=list("abcd"))
        z = normalise_factor(s, higher_is_better=True)
        assert z["d"] > z["a"]

    def test_normalise_lower_is_better(self):
        from screener.factors import normalise_factor
        s = pd.Series([1.0, 2.0, 3.0, 4.0], index=list("abcd"))
        z = normalise_factor(s, higher_is_better=False)
        assert z["a"] > z["d"]


# ---------------------------------------------------------------------------
# factors.py — Value, Quality, Momentum
# ---------------------------------------------------------------------------

class TestFactors:

    def test_value_factor_returns_series(self, sample_fundamentals):
        from screener.factors import compute_value_factor
        v = compute_value_factor(sample_fundamentals)
        assert isinstance(v, pd.Series)
        assert len(v) > 0

    def test_value_factor_negative_pe_excluded(self, sample_fundamentals):
        from screener.factors import compute_value_factor
        fund = sample_fundamentals.copy()
        fund.loc["TK00", "pe_ratio"] = -5.0
        v = compute_value_factor(fund)
        # Should not propagate NaN to all values
        assert v.notna().sum() > 0

    def test_quality_factor_returns_series(self, sample_fundamentals):
        from screener.factors import compute_quality_factor
        q = compute_quality_factor(sample_fundamentals)
        assert isinstance(q, pd.Series)

    def test_quality_factor_negative_de_excluded(self, sample_fundamentals):
        from screener.factors import compute_quality_factor
        fund = sample_fundamentals.copy()
        fund.loc["TK00", "debt_to_equity"] = -1.0
        q = compute_quality_factor(fund)
        assert q.notna().sum() > 0

    def test_momentum_factor_returns_series(self, sample_prices):
        from screener.factors import compute_momentum_factor
        m = compute_momentum_factor(sample_prices)
        assert isinstance(m, pd.Series)
        assert len(m) > 0

    def test_momentum_requires_sufficient_history(self):
        from screener.factors import compute_momentum_factor
        short_prices = pd.DataFrame(
            np.random.rand(10, 5),
            columns=list("ABCDE")
        )
        m = compute_momentum_factor(short_prices)
        # Should return empty or all NaN — not crash
        assert isinstance(m, pd.Series)

    def test_composite_score_shape(self, sample_scores):
        assert "composite_score" in sample_scores.columns
        assert len(sample_scores) > 0

    def test_composite_score_zscore(self, sample_scores):
        # Composite score should be approximately z-scored
        mean = sample_scores["composite_score"].mean()
        assert abs(mean) < 0.5  # not exactly 0 due to small N

    def test_composite_weights_sum_to_one(self):
        from screener.config import FACTOR_WEIGHTS
        assert abs(sum(FACTOR_WEIGHTS.values()) - 1.0) < 1e-9

    def test_composite_missing_factors_handled(self):
        from screener.factors import compute_composite_score
        # All NaN quality should still produce valid composite
        value = pd.Series([1.0, -1.0, 0.5, -0.5], index=list("ABCD"))
        quality = pd.Series([np.nan] * 4, index=list("ABCD"))
        momentum = pd.Series([0.8, -0.8, 0.1, -0.1], index=list("ABCD"))
        scores = compute_composite_score(value, quality, momentum)
        assert len(scores) > 0


# ---------------------------------------------------------------------------
# portfolio.py
# ---------------------------------------------------------------------------

class TestPortfolio:

    def test_rank_stocks_adds_columns(self, sample_scores):
        from screener.portfolio import rank_stocks
        ranked = rank_stocks(sample_scores, sector_map={})
        assert "global_rank" in ranked.columns
        assert "percentile" in ranked.columns

    def test_rank_stocks_percentile_range(self, sample_scores):
        from screener.portfolio import rank_stocks
        ranked = rank_stocks(sample_scores, sector_map={})
        assert ranked["percentile"].between(0, 1).all()

    def test_select_long_short_produces_two_legs(self, sample_scores):
        from screener.portfolio import rank_stocks, select_long_short
        ranked = rank_stocks(sample_scores, sector_map={})
        longs, shorts = select_long_short(ranked, long_pct=0.70, short_pct=0.30)
        assert len(longs) > 0
        assert len(shorts) > 0

    def test_long_short_no_overlap(self, sample_scores):
        from screener.portfolio import rank_stocks, select_long_short
        ranked = rank_stocks(sample_scores, sector_map={})
        longs, shorts = select_long_short(ranked)
        overlap = set(longs.index) & set(shorts.index)
        assert len(overlap) == 0

    def test_weights_sum_to_one(self, sample_scores):
        from screener.portfolio import rank_stocks, select_long_short
        ranked = rank_stocks(sample_scores, sector_map={})
        longs, shorts = select_long_short(ranked)
        assert abs(longs["weight"].sum() - 1.0) < 1e-9
        assert abs(shorts["weight"].sum() - 1.0) < 1e-9

    def test_sector_exposure_net(self, sample_scores):
        from screener.portfolio import rank_stocks, select_long_short, sector_exposure
        ranked = rank_stocks(sample_scores, sector_map={})
        longs, shorts = select_long_short(ranked)
        exp = sector_exposure(longs, shorts)
        # Net exposure = long - short (can be positive or negative)
        assert "net_exposure" in exp.columns


# ---------------------------------------------------------------------------
# backtester.py
# ---------------------------------------------------------------------------

    def test_tearsheet_generated(self, sample_prices, sample_scores):
        from screener.portfolio import rank_stocks, select_long_short, build_portfolio_summary, sector_exposure
        from screener.backtester import run_backtest, compute_performance_metrics
        from screener.visualizer import generate_tearsheet
        import tempfile, os

        ranked = rank_stocks(sample_scores, sector_map={})
        longs, shorts = select_long_short(ranked, long_pct=0.70, short_pct=0.30)
        portfolio = build_portfolio_summary(longs, shorts)
        exp = sector_exposure(longs, shorts)
        bt = run_backtest(sample_prices, sample_scores)
        metrics = compute_performance_metrics(bt)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = generate_tearsheet(
                sample_scores, portfolio, bt, metrics, exp,
                output_dir=tmpdir, filename="test_tearsheet.html",
            )
            # All assertions inside the with block (before tmpdir cleanup)
            assert os.path.exists(path), "Tearsheet file was not created"
            size = os.path.getsize(path)
            assert size > 10_000, f"Tearsheet too small: {size} bytes"
            with open(path) as fh:
                html = fh.read()
            assert "tashrifulkabir34-lang" in html
            assert "data:image/png;base64," in html


class TestBacktester:

    def test_monthly_returns_shape(self, sample_prices):
        from screener.backtester import compute_monthly_returns
        monthly = compute_monthly_returns(sample_prices)
        assert len(monthly) > 0
        assert set(monthly.columns) == set(sample_prices.columns)

    def test_backtest_runs(self, sample_prices, sample_scores):
        from screener.backtester import run_backtest
        result = run_backtest(sample_prices, sample_scores)
        assert isinstance(result, pd.DataFrame)

    def test_backtest_has_required_columns(self, sample_prices, sample_scores):
        from screener.backtester import run_backtest
        result = run_backtest(sample_prices, sample_scores)
        for col in ["long_return", "short_return", "ls_return", "cumulative_ls"]:
            assert col in result.columns

    def test_cumulative_starts_near_one(self, sample_prices, sample_scores):
        from screener.backtester import run_backtest
        result = run_backtest(sample_prices, sample_scores)
        if len(result) > 0:
            assert 0.5 < result["cumulative_ls"].iloc[0] < 2.0

    def test_performance_metrics_structure(self, sample_prices, sample_scores):
        from screener.backtester import run_backtest, compute_performance_metrics
        result = run_backtest(sample_prices, sample_scores)
        if len(result) > 0:
            metrics = compute_performance_metrics(result)
            assert "Sharpe Ratio" in metrics.columns
            assert "Ann. Return (%)" in metrics.columns

    def test_is_oos_split(self, sample_prices, sample_scores):
        from screener.backtester import run_backtest
        result = run_backtest(sample_prices, sample_scores, oos_start_idx=5)
        if len(result) > 0:
            assert result["is_oos"].any()
            assert not result["is_oos"].all()
