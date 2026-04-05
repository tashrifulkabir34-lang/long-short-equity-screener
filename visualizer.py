"""
visualizer.py
-------------
Generates all charts and the self-contained HTML tearsheet for the
Long/Short Equity Smart Stock Screener.

Outputs:
  - Factor score distribution plots
  - Cumulative return chart (IS vs OOS highlighted)
  - Drawdown chart
  - Sector exposure bar chart
  - Factor correlation heatmap
  - Full self-contained HTML tearsheet (no external dependencies)
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from screener.config import OUTPUT_DIR, TEARSHEET_FILENAME, FACTOR_WEIGHTS

logger = logging.getLogger(__name__)

# --- Style ---
DARK_BG = "#0d1117"
PANEL_BG = "#161b22"
TEXT_COLOR = "#e6edf3"
ACCENT_GREEN = "#3fb950"
ACCENT_RED = "#f85149"
ACCENT_BLUE = "#58a6ff"
ACCENT_YELLOW = "#d29922"
GRID_COLOR = "#30363d"

FONT_FAMILY = "monospace"


def _apply_dark_style() -> None:
    """Apply consistent dark terminal-style theme to all matplotlib plots."""
    plt.rcParams.update({
        "figure.facecolor": DARK_BG,
        "axes.facecolor": PANEL_BG,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "axes.titlecolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.4,
        "legend.facecolor": PANEL_BG,
        "legend.edgecolor": GRID_COLOR,
        "font.family": FONT_FAMILY,
        "font.size": 9,
    })


def _fig_to_base64(fig: plt.Figure) -> str:
    """Convert a matplotlib Figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"


# ---------------------------------------------------------------------------
# Individual Chart Functions
# ---------------------------------------------------------------------------

def plot_cumulative_returns(backtest: pd.DataFrame) -> str:
    """
    Plot cumulative L/S returns with IS/OOS shading.

    Parameters
    ----------
    backtest : pd.DataFrame
        Output of backtester.run_backtest.

    Returns
    -------
    str
        Base64 PNG data URI.
    """
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(12, 4))

    cum = backtest["cumulative_ls"]
    is_mask = ~backtest["is_oos"]
    oos_mask = backtest["is_oos"]

    # Shade IS / OOS regions
    if is_mask.any():
        ax.axvspan(backtest.index[is_mask][0], backtest.index[is_mask][-1],
                   alpha=0.07, color=ACCENT_BLUE, label="In-Sample")
    if oos_mask.any():
        ax.axvspan(backtest.index[oos_mask][0], backtest.index[oos_mask][-1],
                   alpha=0.07, color=ACCENT_GREEN, label="Out-of-Sample")

    ax.plot(cum.index, cum.values, color=ACCENT_GREEN, linewidth=1.5,
            label="L/S Strategy")
    ax.axhline(1.0, color=GRID_COLOR, linewidth=0.8, linestyle="--")

    ax.set_title("Cumulative Long/Short Returns (with IS/OOS split)", pad=10)
    ax.set_ylabel("Portfolio Value ($1 = 1)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_drawdown(backtest: pd.DataFrame) -> str:
    """
    Plot rolling drawdown of the L/S strategy.

    Parameters
    ----------
    backtest : pd.DataFrame

    Returns
    -------
    str
        Base64 PNG data URI.
    """
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(12, 3))

    cum = backtest["cumulative_ls"]
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max * 100

    ax.fill_between(dd.index, dd.values, 0, color=ACCENT_RED, alpha=0.6)
    ax.plot(dd.index, dd.values, color=ACCENT_RED, linewidth=0.8)
    ax.set_title("Rolling Drawdown (%)", pad=10)
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_factor_scores(scores: pd.DataFrame, top_n: int = 20) -> str:
    """
    Horizontal bar chart of top/bottom stocks by composite score.

    Parameters
    ----------
    scores : pd.DataFrame
        Output of compute_composite_score with 'side' if available.
    top_n : int
        Number of top and bottom stocks to display.

    Returns
    -------
    str
        Base64 PNG data URI.
    """
    _apply_dark_style()

    df = scores.sort_values("composite_score", ascending=False)
    top = df.head(top_n)
    bot = df.tail(top_n)
    display = pd.concat([top, bot])

    fig, ax = plt.subplots(figsize=(10, max(6, len(display) * 0.28)))
    colors = [ACCENT_GREEN if v >= 0 else ACCENT_RED
              for v in display["composite_score"]]

    bars = ax.barh(
        range(len(display)),
        display["composite_score"].values,
        color=colors, alpha=0.85, height=0.7,
    )
    ax.set_yticks(range(len(display)))
    ax.set_yticklabels(display.index.tolist(), fontsize=8)
    ax.axvline(0, color=TEXT_COLOR, linewidth=0.8)
    ax.set_title(f"Top/Bottom {top_n} Stocks by Composite Score", pad=10)
    ax.set_xlabel("Composite Z-Score")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_sector_exposure(exposure: pd.DataFrame) -> str:
    """
    Grouped bar chart of sector long/short/net exposure.

    Parameters
    ----------
    exposure : pd.DataFrame
        Output of portfolio.sector_exposure.

    Returns
    -------
    str
        Base64 PNG data URI.
    """
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(10, 4))

    x = np.arange(len(exposure))
    w = 0.25

    ax.bar(x - w, exposure["long_weight"], width=w, color=ACCENT_GREEN,
           alpha=0.8, label="Long Weight (%)")
    ax.bar(x, exposure["short_weight"], width=w, color=ACCENT_RED,
           alpha=0.8, label="Short Weight (%)")
    ax.bar(x + w, exposure["net_exposure"], width=w, color=ACCENT_BLUE,
           alpha=0.8, label="Net Exposure (%)")

    ax.set_xticks(x)
    ax.set_xticklabels(exposure.index, rotation=35, ha="right", fontsize=8)
    ax.axhline(0, color=GRID_COLOR, linewidth=0.8)
    ax.set_title("Sector Exposure — Long / Short / Net (%)", pad=10)
    ax.set_ylabel("Weight (%)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_factor_correlation(scores: pd.DataFrame) -> str:
    """
    Heatmap of pairwise factor correlations.

    Parameters
    ----------
    scores : pd.DataFrame
        Factor scores DataFrame.

    Returns
    -------
    str
        Base64 PNG data URI.
    """
    _apply_dark_style()
    cols = [c for c in ["value_score", "quality_score", "momentum_score"]
            if c in scores.columns]
    corr = scores[cols].corr()

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels([c.replace("_score", "") for c in cols], fontsize=9)
    ax.set_yticklabels([c.replace("_score", "") for c in cols], fontsize=9)

    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center",
                    color="black" if abs(corr.iloc[i, j]) < 0.5 else "white",
                    fontsize=9)

    ax.set_title("Factor Correlation Matrix", pad=10)
    fig.tight_layout()
    return _fig_to_base64(fig)


def plot_monthly_returns_heatmap(backtest: pd.DataFrame) -> str:
    """
    Monthly returns heatmap by year and month.

    Parameters
    ----------
    backtest : pd.DataFrame

    Returns
    -------
    str
        Base64 PNG data URI.
    """
    _apply_dark_style()

    df = backtest["ls_return"].copy()
    df.index = pd.to_datetime(df.index)
    pivot = df.groupby([df.index.year, df.index.month]).mean().unstack()
    pivot.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][:pivot.shape[1]]

    fig, ax = plt.subplots(figsize=(12, max(3, len(pivot) * 0.5)))
    im = ax.imshow(pivot.values * 100, cmap="RdYlGn", aspect="auto",
                   vmin=-5, vmax=5)
    fig.colorbar(im, ax=ax, fraction=0.015, pad=0.02, label="Return (%)")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val*100:.1f}",
                        ha="center", va="center", fontsize=7,
                        color="black" if abs(val) < 0.02 else "white")

    ax.set_title("Monthly L/S Returns Heatmap (%)", pad=10)
    fig.tight_layout()
    return _fig_to_base64(fig)


# ---------------------------------------------------------------------------
# HTML Tearsheet
# ---------------------------------------------------------------------------

def generate_tearsheet(
    scores: pd.DataFrame,
    portfolio: pd.DataFrame,
    backtest: pd.DataFrame,
    metrics: pd.DataFrame,
    exposure: pd.DataFrame,
    output_dir: str = OUTPUT_DIR,
    filename: str = TEARSHEET_FILENAME,
) -> str:
    """
    Generate a self-contained HTML tearsheet embedding all charts and tables.

    Parameters
    ----------
    scores : pd.DataFrame       Factor scores for all universe stocks.
    portfolio : pd.DataFrame    Combined long/short portfolio.
    backtest : pd.DataFrame     Backtest results.
    metrics : pd.DataFrame      Performance metrics table.
    exposure : pd.DataFrame     Sector exposure.
    output_dir : str            Directory to save the tearsheet.
    filename : str              Output filename.

    Returns
    -------
    str
        Full path to the generated tearsheet.
    """
    logger.info("Generating HTML tearsheet...")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = str(Path(output_dir) / filename)

    # --- Generate all chart images ---
    img_cum = plot_cumulative_returns(backtest)
    img_dd = plot_drawdown(backtest)
    img_scores = plot_factor_scores(scores)
    img_sector = plot_sector_exposure(exposure)
    img_corr = plot_factor_correlation(scores)
    img_monthly = plot_monthly_returns_heatmap(backtest)

    # --- Format tables as HTML ---
    display_cols = ["side", "composite_score", "value_score",
                    "quality_score", "momentum_score", "weight_pct"]
    if "sector" in portfolio.columns:
        display_cols.insert(1, "sector")
    metrics_html = metrics.to_html(classes="metrics-table", border=0)
    portfolio_html = (
        portfolio[display_cols]
        .rename(columns={"weight_pct": "Weight %"})
        .to_html(classes="portfolio-table", border=0)
    )
    exposure_html = exposure.to_html(classes="metrics-table", border=0)

    weights_info = " | ".join(
        f"{k.capitalize()}: {v*100:.0f}%"
        for k, v in FACTOR_WEIGHTS.items()
    )

    import datetime as dt
    today = dt.date.today().strftime("%B %d, %Y")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Long/Short Equity Smart Stock Screener — Tearsheet</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&display=swap');

  :root {{
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --green: #3fb950;
    --red: #f85149;
    --blue: #58a6ff;
    --yellow: #d29922;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    background: var(--bg);
    color: var(--text);
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    line-height: 1.6;
    padding: 24px;
  }}

  .header {{
    border-bottom: 2px solid var(--green);
    padding-bottom: 16px;
    margin-bottom: 28px;
  }}

  .header h1 {{
    font-size: 22px;
    font-weight: 700;
    color: var(--green);
    letter-spacing: 1px;
  }}

  .header .subtitle {{
    color: var(--muted);
    font-size: 11px;
    margin-top: 4px;
    letter-spacing: 0.5px;
  }}

  .badge-row {{
    display: flex;
    gap: 10px;
    margin-top: 10px;
    flex-wrap: wrap;
  }}

  .badge {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 3px 10px;
    font-size: 10px;
    color: var(--blue);
    letter-spacing: 0.5px;
  }}

  .section {{
    margin-bottom: 32px;
  }}

  .section-title {{
    font-size: 12px;
    font-weight: 600;
    color: var(--yellow);
    text-transform: uppercase;
    letter-spacing: 2px;
    border-left: 3px solid var(--yellow);
    padding-left: 10px;
    margin-bottom: 14px;
  }}

  .panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 16px;
  }}

  .chart-img {{
    width: 100%;
    border-radius: 6px;
    display: block;
    margin: 8px 0;
  }}

  .chart-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11px;
  }}

  th {{
    background: var(--bg);
    color: var(--muted);
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-transform: uppercase;
    font-size: 10px;
    letter-spacing: 0.8px;
  }}

  td {{
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
    color: var(--text);
  }}

  tr:hover td {{
    background: rgba(88, 166, 255, 0.04);
  }}

  .long {{ color: var(--green); font-weight: 600; }}
  .short {{ color: var(--red); font-weight: 600; }}

  .warning-box {{
    background: rgba(210, 153, 34, 0.08);
    border: 1px solid var(--yellow);
    border-radius: 6px;
    padding: 12px 16px;
    color: var(--yellow);
    font-size: 11px;
    margin-top: 8px;
  }}

  .footer {{
    margin-top: 40px;
    border-top: 1px solid var(--border);
    padding-top: 14px;
    color: var(--muted);
    font-size: 10px;
    text-align: center;
  }}

  @media (max-width: 768px) {{
    .chart-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>

<div class="header">
  <h1>▸ Long/Short Equity Smart Stock Screener</h1>
  <div class="subtitle">Multi-Factor Systematic Screener — Tearsheet &amp; Analytics Report</div>
  <div class="badge-row">
    <span class="badge">Generated: {today}</span>
    <span class="badge">Weights: {weights_info}</span>
    <span class="badge">Author: tashrifulkabir34-lang</span>
    <span class="badge">Universe: {len(scores)} stocks</span>
  </div>
</div>

<!-- PERFORMANCE METRICS -->
<div class="section">
  <div class="section-title">Performance Metrics (IS / OOS)</div>
  <div class="panel">
    {metrics_html}
  </div>
  <div class="warning-box">
    ⚠ OOS LIMITATION: Fundamental factors (P/E, ROE, D/E) use current-period values as a static tilt.
    Point-in-time fundamental data requires a paid database (Compustat/FactSet/Bloomberg).
    The OOS backtest primarily reflects momentum dynamics. True multi-factor OOS performance
    would require survivorship-bias-free, point-in-time data. Treat these results as indicative only.
  </div>
</div>

<!-- CUMULATIVE RETURNS -->
<div class="section">
  <div class="section-title">Cumulative Returns</div>
  <div class="panel">
    <img src="{img_cum}" class="chart-img" alt="Cumulative Returns"/>
    <img src="{img_dd}" class="chart-img" alt="Drawdown"/>
  </div>
</div>

<!-- MONTHLY HEATMAP -->
<div class="section">
  <div class="section-title">Monthly Returns Heatmap</div>
  <div class="panel">
    <img src="{img_monthly}" class="chart-img" alt="Monthly Heatmap"/>
  </div>
</div>

<!-- FACTOR ANALYSIS -->
<div class="section">
  <div class="section-title">Factor Analysis</div>
  <div class="chart-grid">
    <div class="panel">
      <img src="{img_corr}" class="chart-img" alt="Factor Correlation"/>
    </div>
    <div class="panel">
      <img src="{img_sector}" class="chart-img" alt="Sector Exposure"/>
    </div>
  </div>
</div>

<!-- STOCK SCORES -->
<div class="section">
  <div class="section-title">Factor Scores — Top &amp; Bottom Stocks</div>
  <div class="panel">
    <img src="{img_scores}" class="chart-img" alt="Factor Scores"/>
  </div>
</div>

<!-- PORTFOLIO -->
<div class="section">
  <div class="section-title">Current Long/Short Portfolio</div>
  <div class="panel">
    {portfolio_html}
  </div>
</div>

<!-- SECTOR EXPOSURE TABLE -->
<div class="section">
  <div class="section-title">Sector Exposure Table (%)</div>
  <div class="panel">
    {exposure_html}
  </div>
</div>

<div class="footer">
  Long/Short Equity Smart Stock Screener — github.com/tashrifulkabir34-lang —
  For research and educational purposes only. Not investment advice.
  Factor methodology: Value (Fama &amp; French 1992), Quality (Novy-Marx 2013),
  Momentum (Jegadeesh &amp; Titman 1993), AQR (2013).
</div>

<script>
  // Colour-code LONG/SHORT cells
  document.querySelectorAll('td').forEach(td => {{
    if (td.textContent.trim() === 'LONG') td.classList.add('long');
    if (td.textContent.trim() === 'SHORT') td.classList.add('short');
  }});
</script>
</body>
</html>
"""

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)

    logger.info("Tearsheet saved → %s", out_path)
    return out_path
