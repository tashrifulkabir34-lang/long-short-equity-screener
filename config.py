"""
config.py
---------
Central configuration for the Long/Short Equity Smart Stock Screener.
Modify factor weights, universe, and API settings here.
"""

import os

# ---------------------------------------------------------------------------
# API Configuration
# ---------------------------------------------------------------------------
# Financial Modeling Prep API key — set via environment variable FMP_API_KEY
# or replace the fallback with your key.
FMP_API_KEY: str = os.environ.get("FMP_API_KEY", "demo")
FMP_BASE_URL: str = "https://financialmodelingprep.com/api/v3"

# ---------------------------------------------------------------------------
# Stock Universe
# ---------------------------------------------------------------------------
# S&P 500 large-cap universe representative sample (60 diversified tickers).
# Extend or replace with your preferred universe.
UNIVERSE: list[str] = [
    # Technology
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AVGO", "ORCL", "AMD", "INTC", "QCOM",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "BLK", "AXP", "USB", "PNC", "TFC",
    # Healthcare
    "JNJ", "UNH", "LLY", "ABBV", "MRK", "PFE", "TMO", "ABT", "DHR", "BMY",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW", "TJX", "BKNG", "MAR",
    # Industrials
    "CAT", "DE", "HON", "UPS", "LMT", "RTX", "GE", "MMM", "CSX", "NSC",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG", "PXD", "OXY", "MPC", "VLO", "PSX",
]

# Sector mapping (GICS sectors) for sector-neutral construction
SECTOR_MAP: dict[str, str] = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Technology", "META": "Technology", "AVGO": "Technology",
    "ORCL": "Technology", "AMD": "Technology", "INTC": "Technology",
    "QCOM": "Technology",
    "JPM": "Financials", "BAC": "Financials", "WFC": "Financials",
    "GS": "Financials", "MS": "Financials", "BLK": "Financials",
    "AXP": "Financials", "USB": "Financials", "PNC": "Financials",
    "TFC": "Financials",
    "JNJ": "Healthcare", "UNH": "Healthcare", "LLY": "Healthcare",
    "ABBV": "Healthcare", "MRK": "Healthcare", "PFE": "Healthcare",
    "TMO": "Healthcare", "ABT": "Healthcare", "DHR": "Healthcare",
    "BMY": "Healthcare",
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "HD": "Consumer Discretionary", "MCD": "Consumer Discretionary",
    "NKE": "Consumer Discretionary", "SBUX": "Consumer Discretionary",
    "LOW": "Consumer Discretionary", "TJX": "Consumer Discretionary",
    "BKNG": "Consumer Discretionary", "MAR": "Consumer Discretionary",
    "CAT": "Industrials", "DE": "Industrials", "HON": "Industrials",
    "UPS": "Industrials", "LMT": "Industrials", "RTX": "Industrials",
    "GE": "Industrials", "MMM": "Industrials", "CSX": "Industrials",
    "NSC": "Industrials",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy",
    "SLB": "Energy", "EOG": "Energy", "PXD": "Energy",
    "OXY": "Energy", "MPC": "Energy", "VLO": "Energy", "PSX": "Energy",
}

# ---------------------------------------------------------------------------
# Factor Weights (must sum to 1.0)
# ---------------------------------------------------------------------------
FACTOR_WEIGHTS: dict[str, float] = {
    "value":    0.35,   # Earnings yield, P/B inverse
    "quality":  0.35,   # ROE, debt-to-equity, profit margin
    "momentum": 0.30,   # 12-1 month price momentum (Jegadeesh & Titman)
}

# ---------------------------------------------------------------------------
# Portfolio Construction Parameters
# ---------------------------------------------------------------------------
LONG_PERCENTILE: float = 0.80   # Top 20% → long
SHORT_PERCENTILE: float = 0.20  # Bottom 20% → short
MAX_SECTOR_WEIGHT: float = 0.30 # Max sector weight in each leg (30%)
MOMENTUM_SKIP_MONTHS: int = 1   # Skip most recent month (standard)
MOMENTUM_LOOKBACK_MONTHS: int = 12  # 12-month total lookback

# ---------------------------------------------------------------------------
# Data Parameters
# ---------------------------------------------------------------------------
PRICE_LOOKBACK_DAYS: int = 365          # 1 year of price history
MIN_DATA_COVERAGE: float = 0.80         # Drop ticker if >20% data missing
WINSORIZE_LIMITS: tuple = (0.05, 0.05)  # Winsorize extreme factor values

# ---------------------------------------------------------------------------
# Output Settings
# ---------------------------------------------------------------------------
OUTPUT_DIR: str = "outputs"
REPORT_FILENAME: str = "screener_report.html"
RANKED_LIST_FILENAME: str = "ranked_stocks.csv"
TEARSHEET_FILENAME: str = "tearsheet.html"
