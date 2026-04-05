"""
main.py
-------
Entry point for the Long/Short Equity Smart Stock Screener.

Usage:
    python main.py
    python main.py --no-fmp
    python main.py --tickers AAPL MSFT GOOGL TSLA NVDA JPM

Examples:
    # Full run with FMP API (set FMP_API_KEY env var first):
    FMP_API_KEY=your_key python main.py

    # Run with yfinance only (no API key required):
    python main.py --no-fmp

    # Run on a custom ticker list:
    python main.py --tickers AAPL MSFT GOOGL AMZN TSLA
"""

import argparse
import sys

from screener.screener import run_screener
from screener.config import UNIVERSE


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Long/Short Equity Smart Stock Screener",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--no-fmp",
        action="store_true",
        default=False,
        help="Skip FMP API; use yfinance for all data (no API key required).",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Custom ticker list (space-separated). Overrides config.UNIVERSE.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        default=False,
        help="Do not save output files (dry run).",
    )
    return parser.parse_args()


def main() -> int:
    """Run the screener and return exit code."""
    args = parse_args()

    universe = args.tickers if args.tickers else UNIVERSE
    use_fmp = not args.no_fmp
    save_outputs = not args.no_save

    results = run_screener(
        universe=universe,
        use_fmp=use_fmp,
        save_outputs=save_outputs,
    )

    print("\n── TOP 10 LONG CANDIDATES ──────────────────────────────")
    longs = results["portfolio"][results["portfolio"]["side"] == "LONG"]
    print(longs.head(10)[
        ["sector", "composite_score", "value_score", "quality_score",
         "momentum_score", "weight_pct"]
    ].to_string())

    print("\n── TOP 10 SHORT CANDIDATES ─────────────────────────────")
    shorts = results["portfolio"][results["portfolio"]["side"] == "SHORT"]
    print(shorts.head(10)[
        ["sector", "composite_score", "value_score", "quality_score",
         "momentum_score", "weight_pct"]
    ].to_string())

    print("\n── PERFORMANCE SUMMARY ─────────────────────────────────")
    print(results["metrics"].to_string())

    return 0


if __name__ == "__main__":
    sys.exit(main())
