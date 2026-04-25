"""
Berlin Battery Hackathon — Problem 2
Algorithmic Trading for Battery and Hybrid Parks

Entry point: runs the full pipeline end-to-end.
  Phase 1: Fetch ENTSO-E prices + build scenarios
  Phase 2: DA stage stochastic LP
  Phase 3: ID stage rolling intrinsic LP
  Phase 4: Backtesting loop
  Phase 5: Postprocessing and plots
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_fetcher import fetch_entsoe_prices

# ── Parameters ────────────────────────────────────────────────────────────────
COUNTRY_CODE      = "DE_LU"
BACKTEST_START    = "2024-01-01"
BACKTEST_END      = "2024-03-31"

SOLAR_CAPACITY_KW    = 50
BATTERY_CAPACITY_KWH = 100
BATTERY_POWER_KW     = 50
EFFICIENCY           = 0.90
C_DEG                = 0.08
SOC_MIN_FRAC         = 0.05
SOC_INIT_FRAC        = 0.50
LAMBDA_RISK          = 0.30
ALPHA_CONF           = 0.95
PENALTY_FACTOR       = 1.20
NUM_SCENARIOS        = 10
SIGMA_GEN_FRAC       = 0.15
ID_VOLATILITY        = 0.20


def main():
    print("=== Phase 1: Fetching ENTSO-E price data ===")
    prices = fetch_entsoe_prices(
        country_code=COUNTRY_CODE,
        start_date=BACKTEST_START,
        end_date=BACKTEST_END,
    )
    if prices is None:
        print("ERROR: could not fetch price data. Check ENTSOE_API_KEY in .env")
        return
    print(f"Fetched {len(prices)} hourly price records.")

    # Phases 2-5 will be wired in here as each module is completed.
    print("\nPhases 2-5 not yet implemented — build out src/ modules first.")


if __name__ == "__main__":
    main()
