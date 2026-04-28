"""
backtesting.py
--------------
Day-by-day backtest of the two-stage strategy over historical ENTSO-E data.

For each day:
  Night before (Stage 1): generate scenarios, solve DA stochastic LP -> q_DA[t]
  Delivery day (Stage 2): for each hour h, update realized state and solve ID LP
                          -> q_ID_h, p_ch_h, p_dis_h; accumulate revenue.

Naive baseline: sell forecast-mean solar at DA price, no battery.

Output: results/backtest_results.csv with summary columns + per-hour q_DA, q_ID,
        SOC columns needed by postprocessing.py (Plots 3 and 4).
"""

import os
import sys

# Ensure src is on the path when run from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import numpy as np
import pandas as pd

from generation_scenarios import generate_generation_scenarios
from price_paths import generate_market_scenarios
from optimization_da import solve_DA_stage
from optimization_id import solve_ID_stage, solve_ID_day_plan

# ---- Asset / model constants ------------------------------------------------
SOLAR_CAPACITY_KW    = 50.0
BATTERY_CAPACITY_KWH = 100.0
BATTERY_POWER_KW     = 50.0
ETA                  = 0.90
C_DEG                = 0.03   # EUR/kWh degradation cost
SOC_MIN_FRAC         = 0.05
SOC_INIT_FRAC        = 0.50
PENALTY_FACTOR       = 1.20
NUM_SCENARIOS        = 10
ID_VOLATILITY        = 0.10   # sigma as fraction of mean DA price for ID noise

SOC_INIT_KWH = BATTERY_CAPACITY_KWH * SOC_INIT_FRAC   # 50.0 kWh
SOC_MIN_KWH  = BATTERY_CAPACITY_KWH * SOC_MIN_FRAC    # 5.0 kWh


def _load_prices(path: str) -> pd.DataFrame:
    """Load ENTSO-E DA price CSV; return DataFrame with tz-naive DatetimeIndex and 'price' column."""
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(None)
    df = df.set_index("datetime")
    return df[["price"]]


def _load_solar(path: str) -> pd.DataFrame:
    """Load solar generation CSV; return DataFrame with tz-naive DatetimeIndex and 'solar_kw' column."""
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(None)
    df = df.set_index("datetime")
    return df[["solar_kw"]]


def _extract_day(df: pd.DataFrame, date: pd.Timestamp, value_col: str) -> pd.Series:
    """
    Extract 24 hourly values for `date` from `df`.

    Returns a pd.Series indexed t0..t23.  Missing hours are forward-filled then
    back-filled; if fewer than 24 rows exist the series is reindexed with 0.
    """
    mask = df.index.normalize() == date
    day_df = df.loc[mask, value_col]

    # Build a full 24-hour index for that date at UTC-naive
    full_idx = pd.date_range(date, periods=24, freq="h")
    day_df = day_df.reindex(full_idx).ffill().bfill().fillna(0.0)
    return pd.Series(day_df.values, index=[f"t{h}" for h in range(24)])




def run_backtest(
    prices_path: str = "data/raw/entsoe_prices.csv",
    solar_path: str  = "data/raw/solar_generation.csv",
    output_path: str = "results/backtest_results.csv",
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run the full two-stage backtest and return the per-day results DataFrame.
    Also writes the CSV to `output_path`.

    Evaluated against actual realized ENTSO-E solar generation from `solar_path`.
    """
    os.makedirs("results", exist_ok=True)

    price_df = _load_prices(prices_path)
    solar_df = _load_solar(solar_path)

    # Backtest over days that have complete 24-hour price data
    all_days = sorted(price_df.index.normalize().unique())
    # Only keep days where solar history also exists (need at least 1 prior day)
    solar_days = sorted(solar_df.index.normalize().unique())

    records = []

    for day_idx, date in enumerate(all_days):
        # Skip day if solar history is insufficient (< 2 prior solar days available)
        prior_solar = [d for d in solar_days if d < date]
        if len(prior_solar) < 2:
            if verbose:
                print(f"Skip {date.date()} -- insufficient solar history")
            continue

        # ------------------------------------------------------------------ #
        # Night before (Stage 1): generate scenarios, solve DA LP            #
        # ------------------------------------------------------------------ #
        p_DA = _extract_day(price_df, date, "price")      # EUR/MWh, index t0..t23

        # Generation scenarios for Stage 1 (kW, [24 x 10])
        gen_scenarios = generate_generation_scenarios(
            solar_df=solar_df,
            target_date=date,
            solar_capacity_kw=SOLAR_CAPACITY_KW,
            num_scenarios=NUM_SCENARIOS,
        )

        # ID price scenarios: Gaussian noise around today's DA prices
        p_DA_df = pd.DataFrame({"price": p_DA.values}, index=p_DA.index)
        p_DA_df.index = pd.RangeIndex(len(p_DA_df))   # generate_market_scenarios needs positional int index
        p_DA_df_named = pd.DataFrame({"price": p_DA.values})
        id_scenarios = generate_market_scenarios(
            base_price_df=p_DA_df_named,
            num_scenarios=NUM_SCENARIOS,
            volatility=ID_VOLATILITY,
        )
        # id_scenarios has index t0..t23, columns S0..S9 (generate_market_scenarios uses uppercase S)
        # solve_DA_stage renames columns internally, so pass as-is

        q_DA = solve_DA_stage(
            p_DA=p_DA,
            gen_scenarios=gen_scenarios,
            price_ID_scenarios=id_scenarios,
        )
        da_stage_solved = not (q_DA == 0.0).all()

        # Naive baseline: scenario-mean forecast sold at DA prices, no battery.
        # Uses forecast mean (not realized) — naive trader submits before knowing actuals.
        gen_forecast_mean = gen_scenarios.mean(axis=1)  # Series, index t0..t23
        revenue_naive = float(sum(
            gen_forecast_mean[f"t{h}"] * p_DA[f"t{h}"] for h in range(24)
        ))
        # Penalized naive baseline: same, but also faces actual shortfall penalty.
        # Computed after we extract actual generation.
        revenue_naive_penalized = revenue_naive  # will update after extraction

        if not da_stage_solved:
            if verbose:
                print(f"  {date.date()} DA solve failed -- using naive revenue as fallback")
            row = {
                "date": date.date(),
                "revenue_optimized": revenue_naive,
                "revenue_naive": revenue_naive,
                "improvement_pct": 0.0,
                "da_stage_solved": False,
                "num_id_failures": 0,
            }
            for h in range(24):
                row[f"q_DA_h{h}"] = 0.0
                row[f"q_ID_h{h}"] = 0.0
                row[f"soc_h{h}"]  = SOC_INIT_KWH
            records.append(row)
            continue

        # ------------------------------------------------------------------ #
        # Delivery day (Stage 2): solve full-day plan ONCE, execute it        #
        # ------------------------------------------------------------------ #
        # Solve the ID LP once at start of day using DA prices as forecast.
        # Executing the plan without re-solving avoids the rolling-horizon
        # deferral problem: re-solving at each hour causes the LP to always
        # defer charging to "the next cheaper hour," until the final-SOC
        # constraint forces expensive last-minute recharge.
        # Generation: use actual ENTSO-E solar from historical data
        gen_realized_path = _extract_day(solar_df, date, "solar_kw").values  # kW, [24]
        # ID prices: use actual DA prices as realized ID prices.
        # We only have ENTSO-E DA price data; no historical intraday prices.
        # DA-ID correlation in DE_LU market is ~0.95, so this is a sound assumption.
        id_realized_path = np.array([float(p_DA[f"t{h}"]) for h in range(24)])

        # Now compute penalized naive (needs actual generation)
        revenue_naive_penalized = revenue_naive
        for h in range(24):
            naive_shortfall_h = max(0.0, gen_forecast_mean[f"t{h}"] - gen_realized_path[h])
            revenue_naive_penalized -= PENALTY_FACTOR * naive_shortfall_h * float(p_DA[f"t{h}"])

        day_plan = solve_ID_day_plan(
            soc_current=SOC_INIT_KWH,
            q_DA=q_DA,
            gen_forecast=gen_forecast_mean,
            p_ID_forecast=p_DA,           # DA prices: best clean ID price forecast
        )
        id_plan_ok = not (day_plan["q_ID"] == 0.0).all()

        soc_current      = SOC_INIT_KWH
        revenue_optimized = 0.0
        gen_realized_so_far = []
        num_id_failures  = 0 if id_plan_ok else 24

        # Per-hour logs for postprocessing plots
        q_ID_log = np.zeros(24)
        soc_log   = np.zeros(24)

        for h in range(24):
            gen_h = float(gen_realized_path[h])
            p_ID_h_realized = float(id_realized_path[h])

            # Execute pre-computed plan (no re-solve)
            q_ID_h  = float(day_plan["q_ID"][f"t{h}"])
            p_ch_h  = float(day_plan["p_ch"][f"t{h}"])
            p_dis_h = float(day_plan["p_dis"][f"t{h}"])

            # Revenue accumulation (three terms: DA + ID + degradation)
            q_DA_h = float(q_DA[f"t{h}"])
            revenue_optimized += q_DA_h * p_DA[f"t{h}"]         # DA revenue (locked)
            revenue_optimized += q_ID_h * p_ID_h_realized        # ID correction revenue
            revenue_optimized -= C_DEG * (p_ch_h + p_dis_h)     # degradation cost

            # Shortfall: DA commitment vs realized generation + discharge.
            # With q_DA bounded by gen_mean in Stage 1, this only arises from
            # forecast error (realized gen < scenario mean).
            shortfall_h = max(0.0, q_DA_h - gen_h - p_dis_h)
            revenue_optimized -= PENALTY_FACTOR * shortfall_h * p_DA[f"t{h}"]

            # SOC update
            soc_current = soc_current + ETA * p_ch_h - p_dis_h / ETA
            soc_current = float(np.clip(soc_current, SOC_MIN_KWH, BATTERY_CAPACITY_KWH))

            gen_realized_so_far.append(gen_h)
            q_ID_log[h] = q_ID_h
            soc_log[h]  = soc_current

        improvement_pct = (
            (revenue_optimized - revenue_naive) / abs(revenue_naive) * 100.0
            if revenue_naive != 0.0 else 0.0
        )
        improvement_pct_penalized = (
            (revenue_optimized - revenue_naive_penalized) / abs(revenue_naive_penalized) * 100.0
            if revenue_naive_penalized != 0.0 else 0.0
        )

        row = {
            "date":                      date.date(),
            "revenue_optimized":         revenue_optimized,
            "revenue_naive":             revenue_naive,
            "revenue_naive_penalized":   revenue_naive_penalized,
            "improvement_pct":           improvement_pct,
            "improvement_pct_penalized": improvement_pct_penalized,
            "da_stage_solved":           da_stage_solved,
            "num_id_failures":           num_id_failures,
        }
        for h in range(24):
            row[f"q_DA_h{h}"] = float(q_DA[f"t{h}"])
            row[f"q_ID_h{h}"] = float(q_ID_log[h])
            row[f"soc_h{h}"]  = float(soc_log[h])

        records.append(row)

        if verbose:
            print(
                f"  {date.date()}  rev_opt={revenue_optimized:8.2f}"
                f"  rev_naive={revenue_naive:8.2f}"
                f"  rev_naive_pen={revenue_naive_penalized:8.2f}"
                f"  imp%={improvement_pct:+6.2f}%  imp_pen%={improvement_pct_penalized:+6.2f}%"
            )

    results_df = pd.DataFrame(records)
    results_df.to_csv(output_path, index=False)

    # Summary
    if len(results_df) > 0:
        total_opt       = results_df["revenue_optimized"].sum()
        total_naive     = results_df["revenue_naive"].sum()
        total_naive_pen = results_df["revenue_naive_penalized"].sum()
        total_improvement     = (total_opt - total_naive) / abs(total_naive) * 100.0
        total_improvement_pen = (total_opt - total_naive_pen) / abs(total_naive_pen) * 100.0
        if verbose:
            print("-" * 70)
            print(f"Days backtested     : {len(results_df)}")
            print(f"Total rev optimized : {total_opt:.2f}")
            print(f"Total rev naive     : {total_naive:.2f}")
            print(f"Total rev naive (penalized): {total_naive_pen:.2f}")
            print(f"Total improvement   : {total_improvement:+.2f}%")
            print(f"Total improvement (penalized): {total_improvement_pen:+.2f}%")
            print(f"Results saved to    : {output_path}")
    else:
        total_improvement = 0.0
        total_improvement_pen = 0.0
        if verbose:
            print("No days were backtested.")

    return results_df


if __name__ == "__main__":
    print("Starting backtest...")
    print("=" * 70)
    run_backtest(verbose=True)
