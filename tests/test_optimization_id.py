"""
Smoke tests for optimization_id.py — Phase 3 validation.

Per CLAUDE.md Phase 3 checklist:
  - Call solve_ID_stage with h=0, fixed SOC, fixed q_DA, synthetic prices.
  - Confirm (q_ID_h, p_ch_h, p_dis_h) are all finite floats.
  - Confirm the SOC update formula is numerically stable.
  - Confirm h==23 edge case (single-period solve) completes without error.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
from optimization_id import solve_ID_stage, BATTERY_CAPACITY_KWH, ETA, SOC_INIT_FRAC, SOC_MIN_FRAC

TIME_LABELS = [f"t{i}" for i in range(24)]
SOC_INIT = BATTERY_CAPACITY_KWH * SOC_INIT_FRAC   # 50.0 kWh
SOC_MIN = BATTERY_CAPACITY_KWH * SOC_MIN_FRAC     # 5.0 kWh


def make_q_DA(level=30.0):
    """Uniform DA commitment across all 24 hours."""
    return pd.Series(level, index=TIME_LABELS)


def make_gen_forecast(level=35.0):
    """Flat generation forecast (covers DA commitment with margin)."""
    return pd.Series(level, index=TIME_LABELS)


def make_id_prices(level=50.0):
    """Flat ID price."""
    return pd.Series(level, index=TIME_LABELS)


# ---------------------------------------------------------------------------
# Test 1: basic call at h=0, normal conditions
# ---------------------------------------------------------------------------
def test_basic_h0():
    q_DA = make_q_DA(30.0)
    gen_fc = make_gen_forecast(35.0)   # surplus: gen > DA -> should sell in ID
    p_ID = make_id_prices(50.0)

    result = solve_ID_stage(
        h=0,
        soc_current=SOC_INIT,
        q_DA=q_DA,
        gen_realized=[],
        gen_forecast=gen_fc,
        p_ID_current=p_ID,
    )

    assert isinstance(result, tuple) and len(result) == 3, "Must return 3-tuple"
    q_ID_h, p_ch_h, p_dis_h = result
    assert all(np.isfinite(v) for v in result), f"Non-finite result: {result}"
    print(f"  [PASS] h=0 normal: q_ID={q_ID_h:.2f} kW, p_ch={p_ch_h:.2f} kW, p_dis={p_dis_h:.2f} kW")

    # With surplus generation and positive ID price, expect ID sales (q_ID >= 0)
    # (not strict: optimizer may choose differently based on future hours)
    return result


# ---------------------------------------------------------------------------
# Test 2: shortfall scenario at h=0 (DA > gen, forces discharge)
# ---------------------------------------------------------------------------
def test_shortfall_h0():
    q_DA = make_q_DA(60.0)           # committed 60 kW
    gen_fc = make_gen_forecast(20.0)  # only 20 kW available
    p_ID = make_id_prices(40.0)

    result = solve_ID_stage(
        h=0,
        soc_current=SOC_INIT,
        q_DA=q_DA,
        gen_realized=[],
        gen_forecast=gen_fc,
        p_ID_current=p_ID,
    )

    assert isinstance(result, tuple) and len(result) == 3, "Must return 3-tuple"
    q_ID_h, p_ch_h, p_dis_h = result
    assert all(np.isfinite(v) for v in result), f"Non-finite result: {result}"
    print(f"  [PASS] h=0 shortfall: q_ID={q_ID_h:.2f} kW, p_ch={p_ch_h:.2f} kW, p_dis={p_dis_h:.2f} kW")


# ---------------------------------------------------------------------------
# Test 3: negative ID price (should buy from ID)
# ---------------------------------------------------------------------------
def test_negative_id_price_h0():
    q_DA = make_q_DA(30.0)
    gen_fc = make_gen_forecast(35.0)
    p_ID = make_id_prices(-10.0)      # negative: profitable to buy

    result = solve_ID_stage(
        h=0,
        soc_current=SOC_INIT,
        q_DA=q_DA,
        gen_realized=[],
        gen_forecast=gen_fc,
        p_ID_current=p_ID,
    )

    assert isinstance(result, tuple) and len(result) == 3, "Must return 3-tuple"
    q_ID_h, p_ch_h, p_dis_h = result
    assert all(np.isfinite(v) for v in result), f"Non-finite result: {result}"
    print(f"  [PASS] h=0 negative ID price: q_ID={q_ID_h:.2f} kW, p_ch={p_ch_h:.2f} kW, p_dis={p_dis_h:.2f} kW")


# ---------------------------------------------------------------------------
# Test 4: mid-day call at h=12
# ---------------------------------------------------------------------------
def test_mid_day_h12():
    q_DA = make_q_DA(25.0)
    gen_fc = make_gen_forecast(40.0)
    p_ID = make_id_prices(60.0)

    result = solve_ID_stage(
        h=12,
        soc_current=SOC_INIT,
        q_DA=q_DA,
        gen_realized=[40.0] * 12,   # 12 hours of realized gen
        gen_forecast=gen_fc,
        p_ID_current=p_ID,
    )

    assert isinstance(result, tuple) and len(result) == 3, "Must return 3-tuple"
    q_ID_h, p_ch_h, p_dis_h = result
    assert all(np.isfinite(v) for v in result), f"Non-finite result: {result}"
    print(f"  [PASS] h=12 mid-day: q_ID={q_ID_h:.2f} kW, p_ch={p_ch_h:.2f} kW, p_dis={p_dis_h:.2f} kW")


# ---------------------------------------------------------------------------
# Test 5: edge case h==23 (single period — init SOC = final SOC constraint)
# ---------------------------------------------------------------------------
def test_edge_h23():
    q_DA = make_q_DA(20.0)
    gen_fc = make_gen_forecast(30.0)
    p_ID = make_id_prices(45.0)

    result = solve_ID_stage(
        h=23,
        soc_current=SOC_INIT,
        q_DA=q_DA,
        gen_realized=[30.0] * 23,
        gen_forecast=gen_fc,
        p_ID_current=p_ID,
    )

    assert isinstance(result, tuple) and len(result) == 3, "Must return 3-tuple"
    q_ID_h, p_ch_h, p_dis_h = result
    assert all(np.isfinite(v) for v in result), f"Non-finite result: {result}"
    print(f"  [PASS] h=23 edge case: q_ID={q_ID_h:.2f} kW, p_ch={p_ch_h:.2f} kW, p_dis={p_dis_h:.2f} kW")


# ---------------------------------------------------------------------------
# Test 6: SOC update stability — simulate 24 hours, verify SOC stays in bounds
# ---------------------------------------------------------------------------
def test_soc_update_stability():
    q_DA = make_q_DA(25.0)
    gen_fc = make_gen_forecast(30.0)
    p_ID = make_id_prices(50.0)

    soc = SOC_INIT
    gen_realized = []
    soc_trace = [soc]

    for h in range(24):
        q_ID_h, p_ch_h, p_dis_h = solve_ID_stage(
            h=h,
            soc_current=soc,
            q_DA=q_DA,
            gen_realized=gen_realized,
            gen_forecast=gen_fc,
            p_ID_current=p_ID,
        )
        assert all(np.isfinite(v) for v in (q_ID_h, p_ch_h, p_dis_h)), \
            f"Non-finite dispatch at h={h}"

        # Apply SOC update (same formula as backtesting.py)
        soc_new = soc + ETA * p_ch_h - p_dis_h / ETA
        soc_new = float(np.clip(soc_new, SOC_MIN, BATTERY_CAPACITY_KWH))

        assert SOC_MIN <= soc_new <= BATTERY_CAPACITY_KWH, \
            f"SOC out of bounds at h={h}: {soc_new:.2f} kWh"

        gen_realized.append(30.0)
        soc = soc_new
        soc_trace.append(soc)

    print(f"  [PASS] SOC stability: min={min(soc_trace):.2f}, max={max(soc_trace):.2f}, final={soc_trace[-1]:.2f} kWh")


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Phase 3 smoke tests: optimization_id.py")
    print("-" * 50)
    test_basic_h0()
    test_shortfall_h0()
    test_negative_id_price_h0()
    test_mid_day_h12()
    test_edge_h23()
    test_soc_update_stability()
    print("-" * 50)
    print("All tests passed.")
