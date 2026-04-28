"""
optimization_id.py
------------------
Stage 2: Rolling intrinsic deterministic LP for intraday correction.

Called once per delivery hour h. Optimises from hour h to end-of-day using
current realized SOC and best-estimate generation forecast. Returns decisions
for hour h only; the backtesting loop then advances to h+1 with updated state.

Information structure:
  - soc_current  : realized at start of hour h (not a variable, fixed scalar)
  - gen_forecast : best estimate for hours h..23 (deterministic, no scenarios)
  - p_ID_current : observable ID prices for hours h..23

Objective: maximize incremental ID revenue minus battery degradation cost.
  DA revenue is excluded -- q_DA is already locked and contributes a fixed
  constant to total revenue regardless of what this LP decides.

Problem type: LP.
"""

import io
import numpy as np
import pandas as pd
from gamspy import Container, Set, Parameter, Variable, Equation, Sum, Model, Sense

# ---- Asset / model constants (must match optimization_da.py) ----------------
BATTERY_CAPACITY_KWH = 100.0
BATTERY_POWER_KW = 50.0
SOLAR_CAPACITY_KW = 50.0
ETA = 0.90           # round-trip efficiency applied on both charge and discharge
C_DEG = 0.03         # EUR/kWh degradation cost per kWh cycled
SOC_MIN_FRAC = 0.05
SOC_INIT_FRAC = 0.50


def _align_series(series: pd.Series, labels: list) -> pd.Series:
    """
    Return a Series indexed exactly by `labels`.

    Tries label-based reindex first (works when series has t0..t23 or
    th..t23 string index).  Falls back to positional alignment (last
    len(labels) values) for purely integer-indexed or mismatched series.
    """
    result = series.reindex(labels)
    if result.isna().any():
        vals = series.values
        n = len(labels)
        if len(vals) >= n:
            result = pd.Series(vals[-n:], index=labels)
        else:
            padded = np.concatenate([np.zeros(n - len(vals)), vals])
            result = pd.Series(padded, index=labels)
    return result.fillna(0.0)


def solve_ID_stage(
    h: int,
    soc_current: float,
    q_DA: pd.Series,
    gen_realized: list,
    gen_forecast: pd.Series,
    p_ID_current: pd.Series,
) -> tuple:
    """
    Solve the rolling intrinsic LP for hour h and return dispatch for that hour.

    Parameters
    ----------
    h             : current hour index, 0..23
    soc_current   : SOC at the start of hour h, kWh  (realized, not a variable)
    q_DA          : locked DA schedule, length 24, index t0..t23, kW
    gen_realized  : list of realized generation for hours 0..h-1, kW
                    (informational only; not used inside the LP -- included for
                    caller convenience and future extensions)
    gen_forecast  : best-estimate generation for hours h..23, kW.
                    May carry index t0..t23 (full day) or th..t23 (remaining);
                    _align_series handles both.
    p_ID_current  : observable ID prices for hours h..23, EUR/MWh.
                    Same index flexibility as gen_forecast.

    Returns
    -------
    (q_ID_h, p_ch_h, p_dis_h) as floats in kW.  Returns (0.0, 0.0, 0.0) on
    any solve failure.
    """
    time_labels = [f"t{i}" for i in range(h, 24)]
    fallback = (0.0, 0.0, 0.0)
    soc_init_kwh = BATTERY_CAPACITY_KWH * SOC_INIT_FRAC   # 50.0 kWh
    soc_min_kwh = BATTERY_CAPACITY_KWH * SOC_MIN_FRAC     # 5.0 kWh

    # Align inputs to the remaining-hour labels
    all_t = [f"t{i}" for i in range(24)]
    q_da_full = q_DA.reindex(all_t).fillna(0.0)

    gen_fc = _align_series(gen_forecast, time_labels)
    p_id = _align_series(p_ID_current, time_labels)

    # Build parameter records for GAMSPy (list of [label, value] rows)
    gen_rec = pd.DataFrame({"t": time_labels, "value": gen_fc.values})
    p_id_rec = pd.DataFrame({"t": time_labels, "value": p_id.values})
    q_da_rec = pd.DataFrame({"t": time_labels,
                              "value": [q_da_full[lbl] for lbl in time_labels]})

    try:
        m = Container()

        # ---- Sets ----------------------------------------------------------------
        t = Set(m, name="t", records=time_labels, description="remaining hours")

        # ---- Parameters ----------------------------------------------------------
        gen_par = Parameter(m, name="gen_par", domain=[t], records=gen_rec)
        p_id_par = Parameter(m, name="p_id_par", domain=[t], records=p_id_rec)
        q_da_par = Parameter(m, name="q_da_par", domain=[t], records=q_da_rec)

        # ---- Variables -----------------------------------------------------------
        q_ID = Variable(m, name="q_ID", domain=[t])             # free: negative = buyback
        p_ch = Variable(m, name="p_ch", domain=[t], type="positive")
        p_dis = Variable(m, name="p_dis", domain=[t], type="positive")
        soc_var = Variable(m, name="soc_var", domain=[t], type="positive")
        shortfall = Variable(m, name="shortfall", domain=[t], type="positive")
        obj_var = Variable(m, name="obj_var")

        # Variable bounds
        q_ID.lo[t] = -BATTERY_POWER_KW
        q_ID.up[t] = SOLAR_CAPACITY_KW + BATTERY_POWER_KW   # 100 kW max sell
        p_ch.up[t] = BATTERY_POWER_KW
        p_dis.up[t] = BATTERY_POWER_KW
        soc_var.up[t] = BATTERY_CAPACITY_KWH
        soc_var.lo[t] = soc_min_kwh

        # ---- Constraints ---------------------------------------------------------
        first_t = f"t{h}"

        # 1. SOC initial condition for hour h.
        #    soc_current is a realized scalar — it enters as a fixed RHS constant,
        #    not as a variable.  This is the key difference from Stage 1 where
        #    soc_init was a model parameter shared across scenarios.
        soc_init_eq = Equation(m, name="soc_init_eq")
        soc_init_eq[...] = (
            soc_var[first_t]
            == soc_current + ETA * p_ch[first_t] - p_dis[first_t] / ETA
        )

        # 2. SOC dynamics for hours h+1..23.
        #    When h == 23, time_labels[1:] is empty and GAMSPy rejects domain-
        #    constrained sets with empty records, so we skip both set and equation.
        if len(time_labels) > 1:
            t_dyn = Set(
                m,
                name="t_dyn",
                domain=[t],
                records=time_labels[1:],
                description="hours with SOC carry-forward (excludes first hour)",
            )
            soc_dyn_eq = Equation(m, name="soc_dyn_eq", domain=[t_dyn])
            soc_dyn_eq[t_dyn] = (
                soc_var[t_dyn]
                == soc_var[t_dyn.lag(1)] + ETA * p_ch[t_dyn] - p_dis[t_dyn] / ETA
            )

        # 3. Final SOC: return battery to at least soc_init at end of day.
        #    When h == 23, this collapses with constraint 1 into:
        #      soc_current + ETA*p_ch[t23] - p_dis[t23]/ETA >= soc_init_kwh
        soc_final_eq = Equation(m, name="soc_final_eq")
        soc_final_eq[...] = soc_var["t23"] >= soc_init_kwh

        # 4. Portfolio upper bound (energy balance): net market sales cannot exceed
        #    available energy = generation + discharge - charging.
        #    Charging reduces deliverable energy, preventing phantom cycling.
        port_ub_eq = Equation(m, name="port_ub_eq", domain=[t])
        port_ub_eq[t] = q_da_par[t] + q_ID[t] <= gen_par[t] + p_dis[t] - p_ch[t]

        # 5. Portfolio lower bound: can buy back up to charge power
        port_lb_eq = Equation(m, name="port_lb_eq", domain=[t])
        port_lb_eq[t] = q_da_par[t] + q_ID[t] >= -p_ch[t]

        # 6. Shortfall: DA commitment vs available generation + discharge.
        #    With q_DA bounded by gen_mean in Stage 1, this is nearly always zero
        #    (only from forecast error).  Kept for feasibility tracking.
        shortfall_eq = Equation(m, name="shortfall_eq", domain=[t])
        shortfall_eq[t] = shortfall[t] >= q_da_par[t] - gen_par[t] - p_dis[t]

        # 7. Objective: incremental ID revenue minus degradation cost.
        #    DA revenue is fixed — only ID correction and battery dispatch add margin.
        obj_eq = Equation(m, name="obj_eq")
        obj_eq[...] = obj_var == Sum(
            t, q_ID[t] * p_id_par[t] - C_DEG * (p_ch[t] + p_dis[t])
        )

        # ---- Solve ---------------------------------------------------------------
        model = Model(
            m,
            name="id_model",
            equations=m.getEquations(),
            problem="LP",
            sense=Sense.MAX,
            objective=obj_var,
        )
        model.solve(output=io.StringIO())

        if q_ID.records is None:
            return fallback

        # Extract decisions for hour h only
        q_id_idx = q_ID.records.set_index("t")["level"]
        p_ch_idx = p_ch.records.set_index("t")["level"]
        p_dis_idx = p_dis.records.set_index("t")["level"]

        q_ID_h = float(q_id_idx.get(f"t{h}", 0.0))
        p_ch_h = float(p_ch_idx.get(f"t{h}", 0.0))
        p_dis_h = float(p_dis_idx.get(f"t{h}", 0.0))

        return (q_ID_h, p_ch_h, p_dis_h)

    except Exception:
        return fallback


def solve_ID_day_plan(
    soc_current: float,
    q_DA: pd.Series,
    gen_forecast: pd.Series,
    p_ID_forecast: pd.Series,
) -> dict:
    """
    Solve the full-day ID LP once at the start of the day (h=0) and return
    the complete 24-hour dispatch plan.

    Calling this ONCE and executing mechanically avoids the rolling-horizon
    deferral problem: when re-solved at each hour, the LP always sees a
    marginally better future price and defers charging/discharging indefinitely,
    until the final-SOC constraint forces expensive last-minute recharge.

    Parameters
    ----------
    soc_current   : SOC at start of day (h=0), kWh
    q_DA          : locked DA schedule, length 24, index t0..t23, kW
    gen_forecast  : expected generation for all 24 hours, kW
    p_ID_forecast : ID price forecast for all 24 hours, EUR/MWh.
                    Use actual DA prices (p_DA) as the forecast — they are the
                    best clean estimate and have no scenario-averaging noise.

    Returns
    -------
    dict with keys 'q_ID', 'p_ch', 'p_dis': each a pd.Series indexed t0..t23, kW.
    On failure returns zero Series for all three.
    """
    time_labels = [f"t{i}" for i in range(24)]
    zeros = pd.Series(0.0, index=time_labels)
    fallback = {"q_ID": zeros.copy(), "p_ch": zeros.copy(), "p_dis": zeros.copy()}

    # Delegate to solve_ID_stage at h=0 but capture the full plan
    # We reuse the same LP but extract ALL hours instead of just t0
    soc_init_kwh = BATTERY_CAPACITY_KWH * SOC_INIT_FRAC
    soc_min_kwh  = BATTERY_CAPACITY_KWH * SOC_MIN_FRAC
    all_t = [f"t{i}" for i in range(24)]
    q_da_full = q_DA.reindex(all_t).fillna(0.0)
    gen_fc = _align_series(gen_forecast, time_labels)
    p_id  = _align_series(p_ID_forecast, time_labels)

    gen_rec = pd.DataFrame({"t": time_labels, "value": gen_fc.values})
    p_id_rec = pd.DataFrame({"t": time_labels, "value": p_id.values})
    q_da_rec = pd.DataFrame({"t": time_labels,
                             "value": [q_da_full[lbl] for lbl in time_labels]})

    try:
        m = Container()
        t = Set(m, name="t", records=time_labels)
        t_dyn = Set(m, name="t_dyn", domain=[t], records=time_labels[1:])

        gen_par = Parameter(m, name="gen_par", domain=[t], records=gen_rec)
        p_id_par = Parameter(m, name="p_id_par", domain=[t], records=p_id_rec)
        q_da_par = Parameter(m, name="q_da_par", domain=[t], records=q_da_rec)

        q_ID = Variable(m, name="q_ID", domain=[t])
        p_ch = Variable(m, name="p_ch", domain=[t], type="positive")
        p_dis = Variable(m, name="p_dis", domain=[t], type="positive")
        soc_var = Variable(m, name="soc_var", domain=[t], type="positive")
        shortfall = Variable(m, name="shortfall", domain=[t], type="positive")
        obj_var = Variable(m, name="obj_var")

        q_ID.lo[t] = -BATTERY_POWER_KW
        q_ID.up[t] = SOLAR_CAPACITY_KW + BATTERY_POWER_KW
        p_ch.up[t] = BATTERY_POWER_KW
        p_dis.up[t] = BATTERY_POWER_KW
        soc_var.up[t] = BATTERY_CAPACITY_KWH
        soc_var.lo[t] = soc_min_kwh

        soc_init_eq = Equation(m, name="soc_init_eq")
        soc_init_eq[...] = (
            soc_var["t0"] == soc_current + ETA * p_ch["t0"] - p_dis["t0"] / ETA
        )
        soc_dyn_eq = Equation(m, name="soc_dyn_eq", domain=[t_dyn])
        soc_dyn_eq[t_dyn] = (
            soc_var[t_dyn]
            == soc_var[t_dyn.lag(1)] + ETA * p_ch[t_dyn] - p_dis[t_dyn] / ETA
        )
        soc_final_eq = Equation(m, name="soc_final_eq")
        soc_final_eq[...] = soc_var["t23"] >= soc_init_kwh

        port_ub_eq = Equation(m, name="port_ub_eq", domain=[t])
        port_ub_eq[t] = q_da_par[t] + q_ID[t] <= gen_par[t] + p_dis[t] - p_ch[t]

        port_lb_eq = Equation(m, name="port_lb_eq", domain=[t])
        port_lb_eq[t] = q_da_par[t] + q_ID[t] >= -p_ch[t]

        shortfall_eq = Equation(m, name="shortfall_eq", domain=[t])
        shortfall_eq[t] = shortfall[t] >= q_da_par[t] - gen_par[t] - p_dis[t]

        obj_eq = Equation(m, name="obj_eq")
        obj_eq[...] = obj_var == Sum(
            t,
            q_ID[t] * p_id_par[t]
            - C_DEG * (p_ch[t] + p_dis[t])
            - 1.20 * shortfall[t] * p_id_par[t],
        )

        model = Model(
            m,
            name="id_day_model",
            equations=m.getEquations(),
            problem="LP",
            sense=Sense.MAX,
            objective=obj_var,
        )
        model.solve(output=io.StringIO())

        if q_ID.records is None:
            return fallback

        q_id_ser = q_ID.records.set_index("t")["level"].reindex(time_labels).fillna(0.0)
        p_ch_ser = p_ch.records.set_index("t")["level"].reindex(time_labels).fillna(0.0)
        p_dis_ser = p_dis.records.set_index("t")["level"].reindex(time_labels).fillna(0.0)

        return {"q_ID": q_id_ser, "p_ch": p_ch_ser, "p_dis": p_dis_ser}

    except Exception:
        return fallback
