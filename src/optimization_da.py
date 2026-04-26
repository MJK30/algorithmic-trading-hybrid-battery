"""
optimization_da.py
------------------
Stage 1: Two-stage stochastic LP for Day-Ahead commitment.

q_DA[t] has domain [t] only — no scenario index.  This is the
non-anticipativity constraint: one locked DA bid across all scenarios.

All scenario-indexed variables (q_ID, p_ch, p_dis, soc, shortfall, profit, aux)
ensure feasibility for every realisation of generation and ID prices jointly.

Objective: (1-lambda)*E[profit] + lambda*CVaR_alpha

Problem type: LP — objective and all constraints are linear.
  (p_DA[t] is a fixed parameter, not a variable, so q_DA*p_DA is linear.)
"""

import io
import numpy as np
import pandas as pd
from gamspy import Container, Set, Parameter, Variable, Equation, Sum, Model, Sense

# ---- Asset / model constants ------------------------------------------------
SOLAR_CAPACITY_KW = 50.0
BATTERY_CAPACITY_KWH = 100.0
BATTERY_POWER_KW = 50.0
ETA = 0.90  # charge and discharge efficiency
C_DEG = 0.08  # EUR/kWh degradation cost
SOC_MIN_FRAC = 0.05
SOC_INIT_FRAC = 0.50
LAMBDA_RISK = 0.30  # 0 = risk-neutral, 1 = pure CVaR
ALPHA_CONF = 0.95  # CVaR confidence level
PENALTY_FACTOR = 1.20  # imbalance price = DA price * 1.20


def _to_long(df: pd.DataFrame) -> pd.DataFrame:
    """Melt [T x S] DataFrame (index=t-labels, cols=s-labels) to ['s','t','value']."""
    long = df.stack().reset_index()
    long.columns = ["t", "s", "value"]
    return long[["s", "t", "value"]]


def solve_DA_stage(
    p_DA: pd.Series,
    gen_scenarios: pd.DataFrame,
    price_ID_scenarios: pd.DataFrame,
) -> pd.Series:
    """
    Solve the two-stage stochastic LP and return the locked DA commitment.

    Parameters
    ----------
    p_DA               : length 24, index t0..t23, EUR/MWh  (certain DA price)
    gen_scenarios      : [24 x S], index t0..t23, cols s0..s(S-1), kW
    price_ID_scenarios : [24 x S], index t0..t23, cols s0..s(S-1), EUR/MWh

    Returns
    -------
    pd.Series, length 24, index t0..t23, kW  (q_DA commitment)
    """
    time_labels = [f"t{i}" for i in range(24)]
    num_scenarios = gen_scenarios.shape[1]
    scenario_labels = [f"s{i}" for i in range(num_scenarios)]
    fallback = pd.Series(0.0, index=time_labels)

    # ---- Normalise inputs to t0..t23 / s0..s(n-1) ----------------------------
    gen = gen_scenarios.copy()
    gen.index = time_labels
    gen.columns = scenario_labels

    p_id = price_ID_scenarios.copy()
    p_id.index = time_labels
    p_id.columns = scenario_labels

    prob_val = 1.0 / num_scenarios
    soc_init_kwh = BATTERY_CAPACITY_KWH * SOC_INIT_FRAC  # 50.0 kWh
    soc_min_kwh = BATTERY_CAPACITY_KWH * SOC_MIN_FRAC  # 5.0 kWh

    # ---- Build records for GAMSPy parameters ----------------------------------
    gen_long = _to_long(gen)  # columns: ['s','t','value']
    p_id_long = _to_long(p_id)

    p_DA_rec = pd.DataFrame({"t": time_labels, "value": p_DA.values})
    prob_rec = pd.DataFrame({"s": scenario_labels, "value": [prob_val] * num_scenarios})
    # Per-hour mean generation across scenarios — upper bound for q_DA.
    # This reserves the battery entirely for ID arbitrage (charge low, discharge high).
    # Without this, the DA optimizer commits battery at nighttime, the ID stage can't
    # do profitable arbitrage, and round-trip efficiency losses make the strategy negative.
    gen_mean_rec = pd.DataFrame({"t": time_labels, "value": gen.mean(axis=1).values})

    # ---- GAMSPy model ---------------------------------------------------------
    try:
        m = Container()

        # Sets
        t = Set(m, name="t", records=time_labels, description="hours")
        s = Set(m, name="s", records=scenario_labels, description="scenarios")
        t_dyn = Set(
            m,
            name="t_dyn",
            domain=[t],
            records=time_labels[1:],
            description="hours t1..t23 for SOC dynamics",
        )

        # Parameters
        p_DA_par = Parameter(m, name="p_DA_par", domain=[t], records=p_DA_rec)
        gen_par = Parameter(m, name="gen_par", domain=[s, t], records=gen_long)
        p_id_par = Parameter(m, name="p_id_par", domain=[s, t], records=p_id_long)
        prob = Parameter(m, name="prob", domain=[s], records=prob_rec)
        gen_mean_par = Parameter(m, name="gen_mean_par", domain=[t], records=gen_mean_rec)

        # Variables
        # q_DA: [t] only — non-anticipativity enforced by construction
        q_DA = Variable(m, name="q_DA", domain=[t], type="positive")
        q_ID = Variable(m, name="q_ID", domain=[s, t])  # free: negative = buyback
        p_ch = Variable(m, name="p_ch", domain=[s, t], type="positive")
        p_dis = Variable(m, name="p_dis", domain=[s, t], type="positive")
        soc_var = Variable(m, name="soc_var", domain=[s, t], type="positive")
        shortfall = Variable(m, name="shortfall", domain=[s, t], type="positive")
        profit = Variable(m, name="profit", domain=[s])  # free
        aux = Variable(m, name="aux", domain=[s], type="positive")
        zeta = Variable(m, name="zeta")  # free scalar (VaR)
        obj_var = Variable(m, name="obj_var")  # free scalar objective

        # Variable bounds
        q_DA.lo[t] = 0.0
        # q_DA bounded above by mean scenario generation per hour.
        # This prevents committing battery power in DA. The battery is
        # reserved entirely for ID arbitrage (charge at trough, discharge at peak).
        # Without this bound, DA commits battery at nighttime; the ID stage can't
        # then do profitable arbitrage and round-trip losses make the strategy negative.
        q_DA.up[t] = gen_mean_par[t]
        q_ID.lo[s, t] = -BATTERY_POWER_KW  # can buy back up to 50 kW
        q_ID.up[s, t] = SOLAR_CAPACITY_KW + BATTERY_POWER_KW
        p_ch.up[s, t] = BATTERY_POWER_KW
        p_dis.up[s, t] = BATTERY_POWER_KW
        soc_var.up[s, t] = BATTERY_CAPACITY_KWH
        soc_var.lo[s, t] = soc_min_kwh

        # ---- Constraints ------------------------------------------------------

        # 1. SOC initial condition: start from soc_init, apply first-hour dispatch
        soc_init_eq = Equation(m, name="soc_init_eq", domain=[s])
        soc_init_eq[s] = (
            soc_var[s, "t0"]
            == soc_init_kwh + ETA * p_ch[s, "t0"] - p_dis[s, "t0"] / ETA
        )

        # 2. SOC dynamics t1..t23: soc[t] = soc[t-1] + eta*p_ch[t] - p_dis[t]/eta
        soc_dyn_eq = Equation(m, name="soc_dyn_eq", domain=[s, t_dyn])
        soc_dyn_eq[s, t_dyn] = (
            soc_var[s, t_dyn]
            == soc_var[s, t_dyn.lag(1)] + ETA * p_ch[s, t_dyn] - p_dis[s, t_dyn] / ETA
        )

        # 3. Final SOC: return battery to at least soc_init at end of day
        soc_final_eq = Equation(m, name="soc_final_eq", domain=[s])
        soc_final_eq[s] = soc_var[s, "t23"] >= soc_init_kwh

        # 4. Portfolio upper bound (energy balance): net market sales cannot exceed
        #    available energy = generation + discharge - charging.
        #    The -p_ch term is critical: charging reduces energy available for sale.
        #    Without it the LP can charge "for free" while selling discharge (phantom cycling).
        port_ub_eq = Equation(m, name="port_ub_eq", domain=[s, t])
        port_ub_eq[s, t] = q_DA[t] + q_ID[s, t] <= gen_par[s, t] + p_dis[s, t] - p_ch[s, t]

        # 5. Portfolio lower bound: can buy back up to charge power (q negative)
        port_lb_eq = Equation(m, name="port_lb_eq", domain=[s, t])
        port_lb_eq[s, t] = q_DA[t] + q_ID[s, t] >= -p_ch[s, t]

        # 6. Shortfall: DA commitment vs available generation + discharge.
        shortfall_eq = Equation(m, name="shortfall_eq", domain=[s, t])
        shortfall_eq[s, t] = shortfall[s, t] >= q_DA[t] - gen_par[s, t] - p_dis[s, t]

        # 7. CVaR auxiliary: aux[s] >= zeta - profit[s], aux >= 0 (type enforces lb=0)
        cvar_aux_eq = Equation(m, name="cvar_aux_eq", domain=[s])
        cvar_aux_eq[s] = aux[s] >= zeta - profit[s]

        # 8. Profit per scenario
        #    Penalty: shortfall * p_DA * PENALTY_FACTOR
        #    (imbalance price = DA price * 1.20; shortfall in kW, price in EUR/MWh)
        profit_def_eq = Equation(m, name="profit_def_eq", domain=[s])
        profit_def_eq[s] = profit[s] == Sum(
            t,
            q_DA[t] * p_DA_par[t]
            + q_ID[s, t] * p_id_par[s, t]
            - PENALTY_FACTOR * shortfall[s, t] * p_DA_par[t]
            - C_DEG * (p_ch[s, t] + p_dis[s, t]),
        )

        # 9. Objective: weighted sum of expected profit and CVaR
        #    CVaR_alpha = zeta - 1/(1-alpha) * E[max(zeta - profit, 0)]
        #    aux[s] >= zeta - profit[s], aux >= 0  =>  E[aux] = E[max(zeta-profit, 0)]
        obj_eq = Equation(m, name="obj_eq")
        obj_eq[...] = obj_var == (
            (1.0 - LAMBDA_RISK) * Sum(s, prob[s] * profit[s])
            + LAMBDA_RISK
            * (zeta - (1.0 / (1.0 - ALPHA_CONF)) * Sum(s, prob[s] * aux[s]))
        )

        # ---- Solve ------------------------------------------------------------
        model = Model(
            m,
            name="da_model",
            equations=m.getEquations(),
            problem="LP",
            sense=Sense.MAX,
            objective=obj_var,
        )
        model.solve(output=io.StringIO())  # suppress verbose solver log

        if q_DA.records is None:
            return fallback

        result = q_DA.records.set_index("t")["level"]
        result = result.reindex(time_labels).fillna(0.0)
        return result

    except Exception:
        return fallback
