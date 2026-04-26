"""
generation_scenarios.py
-----------------------
DA forecast for solar generation + scenario fan for Stage 1 optimization.

Forecast base: 14-day rolling mean of actuals at each hour-of-day.
Error distribution: empirical per-hour errors (actual - rolling forecast) from
all historical days that themselves had >= lookback_days of preceding data.
Scenarios: 1000 LHS paths drawn from empirical error CDFs, reduced to
num_scenarios representative paths via KMeans.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def generate_generation_scenarios(
    solar_df: pd.DataFrame,
    target_date,
    solar_capacity_kw: float = 50.0,
    num_scenarios: int = 10,
    lookback_days: int = 14,
    n_lhs: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    solar_df     : historical solar data with column 'solar_kw' and DatetimeIndex
    target_date  : the day being optimised (we use history strictly before this date)
    solar_capacity_kw : nameplate capacity for clipping [kW]
    num_scenarios : number of representative scenarios to return
    lookback_days : rolling window for DA forecast mean
    n_lhs        : LHS sample count before KMeans reduction

    Returns
    -------
    DataFrame [24 x num_scenarios], index t0..t23, columns s0..s(n-1), values in kW.
    """
    target_date = pd.Timestamp(target_date).normalize()
    time_labels = [f"t{h}" for h in range(24)]

    # --- pivot to [date x hour] matrix ------------------------------------------
    df = solar_df[['solar_kw']].copy()
    # Ensure DatetimeIndex and strip timezone
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None) if df.index.tz is None else df.index.tz_convert(None)
    df['date'] = df.index.normalize()
    df['hour'] = df.index.hour

    pivot = df.pivot_table(index='date', columns='hour', values='solar_kw', aggfunc='mean')
    pivot.index = pd.DatetimeIndex(pivot.index)
    pivot = pivot.reindex(columns=range(24), fill_value=0.0)

    all_dates = sorted(pivot.index.normalize().unique())
    prior_dates = [d for d in all_dates if d < target_date]

    if len(prior_dates) == 0:
        # No history at all — return zeros (degenerate day)
        return pd.DataFrame(0.0, index=time_labels, columns=[f"s{i}" for i in range(num_scenarios)])

    # --- DA forecast: mean of last lookback_days by hour -------------------------
    window_dates = prior_dates[-lookback_days:]
    forecast = pivot.loc[window_dates].mean(axis=0).values  # shape [24]

    # --- Empirical per-hour error distribution -----------------------------------
    # For each historical day d' that has >= lookback_days days before it,
    # compute error[d', h] = actual[d', h] - mean(actual[d'-lookback : d', h])
    errors = []
    date_index = {d: i for i, d in enumerate(all_dates)}

    for d_prime in prior_dates:
        idx = date_index[d_prime]
        if idx < lookback_days:
            continue  # insufficient preceding history for this day
        hist = all_dates[idx - lookback_days: idx]
        hist_forecast = pivot.loc[hist].mean(axis=0).values
        actual = pivot.loc[d_prime].values
        errors.append(actual - hist_forecast)

    if len(errors) < 2:
        # Fewer than 2 error samples — fall back to a Gaussian approximation
        sigma = 0.15 * np.maximum(forecast, 1.0)
        rng = np.random.default_rng(seed)
        samples = rng.normal(loc=forecast, scale=sigma, size=(n_lhs, 24))
    else:
        errors = np.array(errors)  # [n_err, 24]

        # LHS from empirical CDF per hour
        rng = np.random.default_rng(seed)
        samples = np.zeros((n_lhs, 24))
        strata_lo = np.linspace(0.0, 1.0, n_lhs + 1)[:-1]  # left edges of strata
        strata_width = 1.0 / n_lhs

        for h in range(24):
            err_h = np.sort(errors[:, h])
            n_err = len(err_h)
            # uniform samples within each stratum
            u = strata_lo + rng.uniform(0.0, strata_width, size=n_lhs)
            u = np.clip(u, 0.0, 1.0)
            # map uniform → empirical quantile
            emp_q = np.linspace(0.0, 1.0, n_err)
            sampled_err = np.interp(u, emp_q, err_h)
            samples[:, h] = forecast[h] + sampled_err

    # Clip to physical bounds
    samples = np.clip(samples, 0.0, solar_capacity_kw)

    # --- KMeans reduction --------------------------------------------------------
    kmeans = KMeans(n_clusters=num_scenarios, random_state=seed, n_init=10)
    kmeans.fit(samples)
    centers = np.clip(kmeans.cluster_centers_, 0.0, solar_capacity_kw)  # [num_scenarios, 24]

    return pd.DataFrame(
        centers.T,
        index=time_labels,
        columns=[f"s{i}" for i in range(num_scenarios)],
    )
