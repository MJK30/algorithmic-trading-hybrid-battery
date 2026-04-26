"""
EDA and data quality tests for ENTSO-E DA prices + solar generation.
Run after data_fetcher.fetch_all_data() has written both CSVs.

Outputs:
    results/eda/01_price_timeseries.png
    results/eda/02_solar_timeseries.png
    results/eda/03_daily_profiles.png
    results/eda/04_price_solar_correlation.png
    results/eda/05_negative_price_analysis.png
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

RESULTS_DIR = 'results/eda'
os.makedirs(RESULTS_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 120,
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

MONTH_COLORS = {1: '#E07A5F', 2: '#F2CC8F', 3: '#81B29A'}
MONTH_NAMES  = {1: 'January', 2: 'February', 3: 'March'}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data():
    prices = pd.read_csv('data/raw/entsoe_prices.csv', index_col=0)
    solar  = pd.read_csv('data/raw/solar_generation.csv', index_col=0)

    # Parse to DatetimeIndex; timestamps in CSV have tz offset (e.g. +01:00)
    prices.index = pd.to_datetime(prices.index, utc=True).tz_convert('Europe/Brussels')
    solar.index  = pd.to_datetime(solar.index,  utc=True).tz_convert('Europe/Brussels')

    return prices, solar


def merge(prices, solar):
    df = prices.join(solar[['solar_kw', 'capacity_factor']], how='inner')
    df['hour']  = df.index.hour
    df['month'] = df.index.month
    df['date']  = df.index.date
    return df


# ── Tests ─────────────────────────────────────────────────────────────────────

def run_tests(prices, solar):
    print("\n" + "=" * 60)
    print("DATA QUALITY TESTS")
    print("=" * 60)

    results = []

    def chk(name, passed, detail):
        results.append((name, passed, detail))
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}]  {name}: {detail}")

    # 1. Row count: Q1 2024 = 91 days x 24 h = 2184 rows (allow +/-2 for DST boundary)
    expected = 91 * 24
    chk("Price row count",
        abs(len(prices) - expected) <= 2,
        f"{len(prices)} rows  (expected ~{expected})")

    chk("Solar row count",
        abs(len(solar) - expected) <= 2,
        f"{len(solar)} rows  (expected ~{expected})")

    # 2. No NaN
    nan_p = prices['price'].isna().sum()
    chk("Price - no NaN", nan_p == 0, f"{nan_p} NaN values")

    nan_s = solar['solar_kw'].isna().sum()
    chk("Solar - no NaN", nan_s == 0, f"{nan_s} NaN values")

    # 3. Date coverage
    p_start, p_end = prices.index[0].date(), prices.index[-1].date()
    chk("Price date range",
        str(p_start) == '2024-01-01' and str(p_end) >= '2024-03-31',
        f"{p_start} to {p_end}")

    s_start, s_end = solar.index[0].date(), solar.index[-1].date()
    chk("Solar date range",
        str(s_start) == '2024-01-01' and str(s_end) >= '2024-03-31',
        f"{s_start} to {s_end}")

    # 4. Reasonable price bounds
    p_min, p_max = prices['price'].min(), prices['price'].max()
    chk("Price range sane (-500..3000 EUR/MWh)",
        -500 < p_min and p_max < 3_000,
        f"min={p_min:.1f}  max={p_max:.1f} EUR/MWh")

    # 5. Solar bounds
    s_min, s_max = solar['solar_kw'].min(), solar['solar_kw'].max()
    chk("Solar in [0, 50] kW",
        s_min >= 0 and s_max <= 50.01,
        f"min={s_min:.3f}  max={s_max:.3f} kW")

    # 6. Hourly resolution: all gaps exactly 1 h
    price_gaps = prices.index.to_series().diff().dropna()
    chk("Price - hourly resolution",
        (price_gaps == pd.Timedelta('1h')).all(),
        "all 1h gaps" if (price_gaps == pd.Timedelta('1h')).all() else "gaps detected")

    solar_gaps = solar.index.to_series().diff().dropna()
    chk("Solar - hourly resolution",
        (solar_gaps == pd.Timedelta('1h')).all(),
        "all 1h gaps" if (solar_gaps == pd.Timedelta('1h')).all() else "gaps detected")

    # 7. Solar near-zero at night (hours 0-4 and 21-23 CET)
    night = solar[solar.index.hour.isin([0, 1, 2, 3, 4, 21, 22, 23])]['solar_kw']
    max_night = night.max()
    chk("Solar near-zero at night",
        max_night < 1.0,
        f"max night value = {max_night:.3f} kW")

    # 8. Timestamps align between the two datasets (allow <=2 boundary rows missing)
    merged_len = len(prices.join(solar[['solar_kw']], how='inner'))
    chk("Price/solar timestamps align",
        len(prices) - merged_len <= 2,
        f"{merged_len} / {len(prices)} matching rows (boundary difference is expected)")

    n_pass = sum(1 for _, p, _ in results if p)
    print(f"\n  {n_pass}/{len(results)} tests passed\n")
    return n_pass == len(results)


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_price_timeseries(df):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1.plot(df.index, df['price'], color='#2E86AB', lw=0.7, alpha=0.85)
    ax1.axhline(0, color='#E07A5F', lw=0.9, ls='--', label='Zero price')
    ax1.fill_between(df.index, df['price'], 0,
                     where=(df['price'] < 0), color='#E07A5F', alpha=0.35,
                     label='Negative price hours')
    neg_h = (df['price'] < 0).sum()
    ax1.set_ylabel('DA Price (EUR/MWh)')
    ax1.set_title('Day-Ahead Electricity Prices - DE_LU  Q1 2024')
    ax1.legend(fontsize=9, loc='upper right')
    ax1.text(0.01, 0.97,
             f"Mean: {df['price'].mean():.1f}   Std: {df['price'].std():.1f}   "
             f"Max: {df['price'].max():.0f}   Min: {df['price'].min():.0f}   "
             f"Negative hours: {neg_h}",
             transform=ax1.transAxes, fontsize=8.5, va='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))

    weekly = df['price'].resample('7D').mean()
    ax2.bar(weekly.index, weekly.values, width=5.5, color='#2E86AB', alpha=0.75)
    ax2.axhline(0, color='#E07A5F', lw=0.8, ls='--')
    ax2.set_ylabel('Weekly Mean (EUR/MWh)')
    ax2.set_title('Weekly Average DA Price')
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=40, ha='right')

    plt.tight_layout()
    path = f'{RESULTS_DIR}/01_price_timeseries.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_solar_timeseries(df):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1.plot(df.index, df['solar_kw'], color='#F4A261', lw=0.5, alpha=0.8)
    ax1.axhline(50, color='green', lw=0.8, ls='--', alpha=0.6, label='Nameplate (50 kW)')
    ax1.axhline(df['solar_kw'].mean(), color='gray', lw=1, ls=':',
                label=f"Period mean: {df['solar_kw'].mean():.2f} kW")
    ax1.set_ylabel('Plant Output (kW)')
    ax1.set_title('Scaled Solar PV Generation - 50 kW Plant  Q1 2024')
    ax1.legend(fontsize=9)

    daily_kwh = df.groupby('date')['solar_kw'].sum()
    daily_kwh.index = pd.to_datetime(daily_kwh.index)
    bar_colors = [MONTH_COLORS.get(d.month, '#81B29A') for d in daily_kwh.index]
    ax2.bar(daily_kwh.index, daily_kwh.values, width=0.85, color=bar_colors, alpha=0.8)
    ax2.set_ylabel('Daily Yield (kWh/day)')
    ax2.set_title('Daily Solar Energy Yield   (Red = Jan, Yellow = Feb, Green = Mar)')
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=40, ha='right')

    plt.tight_layout()
    path = f'{RESULTS_DIR}/02_solar_timeseries.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_daily_profiles(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Price profiles
    overall_p = df.groupby('hour')['price'].mean()
    ax1.plot(overall_p.index, overall_p.values,
             color='#2E86AB', lw=2.5, zorder=5, label='Q1 mean')
    for m, color in MONTH_COLORS.items():
        monthly = df[df['month'] == m].groupby('hour')['price'].mean()
        ax1.plot(monthly.index, monthly.values,
                 color=color, lw=1.5, ls='--', alpha=0.85, label=MONTH_NAMES[m])
    ax1.axhline(0, color='#E07A5F', lw=0.8, ls=':')
    ax1.set_xlabel('Hour of Day (CET)')
    ax1.set_ylabel('Mean DA Price (EUR/MWh)')
    ax1.set_title('Average Hourly Price Profile')
    ax1.set_xticks(range(0, 24, 2))
    ax1.legend()

    # Solar profiles
    overall_s = df.groupby('hour')['solar_kw'].mean()
    ax2.fill_between(overall_s.index, overall_s.values, alpha=0.2, color='#F4A261')
    ax2.plot(overall_s.index, overall_s.values,
             color='#F4A261', lw=2.5, zorder=5, label='Q1 mean')
    for m, color in MONTH_COLORS.items():
        monthly = df[df['month'] == m].groupby('hour')['solar_kw'].mean()
        ax2.plot(monthly.index, monthly.values,
                 color=color, lw=1.5, ls='--', alpha=0.85, label=MONTH_NAMES[m])
    ax2.set_xlabel('Hour of Day (CET)')
    ax2.set_ylabel('Mean Solar Output (kW)')
    ax2.set_title('Average Hourly Solar Generation Profile')
    ax2.set_xticks(range(0, 24, 2))
    ax2.legend()

    fig.suptitle('Average Daily Profiles - Q1 2024', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = f'{RESULTS_DIR}/03_daily_profiles.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_price_solar_correlation(df):
    daylight = df[df['solar_kw'] > 0.5].copy()
    corr_all = daylight['solar_kw'].corr(daylight['price'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter by month
    for m, color in MONTH_COLORS.items():
        sub = daylight[daylight['month'] == m]
        ax1.scatter(sub['solar_kw'], sub['price'],
                    c=color, alpha=0.25, s=7, label=MONTH_NAMES[m])

    x_fit = np.linspace(daylight['solar_kw'].min(), daylight['solar_kw'].max(), 200)
    z = np.polyfit(daylight['solar_kw'], daylight['price'], 1)
    ax1.plot(x_fit, np.poly1d(z)(x_fit), 'k--', lw=1.5, label=f'Trend  r={corr_all:.2f}')
    ax1.set_xlabel('Solar Output (kW)')
    ax1.set_ylabel('DA Price (EUR/MWh)')
    ax1.set_title('Solar Generation vs DA Price (daylight hours only)')
    ax1.legend()

    # Pearson r by hour of day
    hourly_corr = (df.groupby('hour')
                     .apply(lambda g: g['solar_kw'].corr(g['price'])
                            if len(g) > 5 else np.nan, include_groups=False))
    bar_colors = ['#E07A5F' if v < 0 else '#81B29A' for v in hourly_corr]
    ax2.bar(hourly_corr.index, hourly_corr.values, color=bar_colors, alpha=0.85)
    ax2.axhline(0, color='black', lw=0.8)
    ax2.set_xlabel('Hour of Day (CET)')
    ax2.set_ylabel('Pearson r  (price vs solar)')
    ax2.set_title('Price-Solar Correlation by Hour')
    ax2.set_xticks(range(0, 24, 2))

    fig.suptitle('Price-Solar Correlation Analysis  Q1 2024', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = f'{RESULTS_DIR}/04_price_solar_correlation.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_negative_price_analysis(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Negative price count by hour
    neg_by_hour = df.groupby('hour').apply(
        lambda g: (g['price'] < 0).sum(), include_groups=False
    )
    ax1.bar(neg_by_hour.index, neg_by_hour.values, color='#E07A5F', alpha=0.85)
    ax1.set_xlabel('Hour of Day (CET)')
    ax1.set_ylabel('Count of Negative-Price Hours')
    ax1.set_title('When Do Negative Prices Occur?')
    ax1.set_xticks(range(0, 24, 2))

    # Solar distribution: all hours vs negative-price hours
    neg_mask = df['price'] < 0
    ax2.hist(df['solar_kw'],          bins=30, alpha=0.5, color='#2E86AB',
             density=True, label='All hours')
    ax2.hist(df.loc[neg_mask, 'solar_kw'], bins=20, alpha=0.75, color='#E07A5F',
             density=True, label='Negative-price hours')
    ax2.set_xlabel('Solar Output (kW)')
    ax2.set_ylabel('Density')
    ax2.set_title('Solar Output: All Hours vs Negative-Price Hours')
    ax2.legend()

    fig.suptitle('Negative Price Analysis - Q1 2024', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = f'{RESULTS_DIR}/05_negative_price_analysis.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ── Insight summary ───────────────────────────────────────────────────────────

def print_insights(df):
    print("\n" + "=" * 60)
    print("KEY INSIGHTS FOR OPTIMIZATION STRATEGY")
    print("=" * 60)

    neg_h   = (df['price'] < 0).sum()
    neg_pct = neg_h / len(df) * 100
    print(f"\n1. NEGATIVE PRICES")
    print(f"   {neg_h} hours ({neg_pct:.1f}%)  are negative.")
    print(f"   Battery must charge during these to avoid DA shortfall penalties.")

    daylight = df[df['solar_kw'] > 0.5]
    r = daylight['solar_kw'].corr(daylight['price'])
    print(f"\n2. PRICE-SOLAR CORRELATION  (daylight hours)")
    print(f"   Pearson r = {r:.3f}")
    direction = "Negative as expected - solar pushes prices down." if r < 0 else "Positive - verify data."
    print(f"   {direction}")
    print(f"   This correlation is why withholding DA volume is valuable: "
          f"you over-commit precisely when prices are worst.")

    peak_solar_h = df.groupby('hour')['solar_kw'].mean().idxmax()
    peak_price_h = df.groupby('hour')['price'].mean().idxmax()
    offset = peak_price_h - peak_solar_h
    print(f"\n3. TIMING MISMATCH")
    print(f"   Peak solar:  hour {peak_solar_h:02d}:00 CET")
    print(f"   Peak price:  hour {peak_price_h:02d}:00 CET")
    print(f"   Offset: {offset:+d} h  -> Battery can shift generation to capture peak price hour.")

    daily_peak = df.groupby('date')['solar_kw'].max()
    cloudy_days = (daily_peak < 5).sum()
    print(f"\n4. SOLAR VARIABILITY")
    print(f"   Days with peak < 5 kW (effectively overcast): {cloudy_days} / {len(daily_peak)}")
    print(f"   On these days, over-committing DA triggers imbalance penalties.")
    print(f"   The two-stage model's conservative DA bid is most valuable here.")

    p5  = df['price'].quantile(0.05)
    p95 = df['price'].quantile(0.95)
    spread = p95 - p5
    print(f"\n5. ID PRICE SPIKE OPPORTUNITY")
    print(f"   P5={p5:.1f}  P95={p95:.1f}  Spread={spread:.1f} EUR/MWh")
    print(f"   Wide P5-P95 spread = large ID correction value when forecast errors occur.")

    jan_mean = df[df['month'] == 1]['price'].mean()
    mar_mean = df[df['month'] == 3]['price'].mean()
    jan_solar = df[df['month'] == 1]['solar_kw'].mean()
    mar_solar = df[df['month'] == 3]['solar_kw'].mean()
    print(f"\n6. SEASONAL TREND")
    print(f"   January  - avg price: {jan_mean:.1f} EUR/MWh   avg solar: {jan_solar:.2f} kW")
    print(f"   March    - avg price: {mar_mean:.1f} EUR/MWh   avg solar: {mar_solar:.2f} kW")
    print(f"   More solar in March -> lower prices in March. Strategy value increases.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading CSVs...")
    prices, solar = load_data()

    all_passed = run_tests(prices, solar)

    df = merge(prices, solar)

    print("\nGenerating plots...")
    plot_price_timeseries(df)
    plot_solar_timeseries(df)
    plot_daily_profiles(df)
    plot_price_solar_correlation(df)
    plot_negative_price_analysis(df)

    print_insights(df)

    print(f"\n{'All tests passed.' if all_passed else 'Some tests FAILED - check output above.'}")
    print(f"Plots saved to {RESULTS_DIR}/")
