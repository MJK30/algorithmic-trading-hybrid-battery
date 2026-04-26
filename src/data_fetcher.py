import os
import pandas as pd
from entsoe import EntsoePandasClient
from dotenv import load_dotenv

load_dotenv()

# Approximate installed solar PV capacity for DE_LU in early 2024.
# Germany: ~81.5 GW, Luxembourg: ~0.5 GW. Used to scale aggregate MW -> plant kW.
DE_LU_SOLAR_INSTALLED_MW = 82_000


def fetch_entsoe_prices(country_code='DE_LU', start_date='2024-01-01', end_date='2024-04-01'):
    """Fetch hourly DA prices from ENTSO-E for the given date range.

    end_date is exclusive (set to 2024-04-01 to get all of 2024-03-31).
    Returns DataFrame with DatetimeIndex (CET) and column 'price' in EUR/MWh.
    """
    api_key = os.getenv('ENTSOE_API_KEY')
    if not api_key:
        raise ValueError("ENTSOE_API_KEY not set in .env")

    client = EntsoePandasClient(api_key=api_key)
    start = pd.Timestamp(start_date, tz='Europe/Brussels')
    end   = pd.Timestamp(end_date,   tz='Europe/Brussels')

    ts = client.query_day_ahead_prices(country_code, start=start, end=end)
    df = ts.to_frame(name='price')
    df.index.name = 'datetime'
    # DE_LU DA prices are published hourly but resample defensively
    df = df.resample('h').mean()

    os.makedirs('data/raw', exist_ok=True)
    df.to_csv('data/raw/entsoe_prices.csv')
    print(f"[prices]  {len(df)} hourly records  |  "
          f"{df.index[0].date()} to {df.index[-1].date()}")
    return df


def fetch_solar_generation(
    country_code='DE_LU',
    start_date='2024-01-01',
    end_date='2024-04-01',
    plant_capacity_kw=50,
    installed_capacity_mw=DE_LU_SOLAR_INSTALLED_MW,
):
    """Fetch actual solar PV generation (B16) from ENTSO-E and scale to a 50 kW plant.

    Scaling: capacity_factor(t) = actual_generation_mw(t) / installed_capacity_mw
             plant_output_kw(t) = capacity_factor(t) * plant_capacity_kw

    Returns DataFrame with DatetimeIndex (CET) and columns:
        solar_mw        – aggregate DE_LU solar in MW (raw from ENTSO-E)
        capacity_factor – fraction of installed capacity actually generating
        solar_kw        – scaled to our 50 kW plant, clipped to [0, 50]
    """
    api_key = os.getenv('ENTSOE_API_KEY')
    if not api_key:
        raise ValueError("ENTSOE_API_KEY not set in .env")

    client = EntsoePandasClient(api_key=api_key)
    start = pd.Timestamp(start_date, tz='Europe/Brussels')
    end   = pd.Timestamp(end_date,   tz='Europe/Brussels')

    gen = client.query_generation(country_code, start=start, end=end, psr_type='B16')

    # Flatten multi-index columns (ENTSO-E returns ('Solar','Actual Aggregated') etc.)
    if isinstance(gen.columns, pd.MultiIndex):
        agg_cols = [c for c in gen.columns if 'Aggregated' in c[1]]
        if agg_cols:
            gen = gen[agg_cols]
        gen.columns = [c[0] if isinstance(c, tuple) else c for c in gen.columns]

    # Sum across any remaining columns (e.g. multiple solar entries) -> single MW series
    solar_mw = gen.sum(axis=1)
    solar_mw.name = 'solar_mw'

    # ENTSO-E generation is often at 15-min resolution for DE — resample to hourly mean
    solar_mw = solar_mw.resample('h').mean()

    # Night-time hours legitimately have no generation; forward-fill any small gaps,
    # then replace remaining NaN (full-hour gaps) with 0.
    solar_mw = solar_mw.fillna(0.0)

    capacity_factor = solar_mw / installed_capacity_mw
    solar_kw = (capacity_factor * plant_capacity_kw).clip(0, plant_capacity_kw)

    df = pd.DataFrame({
        'solar_mw':        solar_mw,
        'capacity_factor': capacity_factor,
        'solar_kw':        solar_kw,
    })
    df.index.name = 'datetime'

    os.makedirs('data/raw', exist_ok=True)
    df.to_csv('data/raw/solar_generation.csv')
    print(f"[solar]   {len(df)} hourly records  |  "
          f"{df.index[0].date()} to {df.index[-1].date()}  |  "
          f"peak={solar_kw.max():.2f} kW  mean_cf={capacity_factor.mean():.3f}")
    return df


def fetch_all_data(
    country_code='DE_LU',
    start_date='2024-01-01',
    end_date='2024-04-01',
    plant_capacity_kw=50,
):
    """Fetch DA prices and solar generation in one call. Returns (prices_df, solar_df)."""
    print("=== Fetching DA prices ===")
    prices = fetch_entsoe_prices(country_code, start_date, end_date)

    print("\n=== Fetching solar generation ===")
    solar = fetch_solar_generation(country_code, start_date, end_date, plant_capacity_kw)

    return prices, solar


if __name__ == "__main__":
    fetch_all_data()
