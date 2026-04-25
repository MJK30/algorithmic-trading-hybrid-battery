# Berlin Battery Hackathon — Problem 2
# Algorithmic Trading for Battery and Hybrid Parks

A two-stage stochastic optimization framework for jointly trading a **50 kW solar generator + 100 kWh battery** on the German Day-Ahead (DA) and Intraday (ID) electricity markets.

---

## The Problem

Manual and rule-based strategies leave revenue on the table because they do not jointly optimize three interacting decisions:
1. How much solar generation to commit DA vs. withhold for ID
2. When to charge/discharge the battery across both markets to exploit price differences
3. How much battery capacity to withhold from DA to preserve optionality for ID price spikes

**Baseline to beat:** sell 100% of forecast solar at the DA spot price, no battery optimization.

---

## Solution Architecture

### Stage 1 — Day-Ahead Stochastic LP (`src/optimization_da.py`)
Runs once the night before. Uses 10 scenarios for both solar generation and ID prices. Produces `q_DA[t]` for all 24 hours. Non-anticipativity is enforced by construction: `q_DA` has no scenario index.

### Stage 2 — Rolling Intrinsic ID Correction (`src/optimization_id.py`)
Deterministic LP that re-solves hourly during delivery using realized information. Locks in hour `h` decisions and advances to `h+1`.

### Backtesting (`src/backtesting.py`)
Day-by-day loop over real ENTSO-E DE_LU price data (2024-Q1). Computes revenue under the optimized strategy and the naive baseline.

---

## Asset Parameters

| Parameter | Value |
|---|---|
| Solar capacity | 50 kW |
| Battery capacity | 100 kWh |
| Battery power | 50 kW |
| Round-trip efficiency | 90% (each side) |
| Degradation cost | €0.08/kWh cycled |
| Risk weight λ | 0.30 |
| CVaR confidence α | 95% |
| Imbalance penalty | 1.20× DA price |

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your ENTSO-E API key
cp .env.example .env
# Edit .env and add your key

# 3. Run the full pipeline
python main.py
```

Results are written to `results/`.

---

## File Structure

```
src/
├── data_fetcher.py          # ENTSO-E DA price fetcher
├── price_paths.py           # ID price scenario generator
├── generation_scenarios.py  # Solar generation scenario generator
├── optimization_da.py       # Stage 1: two-stage stochastic LP
├── optimization_id.py       # Stage 2: rolling intrinsic LP
├── backtesting.py           # Day-by-day backtest loop
└── postprocessing.py        # Result plots

data/raw/entsoe_prices.csv   # Fetched ENTSO-E DA prices
results/backtest_results.csv # Per-day revenue comparison
```

---

> The original Risk-Aware ALADIN (ADMM-based VPP coordination) project is archived in `aladin/`.
