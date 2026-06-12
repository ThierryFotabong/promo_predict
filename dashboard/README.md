# Promotion uplift forecaster (improved_v2)

Streamlit dashboard that forecasts promotional sales uplift with the improved RQ3
model. Unlike the first version, this model's predictions are driven mostly by the
**product's own recent sales history**, so the dashboard produces future weeks by a
**recursive forward forecast**.

- **Predictive model** — tuned conservative XGBoost (depth 6) on `log_sales_units`,
  using 96 features: sales-history (lags / rolling means / EWMA / expanding mean),
  promo-timing & stockpiling features, target-encoded store/brand/category, calendar
  and seasonality, plus the chosen promotion mechanism. Duan smearing back-transform.
  **Test WMAPE 28.6%, R²_log 0.94, 95% conformal band (≈95% coverage).**
- **Causal benchmark** — improved DoubleML + Causal Forest with sales-history
  controls. The credible promotion effect is **+36–57%** (the old no-history estimate
  of +110% was inflated by demand-timing confounding).

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

All model and lookup artifacts are committed under `model/` and `artifacts/`; no
build step is required.

## Tabs

1. **Single scenario** — pick retailer × brand × category, a target week, and a
   mechanism. Shows the forecast with and without the promotion, the uplift, a 95%
   prediction band, the causal benchmark, and an actual-vs-forecast history chart.
2. **Scenario comparison** — fix the context, forecast every mechanism, rank by
   uplift. Answers "which mechanism is best for this series this week?"
3. **Batch upload** — upload Excel/CSV (one row per scenario), get the scored file.

### Batch schema

| column | type | notes |
| --- | --- | --- |
| `year` | int | ISO year, e.g. 2026 |
| `week` | int | ISO week, 1–53 |
| `retailer` | str | one of the 13 retailer codes (see in-app list) |
| `brand` | str | one of the ~31 brand codes |
| `category` | str | `SHOWER` · `TOOTHPASTE` · `DEODORANT` |
| `mechanism_class` | str | `no_promo` · `bogof` · `pct_off` · `multibuy_pct_off` · `fixed_price_bundle` · `fixed_price_single` |
| `mechanism_signature` *(optional)* | str | sub-option label, e.g. `50% off`. Blank → class-level prior. |

## How a forecast is assembled

The model needs each week's full 96-feature vector. The dashboard builds it as:

- **Sales-history & stockpiling features** — replayed from the series' observed
  weekly history exactly as in training (validated bit-for-bit). For weeks beyond the
  last observed week, predictions are fed back in recursively as the next lags.
- **Promotion block** — set from the chosen mechanism: flags directly, and the
  mechanism-specific numeric fields (`ipv_*`, `bogof_*`, …) from the training-set
  median for that mechanism / sub-signature. The no-promo baseline uses the observed
  no-promotion profile.
- **Target encodings / calendar / seasonality** — looked up / derived from the
  retailer, brand, category and the target year–week.

**Uplift** = `forecast(mechanism) − forecast(no promo)` for the same series and week.

### Assumption for future weeks

Between the last observed week and the target week, no promotion is assumed; the
chosen mechanism is applied only at the target week (baseline = no promo at the
target week). This isolates the mechanism's effect and keeps the two forecast paths
shared up to the target.

## Caveats

- The history runs to **2026-W17**. Forecasts a few weeks past that are informed
  short-horizon extrapolation; very long horizons compound forecast error.
- The XGBoost uplift is **correlational** (promotions coincide with high-demand
  timing). Use the **DML/Causal-Forest** benchmark as the honest causal lower bound.
- Retailer × brand × category combos not seen in training have no history and are not
  forecastable; the dashboard restricts dropdowns to valid series.
