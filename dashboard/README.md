# Promotion uplift forecaster — V3

Streamlit dashboard forecasting promotional sales uplift with the V3 model: a
**50/50 CatBoost + deep-XGBoost ensemble** on 102 features. Future weeks are
produced by a **recursive forward forecast** that replays each series' sales
history exactly as in training.

What's new vs V2:

- **Ensemble** instead of a single XGBoost (worth ~1.6 WMAPE pts).
- **Plan-known promotion attributes**: the brand-aggregate effective price
  reduction (`price_index`, `effective_discount_from_price`, `discount_depth`)
  and store distribution (`Weighted/Numeric Distribution`, `dist_gap`). These
  were the single biggest accuracy lever found (a forecast-value-of-data
  analysis: distribution alone is worth ~4 pts, concentrated in the most
  promotion-intensive retailers).
- **Test WMAPE 21.1%** (V2: 28.6%), R²_log 0.98, R²_units 0.89, with a much
  tighter 95% conformal band (q95 0.58 vs 0.97) at ~95% coverage.

**Honest caveat:** the plan-known columns use *realised* values in training and
evaluation. At planning time the user supplies estimates (or accepts training
medians), so 21.1% is an upper bound on deployable accuracy. The realistic
deployable range is ~22–25%.

- **Causal benchmark** — improved DoubleML + Causal Forest with sales-history
  controls: credible promotion effect **+36–57%** overall, with strong retailer
  heterogeneity (per-store GATEs shown in-app).

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

All model and lookup artifacts are committed under `model/` and `artifacts/`.

## Tabs

1. **Single scenario** — retailer × brand × category + target week + mechanism,
   with optional overrides for the effective price reduction and weighted
   distribution. Shows forecast with/without promo, 95% band, causal benchmark,
   and an actual-vs-forecast chart.
2. **Scenario comparison** — forecast every mechanism at a fixed context, rank
   by uplift (each mechanism uses its training-median attributes).
3. **Batch upload** — Excel/CSV, one row per scenario.

### Batch schema

| column | type | notes |
| --- | --- | --- |
| `year` | int | ISO year |
| `week` | int | ISO week, 1–53 |
| `retailer` | str | one of the 13 retailer codes |
| `brand` | str | one of the ~31 brand codes |
| `category` | str | `SHOWER` · `TOOTHPASTE` · `DEODORANT` |
| `mechanism_class` | str | `no_promo` · `bogof` · `pct_off` · `multibuy_pct_off` · `fixed_price_bundle` · `fixed_price_single` |
| `mechanism_signature` *(optional)* | str | sub-option label, blank ⇒ class prior |
| `effective_discount_pct` *(optional)* | float | brand-aggregate price reduction %, blank ⇒ mechanism median |
| `weighted_distribution` *(optional)* | float | volume-weighted % of stores stocking the product, blank ⇒ series' recent level |

### About `effective_discount_pct`

This is **not** the headline mechanism discount. It is the average price
reduction across all of the brand's SKUs at that retailer that week: a 50%-off
promotion on a few SKUs typically moves the brand-aggregate price by only a few
percent. Leave it blank to use the training median for the chosen mechanism /
signature.

## How a forecast is assembled

- **Sales-history & stockpiling features** — replayed from observed history
  exactly as in training (validated bit-for-bit), recursively fed forward.
- **Promotion block** — flags from the chosen mechanism; numeric fields from
  training medians (mechanism / sub-signature).
- **Plan-known attributes** — intervening weeks: no promo (discount 0,
  distribution = series' recent median, which is very stable). Target week:
  user-supplied or median discount; user-supplied or recent-median distribution.
- **Target encodings / calendar / seasonality** — looked up / derived.

**Uplift** = `forecast(mechanism) − forecast(no promo)` for the same series/week.

## Caveats

- History runs to **2026-W17**; far horizons compound forecast error.
- The **distribution override is steep and partly correlational**: realised
  weighted distribution is close to 100 in high-volume weeks partly *because*
  of the sales (volume weighting), so lowering it in a scenario produces a
  larger drop than the pure causal effect of distribution. Prefer the default
  (the series' recent level) unless you have a real distribution plan.
- The ensemble uplift is **correlational**; the DML/Causal-Forest benchmark is
  the honest causal lower bound (it cannot rank mechanisms).
- Unseen retailer × brand × category combos have no history and are not
  forecastable.
- Accuracy at aggregate planning levels is far higher than the row-level
  WMAPE: ~4% on total volume, ~7% on weekly totals (V2 measurements).
