# Promo Predict — promotional sales uplift dashboard

Streamlit dashboard that predicts the **incremental sales uplift** of a promotion at a given (retailer, brand, category, year, week, mechanism). Backed by two models:

- **Tuned XGBoost** regressor on `log_sales_units` (test R² ≈ 0.82) for the per-row counterfactual prediction.
- **Double Machine Learning (DML, IRM)** with XGBoost nuisance learners for a *causal* benchmark with 95% confidence intervals at the retailer × category level.

## Live deployment (Streamlit Community Cloud)

1. Sign in at <https://share.streamlit.io/> with your GitHub account.
2. **New app** → pick this repository → set `Main file path` = `streamlit_app.py` → **Deploy**.
3. The free tier auto-installs `requirements.txt`. First boot takes ~2 minutes.

The app is fully self-contained: the trained XGBoost model and all lookup tables ship inside `artifacts/`. No data download or build step is required at deploy time.

## Local run

```bash
git clone https://github.com/ThierryFotabong/promo_predict.git
cd promo_predict
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open <http://localhost:8501>.

## Repository layout

```
promo_predict/
├── streamlit_app.py            # entry point (3 tabs)
├── requirements.txt
├── README.md
├── LICENSE
├── .streamlit/config.toml      # UI / server settings
├── lib/
│   ├── constants.py            # mechanism vocabulary + leakage column lists
│   ├── data.py                 # cached artifact loader
│   ├── features.py             # build 64-feature row from 6 user inputs
│   └── predict.py              # XGBoost counterfactual + DML benchmark
├── artifacts/                  # pre-built lookups (parquet + json)
│   ├── models/xgboost_best_A_with_year_key.json   # tuned XGB booster
│   ├── encoded_lookup.json     # target-encoding mappings
│   ├── defaults_per_*.parquet  # numeric feature priors per scenario
│   ├── dml_gate_*.parquet      # causal GATE tables
│   └── ...
└── examples/scenarios_template.xlsx
```

## Tabs

1. **Single scenario** — sidebar dropdowns for retailer / brand / category / year / week + a 2-step mechanism picker (class → sub-option). Main panel shows baseline units, promo units, XGBoost uplift, and the DML causal benchmark with CIs.
2. **Scenario comparison** — fix the context, score *every* mechanism + sub-option, rank by predicted uplift. Useful for "which mechanism is best here?"
3. **Batch upload** — upload Excel/CSV (one row per scenario), get the scored file back. Schema and a downloadable template live inside the tab.

## Excel/CSV schema (Batch upload)

| column | type | notes |
| --- | --- | --- |
| `year` | int | ISO year, e.g. 2026 |
| `week` | int | ISO week, 1–53 |
| `retailer` | str | one of 13 retailer codes |
| `brand` | str | one of ~30 brand codes |
| `category` | str | SHOWER · TOOTHPASTE · DEODORANT |
| `mechanism_class` | str | no_promo · bogof · pct_off · multibuy_pct_off · fixed_price_bundle · fixed_price_single |
| `mechanism_signature` *(optional)* | str | sub-option label, e.g. `1+1 (buy 1 get 1 free)`, `50% off`. Blank ⇒ class-level prior. |

A working template is exposed via the in-app download button.

## How uplift is computed

- **XGBoost counterfactual** = `predict_units(mechanism) − predict_units(no_promo)` for the same context. Mechanism-specific. Point estimate.
- **DML causal benchmark** = θ̂ for the row's (retailer, category) GATE, with 95% CI from the DoubleMLIRM standard error. Cannot distinguish mechanisms (it estimates the average effect of *any* promo), but provides honest uncertainty.

## Caveats

- 2026 weeks are technically beyond the training window. The Optuna sweep validated that including `year_key` improves chronological hold-out R², so the model is the right choice for forward-looking prediction — but treat 2026 forecasts as informed extrapolation.
- The DML benchmark relies on conditional ignorability: no unobserved confounders beyond retailer / brand / category / company / country / calendar. Strong assumption; documented in detail in the parent project's `doubleml_xgboost_rq3/outputs/explanations/`.

## License

MIT (see `LICENSE`).
