"""Streamlit dashboard: promotional sales-uplift forecaster (improved_v2 model).

The model predicts log_sales_units from the product's own recent sales history
(lags, rolling means, EWMA), promo-timing / stockpiling features, and the chosen
promotion mechanism. Future weeks are produced by a recursive forward forecast.

Three tabs:
  1. Single scenario  — pick series + target week + mechanism; see the forecast,
     the uplift vs no-promo, a 95% prediction band, the causal benchmark, and a
     history+forecast chart.
  2. Scenario comparison — rank every mechanism at one fixed series/week.
  3. Batch upload — score an Excel/CSV of scenarios.

Run:  streamlit run app.py
"""
from __future__ import annotations
import io
import numpy as np
import pandas as pd
import streamlit as st

from lib.data import load_artifacts
from lib.predict import predict_full, predict_batch
from lib.constants import MECHANISM_TREE

st.set_page_config(page_title="Promotion uplift forecaster",
                   layout="wide", initial_sidebar_state="expanded")


@st.cache_resource
def _art():
    return load_artifacts()


def _u(x):
    return "—" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:,.0f}"


def _p(x):
    return "—" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:+.1f}%"


def _mechanism_picker(prefix: str):
    classes = list(MECHANISM_TREE.keys())
    mc = st.selectbox("Mechanism class", classes,
                      format_func=lambda c: MECHANISM_TREE[c]["label"], key=f"{prefix}_mc")
    sl = st.selectbox("Mechanism sub-option",
                      list(MECHANISM_TREE[mc]["sub_options"].keys()), key=f"{prefix}_sl")
    return mc, sl


def _scenario_sidebar(art, prefix):
    vc = art["valid_combos"]
    meta = art["meta"]
    st.sidebar.header("Scenario inputs")
    retailer = st.sidebar.selectbox("Retailer", sorted(meta["retailers"]), key=f"{prefix}_r")
    brands = sorted(vc.loc[vc.store_key == retailer, "brand_key"].unique())
    brand = st.sidebar.selectbox("Brand", brands or sorted(meta["brands"]), key=f"{prefix}_b")
    cats = sorted(vc.loc[(vc.store_key == retailer) & (vc.brand_key == brand),
                         "category_key"].unique())
    category = st.sidebar.selectbox("Category", cats or sorted(meta["categories"]),
                                    key=f"{prefix}_c")
    last_yw = meta["last_observed_yw"]
    st.sidebar.caption(f"History runs to **{last_yw//100}-W{last_yw%100:02d}**. "
                       "Future weeks are recursively forecast.")
    year = st.sidebar.number_input("Year (ISO)", min_value=meta["year_range"][0],
                                   max_value=meta["year_range"][1] + 1,
                                   value=meta["year_range"][1], step=1, key=f"{prefix}_y")
    week = st.sidebar.number_input("Week (ISO 1–53)", 1, 53, 26, 1, key=f"{prefix}_w")
    st.sidebar.markdown("---")
    st.sidebar.subheader("Promotion mechanism")
    mc, sl = _mechanism_picker(prefix)
    return {"retailer": retailer, "brand": brand, "category": category,
            "year": int(year), "week": int(week), "mech_class": mc, "sub_label": sl}


def _history_chart(res):
    """Actual history + forecast path, target highlighted."""
    obs = res["base_path"]["obs_path"].copy()
    base_fc = res["base_path"]["fc_path"].copy()
    promo_fc = res["promo_path"]["fc_path"].copy()
    obs["label"] = obs.year_key.astype(int).astype(str) + "-W" + obs.week_key.astype(int).map("{:02d}".format)
    for d in (base_fc, promo_fc):
        d["label"] = d.year_key.astype(int).astype(str) + "-W" + d.week_key.astype(int).map("{:02d}".format)
    chart = pd.DataFrame({"week": obs.label, "actual": obs.units}).set_index("week")
    # show only the last ~40 observed weeks for readability + the forecast
    chart = chart.tail(40)
    fc = pd.DataFrame({"week": base_fc.label, "forecast (no promo)": base_fc.units}).set_index("week")
    fcp = pd.DataFrame({"week": promo_fc.label, "forecast (with promo)": promo_fc.units}).set_index("week")
    merged = chart.join(fc, how="outer").join(fcp, how="outer")
    st.line_chart(merged)


def page_single(art):
    st.header("Single scenario")
    st.write("Pick a series (retailer × brand × category), a target week, and a "
             "promotion mechanism. The model forecasts units **with** and **without** "
             "the promotion; the difference is the predicted uplift.")
    inp = _scenario_sidebar(art, "s")
    if not st.sidebar.button("Forecast", type="primary", key="s_go"):
        st.info("Choose inputs in the sidebar and click **Forecast**.")
        return
    with st.spinner("Forecasting..."):
        res = predict_full(**inp, art=art)
    if not res["ok"]:
        st.error(f"Cannot forecast: {res['reason']}")
        return
    f = res["forecast"]
    st.subheader("Forecast (recursive XGBoost)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline (no promo)", _u(f["units_baseline"]))
    c2.metric("With promo", _u(f["units_promo"]))
    c3.metric("Uplift (units)", _u(f["uplift_units"]))
    c4.metric("Uplift (%)", _p(f["uplift_pct"]))
    st.caption(f"Target {f['target_yw']//100}-W{f['target_yw']%100:02d} reached in "
               f"{f['n_steps']} forecast step(s). 95% prediction band on the promo "
               f"forecast: **{_u(f['promo_lo'])} – {_u(f['promo_hi'])}** units "
               "(split-conformal, ~95% coverage on test).")

    st.subheader("Causal benchmark (improved DoubleML / Causal Forest)")
    d = res["dml"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Causal uplift (point)", _p(d["uplift_pct_point"]))
    c2.metric("95% CI low", _p(d["uplift_pct_lo"]))
    c3.metric("95% CI high", _p(d["uplift_pct_hi"]))
    c4.metric("Causal uplift (units)", _u(d["uplift_units_point"]))
    st.caption(f"Source: **{d['source']}**. The causal model estimates the average "
               "effect of running *any* promotion for this retailer (it cannot rank "
               "mechanisms), but it strips out demand-timing confounding, so it is the "
               "honest lower bound. The XGBoost uplift above is correlational and will "
               "usually sit higher.")

    st.subheader("History and forecast")
    _history_chart(res)
    with st.expander("Details"):
        st.json({"inputs": res["inputs"], "forecast": f, "dml": d})


def page_comparison(art):
    st.header("Scenario comparison — rank mechanisms for one context")
    st.write("Fix the series and target week in the sidebar; every mechanism is "
             "forecast and ranked by predicted uplift.")
    inp = _scenario_sidebar(art, "cmp")
    if not st.sidebar.button("Run comparison", type="primary", key="cmp_go"):
        st.info("Pick a context in the sidebar and click **Run comparison**.")
        return
    with st.spinner("Forecasting all mechanisms..."):
        rows = []
        for mc, info in MECHANISM_TREE.items():
            for sl in info["sub_options"].keys():
                rows.append({**{k: inp[k] for k in
                                ("retailer", "brand", "category", "year", "week")},
                             "mech_class": mc, "sub_label": sl})
        scored = predict_batch(rows, art)
    if "uplift_units" not in scored.columns:
        st.error("Could not score this context (series may be unseen).")
        st.dataframe(scored)
        return
    scored = scored.sort_values("uplift_units", ascending=False).reset_index(drop=True)
    st.subheader("Ranked forecasts")
    st.dataframe(scored[["mechanism_class", "mechanism_signature",
                         "forecast_units_baseline", "forecast_units_promo",
                         "uplift_units", "uplift_pct",
                         "dml_uplift_pct_point", "dml_uplift_pct_lo", "dml_uplift_pct_hi"]],
                 use_container_width=True)
    st.bar_chart(scored.set_index("mechanism_signature")["uplift_units"])
    st.caption("Bars are recursive-forecast unit uplifts vs the no-promo baseline. "
               "The DML columns are identical across rows (the causal model estimates "
               "the average effect of any promo, not per-mechanism).")


REQUIRED = ["year", "week", "retailer", "brand", "category", "mechanism_class"]


def _template():
    return pd.DataFrame([
        {"year": 2026, "week": 26, "retailer": "ALBERT_HEIJN", "brand": "AQUAFRESH",
         "category": "TOOTHPASTE", "mechanism_class": "pct_off", "mechanism_signature": "50% off"},
        {"year": 2026, "week": 26, "retailer": "ALBERT_HEIJN", "brand": "AQUAFRESH",
         "category": "TOOTHPASTE", "mechanism_class": "bogof", "mechanism_signature": "1+1 (buy 1 get 1 free)"},
        {"year": 2026, "week": 30, "retailer": "JUMBO", "brand": "AXE",
         "category": "DEODORANT", "mechanism_class": "no_promo", "mechanism_signature": ""},
    ])


def _normalise(df, art):
    errs = []
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return df, [f"Missing required columns: {missing}"]
    if "mechanism_signature" not in df.columns:
        df["mechanism_signature"] = ""
    for c in ("year", "week"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("retailer", "brand", "category", "mechanism_class", "mechanism_signature"):
        df[c] = df[c].astype(str).str.strip()
    valid_m = set(MECHANISM_TREE.keys())
    if (~df.mechanism_class.isin(valid_m)).any():
        bad = sorted(set(df.loc[~df.mechanism_class.isin(valid_m), "mechanism_class"]))
        errs.append(f"Unknown mechanism_class values: {bad[:5]}. Allowed: {sorted(valid_m)}")

    def _sub(row):
        s = row["mechanism_signature"]
        if not s or s.lower() in ("nan", "none"):
            return list(MECHANISM_TREE[row["mechanism_class"]]["sub_options"].keys())[-1]
        return s
    if not errs:
        df["mechanism_signature"] = df.apply(_sub, axis=1)
    return df, errs


def page_batch(art):
    st.header("Batch upload")
    st.write("Upload an Excel/CSV with one row per scenario. Required columns: "
             "**year, week, retailer, brand, category, mechanism_class**. Optional: "
             "**mechanism_signature**.")
    with st.expander("Schema and template"):
        st.write("**Valid retailers:**", sorted(art["meta"]["retailers"]))
        st.write("**Mechanism vocabulary:**")
        for c, info in MECHANISM_TREE.items():
            st.markdown(f"- `{c}` → " + ", ".join(f"`{s}`" for s in info["sub_options"]))
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            _template().to_excel(xw, index=False, sheet_name="scenarios")
        st.download_button("Download template (.xlsx)", buf.getvalue(),
                           "scenarios_template.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    up = st.file_uploader("Upload scenarios", type=["xlsx", "xls", "csv"])
    if up is None:
        st.info("Upload a file to score it.")
        return
    try:
        df = pd.read_csv(up) if up.name.lower().endswith(".csv") else pd.read_excel(up)
    except Exception as e:
        st.error(f"Could not parse file: {e}")
        return
    df, errs = _normalise(df, art)
    if errs:
        for e in errs:
            st.error(e)
        st.dataframe(df.head(20))
        return
    rows = [{"retailer": r.retailer, "brand": r.brand, "category": r.category,
             "year": int(r.year), "week": int(r.week),
             "mech_class": r.mechanism_class, "sub_label": r.mechanism_signature}
            for r in df.itertuples()]
    with st.spinner(f"Forecasting {len(rows)} scenarios..."):
        scored = predict_batch(rows, art)
    st.success(f"Scored {len(scored)} rows.")
    st.dataframe(scored, use_container_width=True)
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        scored.to_excel(xw, index=False, sheet_name="scored")
    st.download_button("Download scored file (.xlsx)", out.getvalue(),
                       "scored_scenarios.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def main():
    art = _art()
    m = art["meta"]["test_metrics"]
    st.title("Promotion uplift forecaster")
    st.caption(f"Recursive XGBoost on sales history (test WMAPE {m['WMAPE']}%, "
               f"R²_log {m['R2_log']}) + improved DoubleML / Causal-Forest benchmark. "
               "Target: `log_sales_units`.")
    t1, t2, t3 = st.tabs(["Single scenario", "Scenario comparison", "Batch upload"])
    with t1:
        page_single(art)
    with t2:
        page_comparison(art)
    with t3:
        page_batch(art)


if __name__ == "__main__":
    main()
