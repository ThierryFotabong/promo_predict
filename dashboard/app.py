"""Streamlit dashboard: promotional sales-uplift forecaster (V3 ensemble).

V3 model = 50/50 CatBoost + deep-XGBoost ensemble on 102 features: sales history,
stockpiling/promo-timing, the chosen mechanism, AND the plan-known promotion
attributes (brand-aggregate price reduction + store distribution). Test WMAPE
21.1%, R2_log 0.98. Future weeks are produced by a recursive forward forecast.

Three tabs:
  1. Single scenario  — series + target week + mechanism (+ optional discount /
     distribution overrides); forecast with and without the promotion, 95% band,
     causal benchmark, history chart.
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
from lib.forecast import _discount_defaults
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


def _promo_details(prefix: str, mc: str, sl: str, art) -> tuple[float | None, float | None]:
    """Optional overrides for the plan-known promotion attributes."""
    if mc == "no_promo":
        return None, None
    eff_def, _dd = _discount_defaults(mc, sl, art)
    st.sidebar.markdown("**Promotion details** *(optional)*")
    use_disc = st.sidebar.checkbox(
        f"Override effective price reduction (default {100*eff_def:.1f}%)",
        key=f"{prefix}_use_disc")
    discount = None
    if use_disc:
        d = st.sidebar.slider(
            "Effective price reduction across the brand's SKUs (%)",
            0.0, 60.0, float(round(100 * eff_def, 1)), 0.5, key=f"{prefix}_disc",
            help="Brand-aggregate average price reduction at this retailer that "
                 "week — NOT the headline mechanism discount. A 50%-off promo on "
                 "a few SKUs typically moves the brand average by only a few %.")
        discount = d / 100.0
    use_wd = st.sidebar.checkbox("Override store distribution", key=f"{prefix}_use_wd")
    wd = None
    if use_wd:
        wd = st.sidebar.slider(
            "Weighted distribution at the target week (%)",
            0.0, 100.0, 95.0, 0.5, key=f"{prefix}_wd",
            help="Share of stores (volume-weighted) stocking the product. "
                 "Default: the series' recent median.")
    return discount, wd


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
    obs = res["base_path"]["obs_path"].copy()
    base_fc = res["base_path"]["fc_path"].copy()
    promo_fc = res["promo_path"]["fc_path"].copy()
    obs["label"] = obs.year_key.astype(int).astype(str) + "-W" + obs.week_key.astype(int).map("{:02d}".format)
    for d in (base_fc, promo_fc):
        d["label"] = d.year_key.astype(int).astype(str) + "-W" + d.week_key.astype(int).map("{:02d}".format)
    chart = pd.DataFrame({"week": obs.label, "actual": obs.units}).set_index("week").tail(40)
    fc = pd.DataFrame({"week": base_fc.label, "forecast (no promo)": base_fc.units}).set_index("week")
    fcp = pd.DataFrame({"week": promo_fc.label, "forecast (with promo)": promo_fc.units}).set_index("week")
    st.line_chart(chart.join(fc, how="outer").join(fcp, how="outer"))


def page_single(art):
    st.header("Single scenario")
    st.write("Pick a series (retailer × brand × category), a target week, and a "
             "promotion mechanism. Optionally override the effective price "
             "reduction and store distribution. The model forecasts units "
             "**with** and **without** the promotion.")
    inp = _scenario_sidebar(art, "s")
    discount, wd = _promo_details("s", inp["mech_class"], inp["sub_label"], art)
    if not st.sidebar.button("Forecast", type="primary", key="s_go"):
        st.info("Choose inputs in the sidebar and click **Forecast**.")
        return
    with st.spinner("Forecasting..."):
        res = predict_full(**inp, art=art, discount=discount, wd_override=wd)
    if not res["ok"]:
        st.error(f"Cannot forecast: {res['reason']}")
        return
    f = res["forecast"]
    st.subheader("Forecast (recursive CatBoost + XGBoost ensemble)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline (no promo)", _u(f["units_baseline"]))
    c2.metric("With promo", _u(f["units_promo"]))
    c3.metric("Uplift (units)", _u(f["uplift_units"]))
    c4.metric("Uplift (%)", _p(f["uplift_pct"]))
    used_d = res["inputs"].get("effective_discount")
    used_w = res["inputs"].get("weighted_distribution")
    st.caption(f"Target {f['target_yw']//100}-W{f['target_yw']%100:02d} reached in "
               f"{f['n_steps']} forecast step(s). Promotion attributes used: "
               f"effective price reduction **{100*(used_d or 0):.1f}%**, weighted "
               f"distribution **{used_w:.1f}%**. 95% prediction band on the promo "
               f"forecast: **{_u(f['promo_lo'])} – {_u(f['promo_hi'])}** units.")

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
               "honest lower bound. The ensemble uplift above is correlational and "
               "will usually sit higher.")

    st.subheader("History and forecast")
    _history_chart(res)
    with st.expander("Details"):
        st.json({"inputs": res["inputs"], "forecast": f, "dml": d})


def page_comparison(art):
    st.header("Scenario comparison — rank mechanisms for one context")
    st.write("Fix the series and target week in the sidebar; every mechanism is "
             "forecast (with its training-median promotion attributes) and ranked "
             "by predicted uplift.")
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
    show = [c for c in ["mechanism_class", "mechanism_signature", "effective_discount",
                        "forecast_units_baseline", "forecast_units_promo",
                        "uplift_units", "uplift_pct",
                        "dml_uplift_pct_point", "dml_uplift_pct_lo", "dml_uplift_pct_hi"]
            if c in scored.columns]
    st.dataframe(scored[show], use_container_width=True)
    st.bar_chart(scored.set_index("mechanism_signature")["uplift_units"])
    st.caption("Bars are recursive-forecast unit uplifts vs the no-promo baseline. "
               "The DML columns are identical across rows (the causal model estimates "
               "the average effect of any promo, not per-mechanism).")


REQUIRED = ["year", "week", "retailer", "brand", "category", "mechanism_class"]


def _template():
    return pd.DataFrame([
        {"year": 2026, "week": 26, "retailer": "ALBERT_HEIJN", "brand": "AQUAFRESH",
         "category": "TOOTHPASTE", "mechanism_class": "pct_off",
         "mechanism_signature": "50% off", "effective_discount_pct": "",
         "weighted_distribution": ""},
        {"year": 2026, "week": 26, "retailer": "ALBERT_HEIJN", "brand": "AQUAFRESH",
         "category": "TOOTHPASTE", "mechanism_class": "bogof",
         "mechanism_signature": "1+1 (buy 1 get 1 free)", "effective_discount_pct": 8,
         "weighted_distribution": 99},
        {"year": 2026, "week": 30, "retailer": "JUMBO", "brand": "AXE",
         "category": "DEODORANT", "mechanism_class": "no_promo",
         "mechanism_signature": "", "effective_discount_pct": "",
         "weighted_distribution": ""},
    ])


def _normalise(df, art):
    errs = []
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return df, [f"Missing required columns: {missing}"]
    for c in ("mechanism_signature", "effective_discount_pct", "weighted_distribution"):
        if c not in df.columns:
            df[c] = ""
    for c in ("year", "week"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("effective_discount_pct", "weighted_distribution"):
        df[c] = pd.to_numeric(df[c], errors="coerce")   # blank -> NaN -> default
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
             "**mechanism_signature, effective_discount_pct, weighted_distribution**.")
    with st.expander("Schema and template"):
        st.write("**Valid retailers:**", sorted(art["meta"]["retailers"]))
        st.write("**Mechanism vocabulary:**")
        for c, info in MECHANISM_TREE.items():
            st.markdown(f"- `{c}` → " + ", ".join(f"`{s}`" for s in info["sub_options"]))
        st.markdown(
            "`effective_discount_pct` — brand-aggregate price reduction (%), blank ⇒ "
            "mechanism median. `weighted_distribution` — % of (volume-weighted) "
            "stores stocking the product, blank ⇒ series' recent level.")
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
             "mech_class": r.mechanism_class, "sub_label": r.mechanism_signature,
             "discount": (None if pd.isna(r.effective_discount_pct)
                          else float(r.effective_discount_pct) / 100.0),
             "wd_override": (None if pd.isna(r.weighted_distribution)
                             else float(r.weighted_distribution))}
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
    st.caption(f"V3: recursive CatBoost + XGBoost ensemble with plan-known promotion "
               f"attributes (test WMAPE {m['WMAPE']}%, R²_log {m['R2_log']}) + improved "
               "DoubleML / Causal-Forest benchmark. Target: `log_sales_units`. "
               "Note: accuracy figures use realised promo attributes and are an upper "
               "bound when attributes are estimated at planning time.")
    t1, t2, t3 = st.tabs(["Single scenario", "Scenario comparison", "Batch upload"])
    with t1:
        page_single(art)
    with t2:
        page_comparison(art)
    with t3:
        page_batch(art)


if __name__ == "__main__":
    main()
