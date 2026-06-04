"""Streamlit dashboard: predict promotional sales uplift.

Three tabs:
  1. Single scenario — pick retailer/brand/category/year/week/mechanism, see uplift.
  2. Scenario comparison — fix the context, score every mechanism, rank.
  3. Batch upload — upload Excel/CSV, get the scored file back.

Run:
    streamlit run app.py
"""
from __future__ import annotations
from pathlib import Path
import io
import json
import pandas as pd
import streamlit as st

from lib.data import load_artifacts
from lib.predict import predict_full, predict_batch
from lib.constants import MECHANISM_TREE

st.set_page_config(
    page_title="Promotion uplift predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _art():
    return load_artifacts()


def _format_units(x: float) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"{x:,.0f}"


def _format_pct(x: float) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"{x:+.1f}%"


def _mechanism_picker(key_prefix: str = "single") -> tuple[str, str]:
    classes = list(MECHANISM_TREE.keys())
    mech_class = st.selectbox(
        "Mechanism class",
        classes,
        format_func=lambda c: MECHANISM_TREE[c]["label"],
        key=f"{key_prefix}_mech_class",
    )
    subs = list(MECHANISM_TREE[mech_class]["sub_options"].keys())
    sub_label = st.selectbox(
        "Mechanism sub-option",
        subs,
        key=f"{key_prefix}_mech_sub",
    )
    return mech_class, sub_label


def _scenario_sidebar(art: dict, key_prefix: str = "single") -> dict:
    valid_combos = art["valid_combos"]
    meta = art["meta"]

    st.sidebar.header("Scenario inputs")
    retailer = st.sidebar.selectbox(
        "Retailer",
        sorted(meta["retailers"]),
        key=f"{key_prefix}_retailer",
    )

    # Brand list restricted to those that exist for this retailer
    brands_for_retailer = sorted(
        valid_combos.loc[valid_combos["store_key"] == retailer, "brand_key"].unique()
    )
    brand = st.sidebar.selectbox(
        "Brand",
        brands_for_retailer or sorted(meta["brands"]),
        key=f"{key_prefix}_brand",
    )

    cats_for_pair = sorted(
        valid_combos.loc[
            (valid_combos["store_key"] == retailer) & (valid_combos["brand_key"] == brand),
            "category_key",
        ].unique()
    )
    category = st.sidebar.selectbox(
        "Category",
        cats_for_pair or sorted(meta["categories"]),
        key=f"{key_prefix}_category",
    )

    year_default = int(meta["year_range_train"][1])
    year_min = int(meta["year_range_train"][0])
    year_max = int(meta["extended_year_max"])
    year = st.sidebar.number_input(
        "Year (ISO)",
        min_value=year_min,
        max_value=year_max,
        value=year_default,
        step=1,
        key=f"{key_prefix}_year",
    )
    week = st.sidebar.number_input(
        "Week (ISO 1–53)",
        min_value=1,
        max_value=53,
        value=26,
        step=1,
        key=f"{key_prefix}_week",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Promotion mechanism")
    mech_class, sub_label = _mechanism_picker(key_prefix=key_prefix)

    return {
        "retailer": retailer, "brand": brand, "category": category,
        "year": int(year), "week": int(week),
        "mech_class": mech_class, "sub_label": sub_label,
    }


def _show_single_result(res: dict, art: dict) -> None:
    xgbres = res["xgb"]
    dmlres = res["dml"]

    st.subheader("Predicted sales (XGBoost counterfactual)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline (no promo)",  _format_units(xgbres["units_baseline"]))
    c2.metric("With promo",           _format_units(xgbres["units_promo"]))
    c3.metric("Uplift (units)",       _format_units(xgbres["uplift_units"]))
    c4.metric("Uplift (%)",           _format_pct(xgbres["uplift_pct"]))

    st.caption(
        "XGBoost predicts log_sales_units for the chosen scenario and for the "
        "matched no-promo baseline. Uplift = predicted units(promo) − predicted "
        "units(no promo)."
    )

    st.subheader("Causal benchmark (DML)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("DML θ (log)",         f"{dmlres['theta_log']:+.3f}")
    c2.metric("95% CI low (units uplift)",   _format_units(dmlres["uplift_units_lo"]))
    c3.metric("Point (units uplift)",        _format_units(dmlres["uplift_units_point"]))
    c4.metric("95% CI high (units uplift)",  _format_units(dmlres["uplift_units_hi"]))
    st.caption(
        f"DML benchmark source: **{dmlres['source']}**. The DML model estimates the "
        f"*causal* effect of running any promotion at the retailer×category level; it "
        f"cannot distinguish between mechanisms but gives a 95% CI."
    )

    with st.expander("Details and inputs"):
        st.json(res)


def page_single(art: dict) -> None:
    st.header("Single scenario")
    st.write(
        "Pick a scenario in the sidebar (retailer, brand, category, year, week, "
        "mechanism). The model predicts how many units of that brand/category "
        "would sell at that retailer with — and without — the chosen promotion."
    )
    inputs = _scenario_sidebar(art, key_prefix="single")
    if st.sidebar.button("Predict", type="primary", key="single_predict"):
        with st.spinner("Scoring..."):
            res = predict_full(**inputs, art=art)
        _show_single_result(res, art)
    else:
        st.info("Choose inputs in the sidebar and click **Predict**.")


def page_comparison(art: dict) -> None:
    st.header("Scenario comparison — rank mechanisms for one context")
    st.write(
        "Fix the (retailer, brand, category, year, week) context in the sidebar. "
        "The dashboard scores every mechanism (and sub-option) and ranks them by "
        "predicted uplift. Useful for RQ3: 'which mechanism works best here?'"
    )
    inputs = _scenario_sidebar(art, key_prefix="cmp")
    if st.sidebar.button("Run comparison", type="primary", key="cmp_run"):
        with st.spinner("Scoring all mechanisms..."):
            rows = []
            for mech_class, info in MECHANISM_TREE.items():
                for sub_label in info["sub_options"].keys():
                    rows.append({**inputs, "mech_class": mech_class, "sub_label": sub_label})
            scored = predict_batch(rows, art)
        scored_sorted = scored.sort_values("xgb_uplift_units", ascending=False).reset_index(drop=True)
        st.subheader("Ranked predictions")
        st.dataframe(
            scored_sorted[[
                "mechanism_class", "mechanism_signature",
                "predicted_units_baseline", "predicted_units_promo",
                "xgb_uplift_units", "xgb_uplift_pct",
                "dml_uplift_pct_point", "dml_uplift_pct_lo", "dml_uplift_pct_hi",
            ]],
            use_container_width=True,
        )
        st.bar_chart(
            scored_sorted.set_index("mechanism_signature")["xgb_uplift_units"]
        )
        st.caption(
            "Bars are XGBoost-predicted unit uplifts vs. no-promo baseline at the "
            "fixed scenario context. DML columns are the causal benchmark; they are "
            "the *same* across mechanism rows (DML cannot distinguish between "
            "mechanisms — it estimates the average effect of *any* promo for the "
            "retailer × category)."
        )
    else:
        st.info("Pick a context in the sidebar and click **Run comparison**.")


# Excel schema for batch upload
REQUIRED_COLS = ["year", "week", "retailer", "brand", "category", "mechanism_class"]
OPTIONAL_COLS = ["mechanism_signature"]


def _example_template() -> pd.DataFrame:
    return pd.DataFrame([
        {"year": 2026, "week": 10, "retailer": "ALBERT_HEIJN", "brand": "DOVE",
         "category": "SHOWER", "mechanism_class": "bogof", "mechanism_signature": "1+1 (buy 1 get 1 free)"},
        {"year": 2026, "week": 10, "retailer": "ALBERT_HEIJN", "brand": "DOVE",
         "category": "SHOWER", "mechanism_class": "pct_off", "mechanism_signature": "50% off"},
        {"year": 2026, "week": 14, "retailer": "JUMBO", "brand": "AXE",
         "category": "DEODORANT", "mechanism_class": "no_promo", "mechanism_signature": ""},
    ])


def _validate_and_normalise(df: pd.DataFrame, art: dict) -> tuple[pd.DataFrame, list[str]]:
    errors = []
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
        return df, errors

    if "mechanism_signature" not in df.columns:
        df["mechanism_signature"] = ""

    # Coerce types
    for c in ("year", "week"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("retailer", "brand", "category", "mechanism_class", "mechanism_signature"):
        df[c] = df[c].astype(str).str.strip()

    bad_year = df["year"].isna()
    bad_week = df["week"].isna()
    if bad_year.any():
        errors.append(f"{int(bad_year.sum())} rows have non-numeric year.")
    if bad_week.any():
        errors.append(f"{int(bad_week.sum())} rows have non-numeric week.")

    valid_retailers = set(art["meta"]["retailers"])
    valid_brands    = set(art["meta"]["brands"])
    valid_cats      = set(art["meta"]["categories"])
    valid_mechs     = set(MECHANISM_TREE.keys())

    bad_r = ~df["retailer"].isin(valid_retailers)
    bad_b = ~df["brand"].isin(valid_brands)
    bad_c = ~df["category"].isin(valid_cats)
    bad_m = ~df["mechanism_class"].isin(valid_mechs)
    for name, mask, ok in [
        ("retailer", bad_r, sorted(valid_retailers)),
        ("brand",    bad_b, sorted(valid_brands)),
        ("category", bad_c, sorted(valid_cats)),
        ("mechanism_class", bad_m, sorted(valid_mechs)),
    ]:
        if mask.any():
            sample = sorted(set(df.loc[mask, name]))[:5]
            errors.append(f"Unknown {name} values: {sample}. Allowed: {ok}.")

    # Default-fill blank sub-options to the catch-all per class
    def _default_sub(row):
        sub = row["mechanism_signature"]
        if not sub or sub.lower() in ("nan", "none"):
            subs = list(MECHANISM_TREE[row["mechanism_class"]]["sub_options"].keys())
            return subs[-1]   # the "(any ...)" catch-all is conventionally last
        return sub
    df["mechanism_signature"] = df.apply(_default_sub, axis=1)

    # Validate that the chosen sub-option exists in the class
    bad_sub = []
    for i, r in df.iterrows():
        subs = MECHANISM_TREE.get(r["mechanism_class"], {}).get("sub_options", {})
        if r["mechanism_signature"] not in subs:
            bad_sub.append(i)
    if bad_sub:
        errors.append(
            f"{len(bad_sub)} rows have an unknown mechanism_signature for the "
            f"given mechanism_class. Use one of the values from the class's "
            f"sub-options (see the template)."
        )
    return df, errors


def page_batch(art: dict) -> None:
    st.header("Batch upload")
    st.write(
        "Upload an Excel (`.xlsx`) or CSV (`.csv`) file with one row per scenario. "
        "Required columns: **year, week, retailer, brand, category, mechanism_class**. "
        "Optional: **mechanism_signature**. The file will be scored and returned "
        "with predicted units and uplift."
    )

    with st.expander("Schema and a downloadable template"):
        st.markdown(
            "| column | description |\n"
            "| --- | --- |\n"
            "| `year` | ISO year, integer (e.g. 2026) |\n"
            "| `week` | ISO week, 1–53 |\n"
            "| `retailer` | one of the retailer codes (see below) |\n"
            "| `brand` | brand code |\n"
            "| `category` | SHOWER · TOOTHPASTE · DEODORANT |\n"
            "| `mechanism_class` | "
            + ", ".join(MECHANISM_TREE.keys()) + " |\n"
            "| `mechanism_signature` (optional) | a sub-option label e.g. `1+1 (buy 1 get 1 free)`, "
            "`50% off`. Blank ⇒ class-level prior is used. |\n"
        )
        st.write("**Valid retailers:**", sorted(art["meta"]["retailers"]))
        st.write("**Valid brands:**", sorted(art["meta"]["brands"]))
        st.write("**Mechanism vocabulary:**")
        for c, info in MECHANISM_TREE.items():
            st.markdown(f"- `{c}` → " + ", ".join(f"`{s}`" for s in info["sub_options"]))

        tmpl = _example_template()
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            tmpl.to_excel(xw, index=False, sheet_name="scenarios")
        st.download_button(
            "Download template (.xlsx)",
            data=buf.getvalue(),
            file_name="scenarios_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    uploaded = st.file_uploader(
        "Upload scenarios", type=["xlsx", "xls", "csv"], accept_multiple_files=False
    )
    if uploaded is None:
        st.info("Upload a file to score it.")
        return

    try:
        if uploaded.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"Could not parse uploaded file: {e}")
        return

    df, errors = _validate_and_normalise(df, art)
    if errors:
        for e in errors:
            st.error(e)
        st.dataframe(df.head(20))
        return

    rows = [{
        "retailer": r["retailer"], "brand": r["brand"], "category": r["category"],
        "year": int(r["year"]), "week": int(r["week"]),
        "mech_class": r["mechanism_class"], "sub_label": r["mechanism_signature"],
    } for _, r in df.iterrows()]

    with st.spinner(f"Scoring {len(rows)} scenarios..."):
        scored = predict_batch(rows, art)
    st.success(f"Scored {len(scored)} rows.")
    st.dataframe(scored, use_container_width=True)

    # Download as Excel
    out_buf = io.BytesIO()
    with pd.ExcelWriter(out_buf, engine="openpyxl") as xw:
        scored.to_excel(xw, index=False, sheet_name="scored")
    st.download_button(
        "Download scored file (.xlsx)",
        data=out_buf.getvalue(),
        file_name="scored_scenarios.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def main() -> None:
    art = _art()
    st.title("Promotion uplift predictor")
    st.caption(
        "XGBoost predictive model (test R² = 0.82) + DML causal benchmark. "
        "Target: `log_sales_units`. Hover the column headers for definitions."
    )

    tab1, tab2, tab3 = st.tabs(["Single scenario", "Scenario comparison", "Batch upload"])
    with tab1:
        page_single(art)
    with tab2:
        page_comparison(art)
    with tab3:
        page_batch(art)


if __name__ == "__main__":
    main()
