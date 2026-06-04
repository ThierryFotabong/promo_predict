"""Build a single feature row from user inputs (retailer/brand/category/year/week/mechanism).

The hard part: only 6 user-facing fields exist but the model needs 64. We fill the gap
with deterministic lookups (te_*, retailer→country, brand→COMPANY, mechanism→flags) and
training-set medians for the rest, conditioned by (retailer, brand, category) where
possible.
"""
from __future__ import annotations
from datetime import date
from typing import Mapping
import numpy as np
import pandas as pd

from lib.constants import (
    NAN_LEVEL, MECHANISM_TREE, MECH_CLASS_FLAG, ALL_MECH_FLAGS,
    DEFAULT_PROMO_TYPE, DOMINANT_MECH_VALUE,
)

GLOBAL_KEY = "__GLOBAL_MEAN__"

# Map (mechanism_class, sub_label) -> canonical top_promotion_signature in training
SIGNATURE_MAP = {
    ("bogof", "1+1 (buy 1 get 1 free)"): "1+1",
    ("bogof", "2+1 (buy 2 get 1 free)"): "2+1",
    ("bogof", "2+2 (buy 2 get 2 free)"): "2+2",
    ("bogof", "3+2 (buy 3 get 2 free)"): "3+2",
    ("pct_off", "25% off"):               "2v25%off",
    ("pct_off", "35% off"):               "30%off",
    ("pct_off", "50% off"):               "50%off",
    ("multibuy_pct_off", "3 for 10 EUR"): "3v10.0",
}

# Mechanism-specific numeric columns we may want to override from class/sub priors
MECHANISM_NUMERIC_PREFIXES = (
    "ipv_", "bogof_", "fixed_price_bundle_", "fixed_price_single_",
    "multibuy_pct_off_", "pct_off_",
)


def _te(enc: Mapping[str, dict], col: str, level) -> float:
    """Look up a target-encoded value, falling back to the column's global mean."""
    d = enc.get(col, {})
    if level is None:
        return float(d.get(GLOBAL_KEY, 0.0))
    v = d.get(str(level))
    if v is None:
        return float(d.get(GLOBAL_KEY, 0.0))
    return float(v)


def _month_quarter(year: int, week: int) -> tuple[int, int]:
    try:
        d = date.fromisocalendar(year, week, 1)
    except ValueError:
        d = date(year, 1, 1)
    return d.month, (d.month - 1) // 3 + 1


def _combo_defaults(retailer: str, brand: str, category: str, art: dict) -> dict:
    """Median features per (retailer, brand, category) with graceful fallback."""
    combo = art["defaults_per_combo"]
    rc    = art["defaults_per_retailer_category"]
    cat   = art["defaults_per_category"]
    glob  = art["defaults_global"]

    key = (retailer, brand, category)
    if key in combo.index:
        return combo.loc[key].to_dict()
    if (retailer, category) in rc.index:
        return rc.loc[(retailer, category)].to_dict()
    if category in cat.index:
        return cat.loc[category].to_dict()
    return glob["median"].to_dict()


def build_feature_row(retailer: str, brand: str, category: str,
                      year: int, week: int,
                      mech_class: str, sub_label: str,
                      art: dict) -> pd.DataFrame:
    """Return a single-row DataFrame in the model's expected column order."""
    company = art["brand_company"].get(brand, "PRIVATE LABEL")
    country = art["retailer_country"][retailer]
    month, quarter = _month_quarter(int(year), int(week))

    row = _combo_defaults(retailer, brand, category, art)

    # ----- Calendar -----
    row["year_key"] = int(year)
    row["week_key"] = int(week)
    row["month"]    = int(month)
    row["quarter"]  = int(quarter)

    # ----- Mechanism flags & numeric overrides -----
    if mech_class == "no_promo":
        for flag in ALL_MECH_FLAGS:
            row[flag] = 0
        # Numeric promo-specific fields default to NaN when no promo runs
        for c in list(row.keys()):
            if c.startswith(MECHANISM_NUMERIC_PREFIXES):
                row[c] = np.nan
    else:
        for flag in ALL_MECH_FLAGS:
            row[flag] = 0
        row["is_promo"]      = 1
        row["has_any_promo"] = 1
        row["ipv_any_promo"] = 1
        mech_flag = MECH_CLASS_FLAG.get(mech_class)
        if mech_flag:
            row[mech_flag] = 1

        # Sub-option flag overrides (e.g. sig_1_plus_1=1)
        sub_overrides = MECHANISM_TREE[mech_class]["sub_options"][sub_label]
        for col, val in sub_overrides.items():
            row[col] = val

        # Mechanism-class numeric prior overrides only for that mechanism's
        # numeric columns (keep combo medians for non-mechanism numeric features).
        mech_med = art["defaults_per_mechanism"]
        if mech_class in mech_med.index:
            mech_row = mech_med.loc[mech_class]
            for c, v in mech_row.items():
                if c in row and c.startswith(MECHANISM_NUMERIC_PREFIXES):
                    if pd.notna(v):
                        row[c] = float(v)

        # Sub-signature priors (e.g. specific 50%off row medians) override class medians
        sub_key = f"{mech_class}::{sub_label}"
        sub_priors = art["sub_priors"].get(sub_key, {})
        for c, v in sub_priors.items():
            if v is None: continue
            if c in row and c.startswith(MECHANISM_NUMERIC_PREFIXES):
                row[c] = float(v)

    # ----- Encoded categoricals (te_*) -----
    enc = art["encoded_lookup"]
    row["te_store_key"]    = _te(enc, "te_store_key", retailer)
    row["te_brand_key"]    = _te(enc, "te_brand_key", brand)
    row["te_category_key"] = _te(enc, "te_category_key", category)
    row["te_COMPANY"]      = _te(enc, "te_COMPANY", company)
    row["te_country"]      = _te(enc, "te_country", country)
    row["te_month"]        = _te(enc, "te_month", month)
    row["te_quarter"]      = _te(enc, "te_quarter", quarter)
    row["te_promo_type"]   = _te(enc, "te_promo_type", DEFAULT_PROMO_TYPE.get(mech_class, "baseline"))
    row["te_dominant_mechanism_class"] = _te(
        enc, "te_dominant_mechanism_class",
        DOMINANT_MECH_VALUE.get(mech_class, NAN_LEVEL),
    )
    sig = SIGNATURE_MAP.get((mech_class, sub_label), NAN_LEVEL)
    row["te_top_promotion_signature"] = _te(enc, "te_top_promotion_signature", sig)
    row["te_top_secondary_promotion_text"] = _te(enc, "te_top_secondary_promotion_text", NAN_LEVEL)

    # Order columns and return
    feature_cols = art["feature_cols"]
    missing = [c for c in feature_cols if c not in row]
    if missing:
        # Pad with NaN — XGBoost handles missing
        for c in missing:
            row[c] = np.nan
    df = pd.DataFrame([row])[feature_cols]
    # Coerce numeric (str values would crash xgboost.DMatrix)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def build_feature_matrix(rows: list[dict], art: dict) -> pd.DataFrame:
    """Batch wrapper: each dict has retailer/brand/category/year/week/mech_class/sub_label."""
    frames = [build_feature_row(**r, art=art) for r in rows]
    return pd.concat(frames, ignore_index=True)
