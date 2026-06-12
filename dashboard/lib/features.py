"""Assemble the 'static' feature block for one (week, mechanism) scenario.

Static = everything that does NOT depend on the product's running sales history:
the promotion block (49), target encodings (11), calendar (4) and seasonality (4).
The 28 history + stockpiling features are added by forecast.py, which is the part
that has to be rolled forward week by week.
"""
from __future__ import annotations
from datetime import date
from typing import Mapping
import numpy as np

from lib.constants import (
    GLOBAL_KEY, NO_PROMO_KEY, MECHANISM_TREE, MECH_CLASS_FLAG, ALL_MECH_FLAGS,
    DOMINANT_MECH_VALUE, DEFAULT_PROMO_TYPE, SIGNATURE_MAP,
    MECHANISM_NUMERIC_PREFIXES,
)

# promo-block numeric columns (those filled from mech_priors / sub_priors)
PROMO_NUMERIC = [
    "ipv_distinct_mechanism_n", "ipv_total_skus_promoted", "ipv_avg_discount_frac",
    "ipv_max_discount_frac", "ipv_min_discount_frac", "ipv_median_discount_frac",
    "ipv_avg_base_price", "ipv_avg_promo_price", "ipv_min_promo_price",
    "ipv_max_base_price", "ipv_has_stacked_promotion", "ipv_max_promo_duration_days",
    "ipv_avg_promo_duration_days", "ipv_any_promo",
    "bogof_max_disc", "bogof_avg_disc", "bogof_total_skus", "bogof_avg_free_qty",
    "bogof_avg_required_qty", "fixed_price_bundle_max_disc", "fixed_price_bundle_avg_disc",
    "fixed_price_bundle_total_skus", "fixed_price_bundle_avg_required_qty",
    "fixed_price_single_max_disc", "fixed_price_single_avg_disc",
    "fixed_price_single_total_skus", "multibuy_pct_off_max_disc",
    "multibuy_pct_off_avg_disc", "multibuy_pct_off_total_skus",
    "multibuy_pct_off_avg_required_qty", "pct_off_max_disc", "pct_off_avg_disc",
    "pct_off_total_skus",
]


def _te(enc: Mapping[str, dict], col: str, level) -> float:
    d = enc.get(col, {})
    if level is not None:
        v = d.get(str(level))
        if v is not None:
            return float(v)
    return float(d.get(GLOBAL_KEY, 0.0))


def month_quarter(year: int, week: int) -> tuple[int, int]:
    try:
        d = date.fromisocalendar(int(year), int(week), 1)
    except ValueError:
        d = date(int(year), 1, 1)
    return d.month, (d.month - 1) // 3 + 1


def _promo_block(mech_class: str, sub_label: str, art: dict) -> dict:
    """49 promotion-block features (33 numeric + 16 flags)."""
    out = {}
    mech_priors = art["mech_priors"]

    if mech_class == "no_promo":
        prof = mech_priors.get(NO_PROMO_KEY, {})
        for c in PROMO_NUMERIC:
            v = prof.get(c)
            out[c] = np.nan if v is None else float(v)
        for f in ALL_MECH_FLAGS:
            out[f] = 0
        return out

    dom = DOMINANT_MECH_VALUE.get(mech_class, NO_PROMO_KEY)
    prof = mech_priors.get(dom, mech_priors.get(NO_PROMO_KEY, {}))
    for c in PROMO_NUMERIC:
        v = prof.get(c)
        out[c] = np.nan if v is None else float(v)

    # sub-signature override (more specific medians, e.g. 50% off)
    sig = SIGNATURE_MAP.get((mech_class, sub_label))
    if sig is not None:
        sub = art["sub_priors"].get(sig, {})
        for c in PROMO_NUMERIC:
            v = sub.get(c)
            if v is not None:
                out[c] = float(v)

    # flags
    for f in ALL_MECH_FLAGS:
        out[f] = 0
    out["is_promo"] = 1
    out["has_any_promo"] = 1
    out["ipv_any_promo"] = 1
    cflag = MECH_CLASS_FLAG.get(mech_class)
    if cflag:
        out[cflag] = 1
    for col, val in MECHANISM_TREE[mech_class]["sub_options"].get(sub_label, {}).items():
        out[col] = val
    return out


def build_static_block(year: int, week: int, mech_class: str, sub_label: str,
                       retailer: str, brand: str, category: str, art: dict) -> dict:
    """Return the 68 history-independent features for one scenario week."""
    enc = art["te_lookup"]
    company = art["brand_company"].get(brand)
    country = art["retailer_country"].get(retailer)
    month, quarter = month_quarter(year, week)
    woy = min(max(int(week), 1), 52)

    row = _promo_block(mech_class, sub_label, art)

    # calendar
    row["year_key"] = int(year)
    row["week_key"] = int(week)
    row["month"] = int(month)
    row["quarter"] = int(quarter)

    # seasonality (two harmonics) — matches script 01
    for k in (1, 2):
        row[f"sin{k}"] = float(np.sin(2 * np.pi * k * woy / 52))
        row[f"cos{k}"] = float(np.cos(2 * np.pi * k * woy / 52))

    # target encodings
    row["te_store_key"] = _te(enc, "te_store_key", retailer)
    row["te_brand_key"] = _te(enc, "te_brand_key", brand)
    row["te_category_key"] = _te(enc, "te_category_key", category)
    row["te_COMPANY"] = _te(enc, "te_COMPANY", company)
    row["te_country"] = _te(enc, "te_country", country)
    row["te_month"] = _te(enc, "te_month", month)
    row["te_quarter"] = _te(enc, "te_quarter", quarter)
    row["te_promo_type"] = _te(enc, "te_promo_type",
                               DEFAULT_PROMO_TYPE.get(mech_class, "baseline"))
    dom = DOMINANT_MECH_VALUE.get(mech_class)
    row["te_dominant_mechanism_class"] = _te(
        enc, "te_dominant_mechanism_class",
        None if dom == NO_PROMO_KEY else dom)
    row["te_top_promotion_signature"] = _te(
        enc, "te_top_promotion_signature", SIGNATURE_MAP.get((mech_class, sub_label)))
    row["te_top_secondary_promotion_text"] = _te(
        enc, "te_top_secondary_promotion_text", None)
    return row
