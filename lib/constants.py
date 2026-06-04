"""Shared vocabulary for the dashboard: mechanism options, column groupings."""
from __future__ import annotations

TARGET = "log_sales_units"
NAN_LEVEL = "__NAN__"

RAW_STRING_COLS = [
    "store_key", "brand_key", "category_key", "COMPANY", "country", "promo_type",
    "dominant_mechanism_class", "top_secondary_promotion_text", "top_promotion_signature",
]
LEAKAGE_COLS = [
    "Sales Value", "Sales Units", "log_sales_value",
    "Baseline Sales Value", "Baseline Sales Units",
    "log_baseline_sales_value", "log_baseline_sales_units",
    "ROS Baseline Value", "ROS Baseline Units",
    "ROS Value Any Promo", "ROS Units Any Promo",
    "ROS Value No Promo", "ROS Units No Promo",
    "uplift_units", "uplift_value", "uplift_pct_units", "uplift_pct_value",
    "asinh_uplift_units", "asinh_uplift_value",
    "Price per Sales Unit", "Avg Price per Sales Unit No Promo",
    "price_index", "effective_discount_from_price", "discount_depth",
    "Weighted Distribution", "Numeric Distribution", "dist_gap",
]

# User-facing mechanism vocabulary, two-step.
# Maps user choice -> sub-options -> rules for setting feature flags
# flag rules: list of (column, value) tuples to apply when that sub-option is selected
MECHANISM_TREE: dict = {
    "no_promo": {
        "label": "No promotion (baseline)",
        "sub_options": {"(no sub-option)": {}},
    },
    "bogof": {
        "label": "BOGOF / multibuy buy-X-get-Y",
        "sub_options": {
            "1+1 (buy 1 get 1 free)":    {"sig_1_plus_1": 1},
            "2+1 (buy 2 get 1 free)":    {"sig_2_plus_1": 1},
            "2+2 (buy 2 get 2 free)":    {"sig_2_plus_2": 1},
            "3+2 (buy 3 get 2 free)":    {"sig_3_plus_2": 1},
            "(any BOGOF)":               {},  # use mechanism-class defaults only
        },
    },
    "pct_off": {
        "label": "Percent off (single item)",
        "sub_options": {
            "25% off": {"sig_25_pct": 1},
            "35% off": {"sig_35_pct": 1},
            "50% off": {"sig_50_pct": 1},
            "(any % off)": {},
        },
    },
    "multibuy_pct_off": {
        "label": "Multibuy percent off",
        "sub_options": {
            "3 for 10 EUR": {"sig_3_for_10": 1},
            "(any multibuy % off)": {},
        },
    },
    "fixed_price_bundle": {
        "label": "Fixed-price bundle",
        "sub_options": {"(any fixed-price bundle)": {}},
    },
    "fixed_price_single": {
        "label": "Fixed-price single",
        "sub_options": {"(any fixed-price single)": {}},
    },
}

# Mechanism class -> the has_* flag turned on for any sub-option in the class
MECH_CLASS_FLAG = {
    "no_promo":           None,
    "bogof":              "has_bogof",
    "pct_off":            "has_pct_off",
    "multibuy_pct_off":   "has_multibuy_pct_off",
    "fixed_price_bundle": "has_fixed_price_bundle",
    "fixed_price_single": None,        # no dedicated has_* flag; rely on dominant_mechanism_class
}

# All binary mechanism flags that get zeroed when no_promo
ALL_MECH_FLAGS = [
    "is_promo", "has_any_promo", "has_instore_promo",
    "has_bogof", "has_fixed_price_bundle", "has_multibuy_pct_off", "has_pct_off",
    "sig_1_plus_1", "sig_2_plus_1", "sig_2_plus_2", "sig_2_plus_3", "sig_3_plus_2",
    "sig_3_for_10", "sig_25_pct", "sig_35_pct", "sig_50_pct",
    "ipv_has_stacked_promotion", "ipv_any_promo",
]

# Promo type defaults per mechanism class (most common promo_type in training data for the class)
DEFAULT_PROMO_TYPE = {
    "no_promo":           "baseline",
    "bogof":              "leaflet_and_discount",
    "pct_off":            "leaflet_and_discount",
    "multibuy_pct_off":   "leaflet_and_discount",
    "fixed_price_bundle": "leaflet_and_discount",
    "fixed_price_single": "leaflet_and_discount",
}

DOMINANT_MECH_VALUE = {
    "no_promo":           NAN_LEVEL,
    "bogof":              "bogof",
    "pct_off":            "pct_off",
    "multibuy_pct_off":   "multibuy_pct_off",
    "fixed_price_bundle": "fixed_price_bundle",
    "fixed_price_single": "fixed_price_single",
}
