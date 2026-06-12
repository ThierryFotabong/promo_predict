"""Shared vocabulary for the dashboard: mechanism options and feature groupings.

These mirror the conventions the model was trained on (scripts 01/02/06 in
improved_v2): the promotion mechanism is described by a small set of flags and
mechanism-specific numeric fields, while the bulk of the signal comes from the
product's own sales history (handled in forecast.py).
"""
from __future__ import annotations

TARGET = "log_sales_units"
GLOBAL_KEY = "__GLOBAL_MEAN__"
NO_PROMO_KEY = "__no_promo__"

# User-facing mechanism vocabulary, two-step: class -> sub-option -> flag rules.
MECHANISM_TREE: dict = {
    "no_promo": {
        "label": "No promotion (baseline)",
        "sub_options": {"(no sub-option)": {}},
    },
    "bogof": {
        "label": "BOGOF / multibuy buy-X-get-Y",
        "sub_options": {
            "1+1 (buy 1 get 1 free)": {"sig_1_plus_1": 1},
            "2+1 (buy 2 get 1 free)": {"sig_2_plus_1": 1},
            "2+2 (buy 2 get 2 free)": {"sig_2_plus_2": 1},
            "3+2 (buy 3 get 2 free)": {"sig_3_plus_2": 1},
            "(any BOGOF)": {},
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

# Mechanism class -> the has_* flag turned on for any sub-option in the class.
MECH_CLASS_FLAG = {
    "no_promo": None,
    "bogof": "has_bogof",
    "pct_off": "has_pct_off",
    "multibuy_pct_off": "has_multibuy_pct_off",
    "fixed_price_bundle": "has_fixed_price_bundle",
    "fixed_price_single": None,   # no dedicated has_* flag in the data
}

# All binary mechanism flags zeroed when no_promo.
ALL_MECH_FLAGS = [
    "is_promo", "has_any_promo", "has_instore_promo",
    "has_bogof", "has_fixed_price_bundle", "has_multibuy_pct_off", "has_pct_off",
    "sig_1_plus_1", "sig_2_plus_1", "sig_2_plus_2", "sig_2_plus_3", "sig_3_plus_2",
    "sig_3_for_10", "sig_25_pct", "sig_35_pct", "sig_50_pct",
    "ipv_has_stacked_promotion", "ipv_any_promo",
]

# Map mechanism class -> the raw dominant_mechanism_class level (for mech_priors
# and te_dominant_mechanism_class lookup).
DOMINANT_MECH_VALUE = {
    "no_promo": NO_PROMO_KEY,
    "bogof": "bogof",
    "pct_off": "pct_off",
    "multibuy_pct_off": "multibuy_pct_off",
    "fixed_price_bundle": "fixed_price_bundle",
    "fixed_price_single": "fixed_price_single",
}

# Most common promo_type per class (for te_promo_type lookup).
DEFAULT_PROMO_TYPE = {
    "no_promo": "baseline",
    "bogof": "leaflet_and_discount",
    "pct_off": "leaflet_and_discount",
    "multibuy_pct_off": "leaflet_and_discount",
    "fixed_price_bundle": "leaflet_and_discount",
    "fixed_price_single": "leaflet_and_discount",
}

# (mechanism_class, sub_label) -> canonical top_promotion_signature raw level.
SIGNATURE_MAP = {
    ("bogof", "1+1 (buy 1 get 1 free)"): "1+1",
    ("bogof", "2+1 (buy 2 get 1 free)"): "2+1",
    ("bogof", "2+2 (buy 2 get 2 free)"): "2+2",
    ("bogof", "3+2 (buy 3 get 2 free)"): "3+2",
    ("pct_off", "25% off"): "2v25%off",
    ("pct_off", "35% off"): "30%off",
    ("pct_off", "50% off"): "50%off",
    ("multibuy_pct_off", "3 for 10 EUR"): "3v10.0",
}

# Promo-block numeric column prefixes (set from mech_priors / sub_priors).
MECHANISM_NUMERIC_PREFIXES = (
    "ipv_", "bogof_", "fixed_price_bundle_", "fixed_price_single_",
    "multibuy_pct_off_", "pct_off_",
)
