"""Prediction layer: XGBoost counterfactual + DML causal benchmark."""
from __future__ import annotations
from math import erf, sqrt
import numpy as np
import pandas as pd
import xgboost as xgb

from lib.features import build_feature_row


def _predict_log(booster: xgb.Booster, X: pd.DataFrame) -> np.ndarray:
    dmat = xgb.DMatrix(X.to_numpy(dtype="float32"), feature_names=list(X.columns))
    return booster.predict(dmat)


def xgb_counterfactual(retailer: str, brand: str, category: str,
                       year: int, week: int,
                       mech_class: str, sub_label: str,
                       art: dict) -> dict:
    """Predict log_sales_units with the chosen mechanism and with no promo;
    return both predictions plus the difference."""
    booster = art["booster"]
    X_promo = build_feature_row(retailer, brand, category, year, week,
                                mech_class, sub_label, art)
    X_base  = build_feature_row(retailer, brand, category, year, week,
                                "no_promo", "(no sub-option)", art)
    log_p, log_b = _predict_log(booster, X_promo)[0], _predict_log(booster, X_base)[0]
    units_p = float(np.expm1(log_p))
    units_b = float(np.expm1(log_b))
    return {
        "log_units_promo":    float(log_p),
        "log_units_baseline": float(log_b),
        "units_promo":        units_p,
        "units_baseline":     units_b,
        "uplift_units":       units_p - units_b,
        "uplift_pct":         (units_p - units_b) / units_b * 100 if units_b > 0 else float("nan"),
    }


def dml_benchmark(retailer: str, category: str, units_baseline: float, art: dict) -> dict:
    """Look up the DML causal GATE for this (retailer, category) and translate it into
    a unit-uplift with a 95% CI. Falls back to retailer-only / overall ATE if needed."""
    gate_sc = art["dml_gate_by_store_category"]
    gate_s  = art["dml_gate_by_store"]
    overall = art["dml_overall_ate"]

    rc = gate_sc[(gate_sc["store_key"] == retailer) & (gate_sc["category_key"] == category)]
    if not rc.empty:
        theta = float(rc["theta_log"].iloc[0])
        se    = float(rc["se_log"].iloc[0])
        n     = int(rc["n"].iloc[0])
        source = f"GATE ({retailer}, {category}) — n={n}"
    else:
        rs = gate_s[gate_s["store_key"] == retailer]
        if not rs.empty:
            theta = float(rs["theta_log"].iloc[0])
            se    = float(rs["se_log"].iloc[0])
            n     = int(rs["n"].iloc[0])
            source = f"GATE retailer ({retailer}) — n={n}; combo n<50 in train"
        else:
            theta = float(overall["theta_log"].iloc[0])
            se    = float(overall["se_log"].iloc[0])
            n     = int(overall["n_train"].iloc[0])
            source = f"Overall ATE — n={n}; combo not in DML estimate"

    lo, hi = theta - 1.96 * se, theta + 1.96 * se
    log_b = np.log1p(units_baseline) if units_baseline > 0 else 0.0

    def to_units(t):
        return float(np.expm1(log_b + t) - units_baseline)

    return {
        "theta_log":         theta,
        "se_log":            se,
        "ci_log_lo":         lo,
        "ci_log_hi":         hi,
        "p_value":           float(2 * (1 - 0.5 * (1 + erf(abs(theta/se)/sqrt(2))))) if se > 0 else 0.0,
        "uplift_units_point": to_units(theta),
        "uplift_units_lo":    to_units(lo),
        "uplift_units_hi":    to_units(hi),
        "uplift_pct_point":   float(np.expm1(theta) * 100),
        "uplift_pct_lo":      float(np.expm1(lo) * 100),
        "uplift_pct_hi":      float(np.expm1(hi) * 100),
        "source":             source,
    }


def predict_full(retailer: str, brand: str, category: str,
                 year: int, week: int,
                 mech_class: str, sub_label: str,
                 art: dict) -> dict:
    """Combined XGBoost counterfactual + DML benchmark for one scenario."""
    xgb_res = xgb_counterfactual(retailer, brand, category, year, week,
                                 mech_class, sub_label, art)
    dml_res = dml_benchmark(retailer, category, xgb_res["units_baseline"], art)
    return {
        "inputs": {
            "retailer": retailer, "brand": brand, "category": category,
            "year": int(year), "week": int(week),
            "mechanism_class": mech_class, "mechanism_signature": sub_label,
        },
        "xgb": xgb_res,
        "dml": dml_res,
    }


def predict_batch(rows: list[dict], art: dict) -> pd.DataFrame:
    """Each row dict: {retailer, brand, category, year, week, mech_class, sub_label}."""
    out_rows = []
    for r in rows:
        res = predict_full(**r, art=art)
        flat = {
            **res["inputs"],
            "predicted_units_baseline": res["xgb"]["units_baseline"],
            "predicted_units_promo":    res["xgb"]["units_promo"],
            "xgb_uplift_units":         res["xgb"]["uplift_units"],
            "xgb_uplift_pct":           res["xgb"]["uplift_pct"],
            "dml_uplift_pct_point":     res["dml"]["uplift_pct_point"],
            "dml_uplift_pct_lo":        res["dml"]["uplift_pct_lo"],
            "dml_uplift_pct_hi":        res["dml"]["uplift_pct_hi"],
            "dml_uplift_units_point":   res["dml"]["uplift_units_point"],
            "dml_source":               res["dml"]["source"],
        }
        out_rows.append(flat)
    return pd.DataFrame(out_rows)
