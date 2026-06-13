"""Counterfactual uplift = forecast(mechanism) - forecast(no promo), plus the
improved DML / Causal-Forest causal benchmark for the (retailer, category).

V3: the forecast accepts a planned discount (brand-aggregate effective price
reduction, as a fraction) and an optional Weighted-Distribution override for
the target week.
"""
from __future__ import annotations
from math import erf, sqrt
import numpy as np
import pandas as pd

from lib.data import get_series_history
from lib.forecast import forecast_scenario


def dml_benchmark(retailer: str, category: str, units_baseline: float, art: dict) -> dict:
    """Improved causal GATE for this retailer (store-level), translated into a
    unit uplift with a 95% CI. Falls back to category GATE, then overall ATE."""
    gs = art["dml_gate_by_store"]
    gc = art["dml_gate_by_category"]
    overall = art["dml_overall_ate"]

    r = gs[gs["store_key"] == retailer]
    if not r.empty:
        theta, se, n = float(r.theta_log.iloc[0]), float(r.se_log.iloc[0]), int(r.n.iloc[0])
        source = f"DML GATE — retailer {retailer} (n={n})"
    else:
        c = gc[gc["category_key"] == category]
        if not c.empty:
            theta, se, n = float(c.theta_log.iloc[0]), float(c.se_log.iloc[0]), int(c.n.iloc[0])
            source = f"DML GATE — category {category} (n={n})"
        else:
            theta = float(overall.theta_log.iloc[0]); se = float(overall.se_log.iloc[0])
            n = int(overall.n_train.iloc[0]); source = f"DML overall ATE (n={n})"

    lo, hi = theta - 1.96 * se, theta + 1.96 * se
    log_b = np.log1p(units_baseline) if units_baseline > 0 else 0.0

    def to_units(t):
        return float(np.expm1(log_b + t) - units_baseline)

    return {
        "theta_log": theta, "se_log": se, "source": source,
        "p_value": float(2 * (1 - 0.5 * (1 + erf(abs(theta / se) / sqrt(2))))) if se > 0 else 0.0,
        "uplift_units_point": to_units(theta),
        "uplift_units_lo": to_units(lo), "uplift_units_hi": to_units(hi),
        "uplift_pct_point": float(np.expm1(theta) * 100),
        "uplift_pct_lo": float(np.expm1(lo) * 100),
        "uplift_pct_hi": float(np.expm1(hi) * 100),
    }


def predict_full(retailer: str, brand: str, category: str, year: int, week: int,
                 mech_class: str, sub_label: str, art: dict,
                 discount: float | None = None,
                 wd_override: float | None = None) -> dict:
    series = get_series_history(art, retailer, brand, category)
    base = forecast_scenario(series, year, week, "no_promo", "(no sub-option)",
                             retailer, brand, category, art)
    if not base["ok"]:
        return {"ok": False, "reason": base["reason"],
                "inputs": _inputs(retailer, brand, category, year, week, mech_class, sub_label)}

    if mech_class == "no_promo":
        promo = base
    else:
        promo = forecast_scenario(series, year, week, mech_class, sub_label,
                                  retailer, brand, category, art,
                                  discount=discount, wd_override=wd_override)
        if not promo["ok"]:
            return {"ok": False, "reason": promo["reason"],
                    "inputs": _inputs(retailer, brand, category, year, week, mech_class, sub_label)}

    ub, up = base["units"], promo["units"]
    dml = dml_benchmark(retailer, category, ub, art)
    return {
        "ok": True,
        "inputs": _inputs(retailer, brand, category, year, week, mech_class, sub_label,
                          discount=promo.get("discount_used"),
                          weighted_distribution=promo.get("wd_used")),
        "forecast": {
            "units_baseline": ub, "units_promo": up,
            "uplift_units": up - ub,
            "uplift_pct": (up - ub) / ub * 100 if ub > 0 else float("nan"),
            "promo_lo": promo["lo"], "promo_hi": promo["hi"],
            "base_lo": base["lo"], "base_hi": base["hi"],
            "n_steps": promo["n_steps"], "target_yw": promo["target_yw"],
        },
        "dml": dml,
        "promo_path": promo, "base_path": base,
    }


def _inputs(retailer, brand, category, year, week, mech_class, sub_label,
            discount=None, weighted_distribution=None) -> dict:
    out = {"retailer": retailer, "brand": brand, "category": category,
           "year": int(year), "week": int(week),
           "mechanism_class": mech_class, "mechanism_signature": sub_label}
    if discount is not None:
        out["effective_discount"] = round(float(discount), 4)
    if weighted_distribution is not None:
        out["weighted_distribution"] = round(float(weighted_distribution), 2)
    return out


def predict_batch(rows: list[dict], art: dict) -> pd.DataFrame:
    out = []
    for r in rows:
        res = predict_full(**r, art=art)
        if not res["ok"]:
            out.append({**res["inputs"], "error": res["reason"]})
            continue
        f = res["forecast"]
        out.append({
            **res["inputs"],
            "forecast_units_baseline": round(f["units_baseline"], 1),
            "forecast_units_promo": round(f["units_promo"], 1),
            "uplift_units": round(f["uplift_units"], 1),
            "uplift_pct": round(f["uplift_pct"], 1) if not np.isnan(f["uplift_pct"]) else None,
            "promo_pi_lo_95": round(f["promo_lo"], 1),
            "promo_pi_hi_95": round(f["promo_hi"], 1),
            "dml_uplift_pct_point": round(res["dml"]["uplift_pct_point"], 1),
            "dml_uplift_pct_lo": round(res["dml"]["uplift_pct_lo"], 1),
            "dml_uplift_pct_hi": round(res["dml"]["uplift_pct_hi"], 1),
            "dml_source": res["dml"]["source"],
        })
    return pd.DataFrame(out)
