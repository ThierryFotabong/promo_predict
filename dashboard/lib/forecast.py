"""Recursive forward forecaster — V3 (CatBoost + deep-XGB ensemble, plan-known features).

As in V2, future weeks are produced by replaying the series' history features
exactly as in training (validated bit-for-bit) and feeding predictions back in
as the next lags.

New in V3: the model also uses six plan-known columns. The dashboard fills them as
  - intervening (assumed no-promo) weeks: discount 0, price_index 1; distribution
    = the series' recent median (it is very stable: median within-series std ~1pt)
  - target week: the user's planned discount (default: the mechanism's training
    median) and an optional distribution override.

Assumption for future weeks (unchanged): no promotion between the last observed
week and the target week; the chosen mechanism applies only at the target week.
"""
from __future__ import annotations
from datetime import date, timedelta
import numpy as np
import pandas as pd
import xgboost as xgb

from lib.features import build_static_block
from lib.constants import DOMINANT_MECH_VALUE, NO_PROMO_KEY, SIGNATURE_MAP

HORIZON_CAP = 104  # max weeks to roll forward
RECENT_WEEKS = 13  # window for distribution defaults

HIST = ["lag_1", "lag_2", "lag_3", "lag_4", "lag_8", "lag_13", "lag_52",
        "roll_mean_4", "roll_mean_13", "roll_std_4", "roll_max_13", "roll_min_13",
        "ewm_8", "expand_mean", "delta_1", "lag_vs_base", "promo_lag_1", "promo_lag_2"]
STOCK = ["promo_lead_1", "promo_lead_2", "n_promo_last_4", "n_promo_last_8",
         "promo_stock", "post_promo_dip", "promo_streak", "weeks_since_promo",
         "weeks_until_promo", "disc_lag_1"]
PLAN = ["discount_depth", "price_index", "effective_discount_from_price",
        "Weighted Distribution", "Numeric Distribution", "dist_gap"]


# --------------------------------------------------------------------------- #
# derived-feature replay (identical to V2; validated bit-for-bit vs training)
# --------------------------------------------------------------------------- #
def compute_derived(ser: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=ser.index)
    y = ser["log_sales_units"]
    P = ser["has_any_promo"]
    ispr = ser["is_promo"]

    for L in [1, 2, 3, 4, 8, 13, 52]:
        out[f"lag_{L}"] = y.shift(L)
    sh = y.shift(1)
    out["roll_mean_4"] = sh.rolling(4, min_periods=1).mean()
    out["roll_mean_13"] = sh.rolling(13, min_periods=1).mean()
    out["roll_std_4"] = sh.rolling(4, min_periods=2).std()
    out["roll_max_13"] = sh.rolling(13, min_periods=1).max()
    out["roll_min_13"] = sh.rolling(13, min_periods=1).min()
    out["ewm_8"] = sh.ewm(span=8).mean()
    out["expand_mean"] = sh.expanding(min_periods=1).mean()
    out["delta_1"] = out["lag_1"] - out["lag_2"]
    out["lag_vs_base"] = out["lag_1"] - out["expand_mean"]
    out["promo_lag_1"] = ispr.shift(1)
    out["promo_lag_2"] = ispr.shift(2)

    out["promo_lead_1"] = P.shift(-1)
    out["promo_lead_2"] = P.shift(-2)
    shp = P.shift(1)
    out["n_promo_last_4"] = shp.rolling(4, min_periods=1).sum()
    out["n_promo_last_8"] = shp.rolling(8, min_periods=1).sum()
    out["promo_stock"] = shp.ewm(span=4).mean()
    out["post_promo_dip"] = ((P.shift(1) == 1) & (P == 0)).astype(int)
    v = P.shift(1).fillna(0).to_numpy(); streak = np.zeros(len(v)); c = 0
    for i, x in enumerate(v):
        c = c + 1 if x == 1 else 0; streak[i] = c
    out["promo_streak"] = streak
    a = P.to_numpy(); n = len(a)
    since = np.full(n, 12.0); until = np.full(n, 12.0); last = -99
    for i in range(n):
        if a[i] == 1: last = i
        since[i] = min(12, i - last) if last >= 0 else 12
    nxt = 10**9
    for i in range(n - 1, -1, -1):
        if a[i] == 1: nxt = i
        until[i] = min(12, nxt - i) if nxt < 10**9 else 12
    out["weeks_since_promo"] = since
    out["weeks_until_promo"] = until
    out["disc_lag_1"] = ser["ipv_avg_discount_frac"].shift(1)
    for c in STOCK:
        out[c] = out[c].fillna(0)
    return out


# --------------------------------------------------------------------------- #
# ISO-week helpers
# --------------------------------------------------------------------------- #
def _iso(year: int, week: int) -> date:
    try:
        return date.fromisocalendar(int(year), int(week), 1)
    except ValueError:
        return date(int(year), 1, 1)


def _future_weeks(from_yw: int, target_year: int, target_week: int):
    fy, fw = from_yw // 100, from_yw % 100
    d = _iso(fy, fw)
    target_yw = int(target_year) * 100 + int(target_week)
    weeks = []
    for _ in range(HORIZON_CAP + 1):
        d = d + timedelta(days=7)
        iy, iw, _wd = d.isocalendar()
        yw = iy * 100 + iw
        weeks.append((iy, iw, yw))
        if yw >= target_yw:
            break
    return weeks


# --------------------------------------------------------------------------- #
# plan-known feature values
# --------------------------------------------------------------------------- #
def _recent_distribution(series_hist: pd.DataFrame) -> tuple[float, float]:
    """Series' recent median Weighted/Numeric Distribution."""
    tail = series_hist.tail(RECENT_WEEKS)
    wd = float(tail["Weighted Distribution"].median())
    nd = float(tail["Numeric Distribution"].median())
    if np.isnan(wd):
        wd = 95.0
    if np.isnan(nd):
        nd = min(wd, 90.0)
    return wd, nd


def _discount_defaults(mech_class: str, sub_label: str, art: dict) -> tuple[float, float]:
    """(effective_discount, discount_depth) training medians for the mechanism."""
    if mech_class == "no_promo":
        return 0.0, 0.0
    dom = DOMINANT_MECH_VALUE.get(mech_class, NO_PROMO_KEY)
    prior = art["mech_priors"].get(dom, {})
    sig = SIGNATURE_MAP.get((mech_class, sub_label))
    sub = art["sub_priors"].get(sig, {}) if sig else {}
    eff = sub.get("effective_discount_from_price") or prior.get("effective_discount_from_price")
    dd = sub.get("discount_depth") or prior.get("discount_depth")
    return (0.0 if eff is None else float(eff)), (0.0 if dd is None else float(dd))


def _plan_block(is_target: bool, mech_class: str, sub_label: str, art: dict,
                wd: float, nd: float,
                discount: float | None, wd_override: float | None) -> dict:
    """Values for the six plan-known columns for one future week."""
    if not is_target or mech_class == "no_promo":
        eff, dd = 0.0, 0.0
    elif discount is not None:
        eff = float(discount)
        # discount_depth is a differently-derived measure (corr 0.22 with eff);
        # keep its own per-mechanism median scale rather than forcing eff onto it
        _, dd = _discount_defaults(mech_class, sub_label, art)
        if dd == 0.0:
            dd = eff
    else:
        eff, dd = _discount_defaults(mech_class, sub_label, art)
    use_wd = float(wd_override) if (is_target and wd_override is not None) else wd
    use_nd = min(nd, use_wd)
    return {
        "discount_depth": dd,
        "price_index": 1.0 - eff,
        "effective_discount_from_price": eff,
        "Weighted Distribution": use_wd,
        "Numeric Distribution": use_nd,
        "dist_gap": use_wd - use_nd,
    }


# --------------------------------------------------------------------------- #
# ensemble predict
# --------------------------------------------------------------------------- #
def _predict_units(art: dict, feat_row: dict) -> float:
    """50/50 CatBoost + deep-XGB, each log-predicted then smeared to units."""
    F = art["feature_cols"]
    X = np.array([[feat_row.get(c, np.nan) for c in F]], dtype="float32")
    dmat = xgb.DMatrix(X, feature_names=list(F))
    p_x = float(art["xgb_deep"].predict(dmat)[0])
    p_c = float(art["catboost"].predict(pd.DataFrame(X, columns=F))[0])
    return 0.5 * (np.exp(p_x) * art["smear_xgb"] + np.exp(p_c) * art["smear_cat"])


def _target_plan(mech_class: str, art: dict):
    """(is_promo, has_any_promo, ipv discount) for one future week."""
    if mech_class == "no_promo":
        return 0, 0, np.nan
    dom = DOMINANT_MECH_VALUE.get(mech_class, NO_PROMO_KEY)
    disc = art["mech_priors"].get(dom, {}).get("ipv_avg_discount_frac")
    return 1, 1, (np.nan if disc is None else float(disc))


def forecast_scenario(series_hist: pd.DataFrame, target_year: int, target_week: int,
                      mech_class: str, sub_label: str, retailer: str, brand: str,
                      category: str, art: dict,
                      discount: float | None = None,
                      wd_override: float | None = None) -> dict:
    """Roll the series forward to the target week under `mech_class`.

    discount     planned discount as a fraction (0.30 = 30% off); None -> the
                 mechanism's training median.
    wd_override  Weighted Distribution for the target week; None -> the series'
                 recent median.
    """
    if series_hist.empty:
        return {"ok": False, "reason": "series unseen (no history)"}

    target_yw = int(target_year) * 100 + int(target_week)
    base = series_hist[series_hist.yw < target_yw].copy()
    if base.empty:
        return {"ok": False, "reason": "target precedes the series start"}

    wd, nd = _recent_distribution(base)

    cols = ["year_key", "week_key", "yw", "log_sales_units",
            "is_promo", "has_any_promo", "ipv_avg_discount_frac"]
    ser = base[cols].copy().reset_index(drop=True)

    future = _future_weeks(int(ser.yw.max()), target_year, target_week)
    if not future or future[-1][2] != target_yw:
        return {"ok": False,
                "reason": f"target {target_yw} beyond {HORIZON_CAP}-week horizon"}

    statics, plan = {}, {}
    for (iy, iw, yw) in future:
        is_t = (yw == target_yw)
        mc = mech_class if is_t else "no_promo"
        sl = sub_label if is_t else "(no sub-option)"
        ip, hp, disc = _target_plan(mc, art)
        statics[yw] = {
            **build_static_block(iy, iw, mc, sl, retailer, brand, category, art),
            **_plan_block(is_t, mech_class, sub_label, art, wd, nd,
                          discount, wd_override),
        }
        plan[yw] = (iy, iw, ip, hp, disc)

    # roll forward; the ensemble predicts units, fed back as log for the lags
    for (iy, iw, yw) in future:
        ip, hp, disc = plan[yw][2], plan[yw][3], plan[yw][4]
        ser = pd.concat([ser, pd.DataFrame([{
            "year_key": iy, "week_key": iw, "yw": yw, "log_sales_units": np.nan,
            "is_promo": ip, "has_any_promo": hp, "ipv_avg_discount_frac": disc}])],
            ignore_index=True)
        der = compute_derived(ser)
        last = ser.index[-1]
        feat = {**statics[yw], **{c: der.at[last, c] for c in HIST + STOCK}}
        units = _predict_units(art, feat)
        ser.at[last, "log_sales_units"] = float(np.log(max(units, 1e-9)))

    q95 = art["q95"]
    log_t = float(ser[ser.yw == target_yw]["log_sales_units"].iloc[0])
    units = float(np.exp(log_t))          # smearing already applied per member
    lo = float(np.exp(log_t - q95))
    hi = float(np.exp(log_t + q95))

    obs = series_hist.copy()
    obs["units"] = np.exp(obs["log_sales_units"])   # actuals: no smearing
    fc = ser[ser.yw > int(base.yw.max())].copy()
    fc["units"] = np.exp(fc["log_sales_units"])

    return {
        "ok": True, "log_pred": log_t, "units": units, "lo": lo, "hi": hi,
        "n_steps": len(future), "target_yw": target_yw,
        "wd_used": wd if wd_override is None else float(wd_override),
        "discount_used": discount if discount is not None
        else _discount_defaults(mech_class, sub_label, art)[0],
        "obs_path": obs[["yw", "year_key", "week_key", "units", "has_any_promo"]],
        "fc_path": fc[["yw", "year_key", "week_key", "units", "has_any_promo"]],
    }
