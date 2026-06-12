"""Recursive forward forecaster.

The model's strongest features are the product's own recent sales (lags, rolling
means, EWMA) plus promo-timing/stockpiling features. To score a future week we
replay the series from its last observed week up to the target, computing those
features exactly as training did (scripts 01 & 06, validated to 0.00e+00), and
feeding each week's prediction back in as the next week's lag.

Assumption for future weeks: no promotion in the weeks between the last observed
week and the target week; the chosen mechanism is applied only at the target week
(baseline = no promo at the target week).
"""
from __future__ import annotations
from datetime import date, timedelta
import numpy as np
import pandas as pd
import xgboost as xgb

from lib.features import build_static_block, month_quarter
from lib.constants import DOMINANT_MECH_VALUE, NO_PROMO_KEY

HORIZON_CAP = 104  # max weeks to roll forward

HIST = ["lag_1", "lag_2", "lag_3", "lag_4", "lag_8", "lag_13", "lag_52",
        "roll_mean_4", "roll_mean_13", "roll_std_4", "roll_max_13", "roll_min_13",
        "ewm_8", "expand_mean", "delta_1", "lag_vs_base", "promo_lag_1", "promo_lag_2"]
STOCK = ["promo_lead_1", "promo_lead_2", "n_promo_last_4", "n_promo_last_8",
         "promo_stock", "post_promo_dip", "promo_streak", "weeks_since_promo",
         "weeks_until_promo", "disc_lag_1"]


# --------------------------------------------------------------------------- #
# derived-feature replay (validated bit-for-bit against scripts 01 & 06)
# --------------------------------------------------------------------------- #
def compute_derived(ser: pd.DataFrame) -> pd.DataFrame:
    """ser sorted by yw asc with columns log_sales_units, is_promo,
    has_any_promo, ipv_avg_discount_frac. Returns the 28 history+stockpiling
    features for every row (no seasonality — that lives in the static block)."""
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
    """Contiguous ISO weeks strictly after `from_yw`, up to and including target."""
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
# scenario forecast
# --------------------------------------------------------------------------- #
def _predict_log(art: dict, feat_row: dict) -> float:
    F = art["feature_cols"]
    X = np.array([[feat_row.get(c, np.nan) for c in F]], dtype="float32")
    dmat = xgb.DMatrix(X, feature_names=list(F))
    bi = art["best_iter"]
    return float(art["booster"].predict(dmat, iteration_range=(0, bi + 1))[0])


def _target_plan(mech_class: str, art: dict):
    """(is_promo, has_any_promo, discount) for the target week under a scenario."""
    if mech_class == "no_promo":
        return 0, 0, np.nan
    dom = DOMINANT_MECH_VALUE.get(mech_class, NO_PROMO_KEY)
    disc = art["mech_priors"].get(dom, {}).get("ipv_avg_discount_frac")
    return 1, 1, (np.nan if disc is None else float(disc))


def forecast_scenario(series_hist: pd.DataFrame, target_year: int, target_week: int,
                      mech_class: str, sub_label: str, retailer: str, brand: str,
                      category: str, art: dict, intervening_promo: bool = False) -> dict:
    """Roll the series forward to the target week under `mech_class` and return
    point units + 95% conformal band + the full predicted path (for charting)."""
    if series_hist.empty:
        return {"ok": False, "reason": "series unseen (no history)"}

    target_yw = int(target_year) * 100 + int(target_week)
    base = series_hist[series_hist.yw < target_yw].copy()
    if base.empty:
        return {"ok": False, "reason": "target precedes the series start"}

    cols = ["year_key", "week_key", "yw", "log_sales_units",
            "is_promo", "has_any_promo", "ipv_avg_discount_frac"]
    ser = base[cols].copy().reset_index(drop=True)

    future = _future_weeks(int(ser.yw.max()), target_year, target_week)
    if not future or future[-1][2] != target_yw:
        return {"ok": False,
                "reason": f"target {target_yw} beyond {HORIZON_CAP}-week horizon"}

    # static blocks per future week (history-independent), + plan flags
    statics, plan = {}, {}
    for (iy, iw, yw) in future:
        is_t = (yw == target_yw)
        mc = mech_class if is_t else "no_promo"
        sl = sub_label if is_t else "(no sub-option)"
        if is_t:
            ip, hp, disc = _target_plan(mech_class, art)
        elif intervening_promo:
            ip, hp, disc = _target_plan(mech_class, art)
        else:
            ip, hp, disc = 0, 0, np.nan
        statics[yw] = build_static_block(iy, iw, mc, sl, retailer, brand, category, art)
        plan[yw] = (iy, iw, ip, hp, disc)

    # roll forward
    for (iy, iw, yw) in future:
        ip, hp, disc = plan[yw][2], plan[yw][3], plan[yw][4]
        ser = pd.concat([ser, pd.DataFrame([{
            "year_key": iy, "week_key": iw, "yw": yw, "log_sales_units": np.nan,
            "is_promo": ip, "has_any_promo": hp, "ipv_avg_discount_frac": disc}])],
            ignore_index=True)
        der = compute_derived(ser)
        last = ser.index[-1]
        feat = {**statics[yw], **{c: der.at[last, c] for c in HIST + STOCK}}
        log_pred = _predict_log(art, feat)
        ser.at[last, "log_sales_units"] = log_pred

    sm, q95 = art["smearing"], art["q95"]
    log_t = float(ser[ser.yw == target_yw]["log_sales_units"].iloc[0])
    units = float(np.exp(log_t) * sm)
    lo = float(np.exp(log_t - q95) * sm)
    hi = float(np.exp(log_t + q95) * sm)

    # path for charting: observed actual + forecast (units)
    obs = series_hist.copy()
    obs["units"] = np.exp(obs["log_sales_units"]) * sm
    fc = ser[ser.yw > int(base.yw.max())].copy()
    fc["units"] = np.exp(fc["log_sales_units"]) * sm

    return {
        "ok": True, "log_pred": log_t, "units": units, "lo": lo, "hi": hi,
        "n_steps": len(future), "target_yw": target_yw,
        "obs_path": obs[["yw", "year_key", "week_key", "units", "has_any_promo"]],
        "fc_path": fc[["yw", "year_key", "week_key", "units", "has_any_promo"]],
    }
