"""Load the model and all pre-built artifacts (cached for Streamlit)."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json
import pandas as pd
import xgboost as xgb

BASE = Path(__file__).resolve().parent.parent
ART = BASE / "artifacts"
MODEL = BASE / "model"

KEYS = ["store_key", "brand_key", "category_key"]


def _json(p: Path):
    with open(p) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    card = _json(MODEL / "model_card.json")

    booster = xgb.Booster()
    booster.load_model(str(MODEL / "xgb_final.json"))

    history = pd.read_parquet(ART / "history_panel.parquet")
    history = history.sort_values(KEYS + ["yw"]).reset_index(drop=True)

    return {
        "card": card,
        "booster": booster,
        "feature_cols": card["feature_cols"],
        "smearing": float(card["smearing"]),
        "best_iter": int(card["best_iter"]),
        "q95": float(card["conformal_q95"]),
        "meta": _json(ART / "meta.json"),
        "te_lookup": _json(ART / "te_lookup.json"),
        "mech_priors": _json(ART / "mech_priors.json"),
        "sub_priors": _json(ART / "sub_priors.json"),
        "brand_company": _json(ART / "brand_company.json"),
        "retailer_country": _json(ART / "retailer_country.json"),
        "history": history,
        "valid_combos": pd.read_parquet(ART / "valid_combos.parquet"),
        "valid_brand_categories": pd.read_parquet(ART / "valid_brand_categories.parquet"),
        "dml_gate_by_store": pd.read_parquet(ART / "dml_gate_by_store.parquet"),
        "dml_gate_by_category": pd.read_parquet(ART / "dml_gate_by_category.parquet"),
        "dml_overall_ate": pd.read_parquet(ART / "dml_overall_ate.parquet"),
    }


@lru_cache(maxsize=4096)
def _series_index(store: str, brand: str, category: str) -> tuple:
    """Cached positional slice bounds not needed; kept for API parity."""
    return (store, brand, category)


def get_series_history(art: dict, store: str, brand: str, category: str) -> pd.DataFrame:
    """Return the observed weekly history for one (store, brand, category) series,
    sorted ascending by yw. Empty frame if the series is unseen."""
    h = art["history"]
    m = (h.store_key == store) & (h.brand_key == brand) & (h.category_key == category)
    return h.loc[m].sort_values("yw").reset_index(drop=True)
