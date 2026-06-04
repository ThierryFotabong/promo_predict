"""Load all pre-built dashboard artifacts (lookups + models) — cached for Streamlit."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import json
import pickle
import pandas as pd
import xgboost as xgb

ART = Path(__file__).resolve().parent.parent / "artifacts"


def _read_json(p: Path):
    with open(p) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    """Returns a single dict with all lookups, models, and metadata."""
    meta = _read_json(ART / "meta.json")
    feature_cols = _read_json(ART / "feature_cols.json")
    encoded_lookup = _read_json(ART / "encoded_lookup.json")
    retailer_country = _read_json(ART / "retailer_country.json")
    brand_company = _read_json(ART / "brand_company.json")
    sub_priors = _read_json(ART / "defaults_per_subsignature.json")

    combo = pd.read_parquet(ART / "defaults_per_combo.parquet")
    rc    = pd.read_parquet(ART / "defaults_per_retailer_category.parquet")
    cat   = pd.read_parquet(ART / "defaults_per_category.parquet")
    glob  = pd.read_parquet(ART / "defaults_global.parquet")
    mech  = pd.read_parquet(ART / "defaults_per_mechanism.parquet")

    valid_combos     = pd.read_parquet(ART / "valid_combos.parquet")
    valid_brand_cats = pd.read_parquet(ART / "valid_brand_categories.parquet")

    gate_sc  = pd.read_parquet(ART / "dml_gate_by_store_category.parquet")
    gate_s   = pd.read_parquet(ART / "dml_gate_by_store.parquet")
    gate_c   = pd.read_parquet(ART / "dml_gate_by_category.parquet")
    overall  = pd.read_parquet(ART / "dml_overall_ate.parquet")

    booster = xgb.Booster()
    # Prefer the bundled model under artifacts/models/. Fall back to the
    # absolute path written into meta.json at build time (useful when running
    # from the original project layout).
    bundled_model = ART / "models" / "xgboost_best_A_with_year_key.json"
    model_path = bundled_model if bundled_model.exists() else Path(meta["models"]["xgboost_tuned_A"])
    booster.load_model(str(model_path))

    return {
        "meta": meta,
        "feature_cols": feature_cols,
        "encoded_lookup": encoded_lookup,
        "retailer_country": retailer_country,
        "brand_company": brand_company,
        "sub_priors": sub_priors,
        "defaults_per_combo": combo,
        "defaults_per_retailer_category": rc,
        "defaults_per_category": cat,
        "defaults_global": glob,
        "defaults_per_mechanism": mech,
        "valid_combos": valid_combos,
        "valid_brand_categories": valid_brand_cats,
        "dml_gate_by_store_category": gate_sc,
        "dml_gate_by_store": gate_s,
        "dml_gate_by_category": gate_c,
        "dml_overall_ate": overall,
        "booster": booster,
    }
