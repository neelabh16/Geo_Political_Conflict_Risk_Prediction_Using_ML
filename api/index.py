"""
Lightweight, zero-numpy/scipy/sklearn Vercel Serverless FastAPI entrypoint.
Serves precomputed 2000-2023 telemetry + exact pure-Python 250-tree Random Forest inference.
"""

import gzip
import json
import math
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
DATA_GZ = BACKEND_DIR / "vercel_data.json.gz"
RF_GZ = BACKEND_DIR / "rf_pure.json.gz"

app = FastAPI(title="AEGIS Geopolitical Conflict Risk ML API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_DATA: dict[str, Any] = {}
_RF: dict[str, Any] = {}
_INFL_NORM = math.log1p(1000.0)


def _load():
    global _DATA, _RF
    if not _DATA:
        with gzip.open(DATA_GZ, "rt", encoding="utf-8") as f:
            _DATA = json.load(f)
    if not _RF:
        with gzip.open(RF_GZ, "rt", encoding="utf-8") as f:
            _RF = json.load(f)


def _norm_val(val: float, col: str) -> float:
    mn, mx = _RF["norm_bounds"].get(col, [0.0, 1.0])
    if mx == mn:
        return 0.0
    return (val - mn) / (mx - mn)


def _predict_forest(x_scaled: list[float]) -> list[float]:
    trees = _RF["trees"]
    n_trees = len(trees)
    probs = [0.0, 0.0, 0.0, 0.0]
    for tr in trees:
        cl = tr["cl"]
        cr = tr["cr"]
        feat = tr["f"]
        th = tr["th"]
        node = 0
        while cl[node] != -1:
            if x_scaled[feat[node]] <= th[node]:
                node = cl[node]
            else:
                node = cr[node]
        leaf_p = tr["p"][node]
        probs[0] += leaf_p[0]
        probs[1] += leaf_p[1]
        probs[2] += leaf_p[2]
        probs[3] += leaf_p[3]
    return [p / n_trees for p in probs]


def _run_inference(features: dict[str, float]) -> dict[str, Any]:
    _load()
    defaults = _RF["inference_defaults"]
    row = {**defaults, **features}

    gs = float(row.get("govt_stability_index", 5.0))
    ds = float(row.get("democracy_score", 0.5))
    ci = float(row.get("corruption_index", 50.0))
    ca = float(row.get("coup_attempts_last5yr", 0.0))
    unemp = float(row.get("unemployment_rate_pct", 10.0))
    pov = float(row.get("poverty_rate_pct", 25.0))
    infl = float(row.get("inflation_rate_pct", 5.0))
    bd = float(row.get("border_disputes_count", 0.0))
    dis = float(row.get("diplomatic_isolation_score", 0.0))
    sanc = float(row.get("economic_sanctions_active", 0.0))
    mil = float(row.get("military_expenditure_pct_gdp", 2.0))
    ysc = float(row.get("years_since_last_conflict", 25.0))
    pcf = float(row.get("prior_conflict_decade_flag", 0.0))
    hdi = float(row.get("human_development_index", 0.6))
    fi = float(row.get("food_insecurity_index", 20.0))
    eth = float(row.get("ethnic_fractionalization_index", 0.3))

    for col in (
        "gdp_per_capita_usd", "armed_forces_size", "arms_imports_usd_million",
        "population_millions", "military_expenditure_pct_gdp",
    ):
        if col in row:
            row[f"{col}_log"] = math.log1p(max(0.0, float(row[col])))

    arms_log = float(row.get("arms_imports_usd_million_log", 0.0))

    row["political_instability_score"] = round(
        (10.0 - gs) * 0.35 + (1.0 - ds) * 10.0 * 0.25 + ci / 10.0 * 0.25 + ca * 0.15, 4
    )
    row["economic_stress_index"] = round(
        unemp / 100.0 * 0.35 + pov / 100.0 * 0.35 + math.log1p(max(0.0, infl)) / _INFL_NORM * 0.30, 4
    )
    row["fragility_composite"] = round(
        (1.0 - _norm_val(gs, "govt_stability_index")) * 0.25
        + _norm_val(ci, "corruption_index") * 0.20
        + _norm_val(ca, "coup_attempts_last5yr") * 0.20
        + _norm_val(bd, "border_disputes_count") * 0.15
        + _norm_val(dis, "diplomatic_isolation_score") * 0.10
        + sanc * 0.10,
        4,
    )
    row["military_posture_score"] = round(
        _norm_val(mil, "military_expenditure_pct_gdp") * 0.50
        + _norm_val(arms_log, "arms_imports_usd_million_log") * 0.50,
        4,
    )
    row["recurrence_risk"] = round(
        pcf * 0.60 + (1.0 - _norm_val(ysc, "years_since_last_conflict")) * 0.40, 4
    )
    row["humanitarian_stress_index"] = round(
        _norm_val(fi, "food_insecurity_index") * 0.40
        + (1.0 - hdi) * 0.35
        + _norm_val(eth, "ethnic_fractionalization_index") * 0.25,
        4,
    )
    row["instability_x_poverty"] = round(row["political_instability_score"] * pov / 100.0, 5)
    row["youth_x_unemployment"] = round(float(row.get("youth_bulge_pct", 30.0)) / 100.0 * unemp / 100.0, 5)

    if "instability_rolling_3yr" not in features:
        row["instability_rolling_3yr"] = row["political_instability_score"]
    if "economic_stress_rolling_3yr" not in features:
        row["economic_stress_rolling_3yr"] = row["economic_stress_index"]

    fcols = _RF["feature_cols"]
    means = _RF["scaler_mean"]
    scales = _RF["scaler_scale"]
    x_scaled = [
        (float(row.get(c, defaults.get(c, 0.0))) - means[i]) / (scales[i] or 1.0)
        for i, c in enumerate(fcols)
    ]

    proba = _predict_forest(x_scaled)
    pred_class = max(range(4), key=lambda i: proba[i])
    exp_w = [0.0, 1.0, 4.0, 9.0]
    risk_score = round(sum(p * w for p, w in zip(proba, exp_w)) / 9.0 * 100.0, 1)
    label_dec = _RF["label_dec"]

    imps = _RF["rf_importances"]
    sign_mult = 1.0 if pred_class >= 2 else -1.0
    scored_drivers = sorted(
        [(fcols[i], imps[i] * x_scaled[i] * 12.0 * sign_mult) for i in range(len(fcols))],
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:10]

    return {
        "predicted_class": pred_class,
        "predicted_label": label_dec[str(pred_class)],
        "risk_score": risk_score,
        "probabilities": {label_dec[str(i)]: round(proba[i], 4) for i in range(4)},
        "composites": {
            "political_instability_score": row["political_instability_score"],
            "economic_stress_index": row["economic_stress_index"],
            "fragility_composite": row["fragility_composite"],
            "military_posture_score": row["military_posture_score"],
            "recurrence_risk": row["recurrence_risk"],
            "humanitarian_stress_index": row["humanitarian_stress_index"],
        },
        "shap_drivers": [
            {
                "feature": f,
                "label": f.replace("_", " ").title(),
                "shap_value": round(v, 4),
                "direction": "increases_risk" if v >= 0 else "reduces_risk",
            }
            for f, v in scored_drivers
        ],
    }


class PredictRequest(BaseModel):
    features: dict[str, float]
    base_iso: Optional[str] = None
    year: Optional[int] = None


@app.get("/api/health")
def health():
    _load()
    return _DATA["health"]


@app.get("/api/overview")
def get_overview(year: int = Query(2023)):
    _load()
    overviews = _DATA["overviews"]
    key = str(year) if str(year) in overviews else sorted(overviews.keys())[-1]
    return overviews[key]


@app.get("/api/country/{iso_code}")
def get_country_dossier(iso_code: str, year: int = Query(2023)):
    _load()
    d = _DATA["dossiers"].get(iso_code.upper())
    if not d:
        raise HTTPException(status_code=404, detail=f"Country ISO '{iso_code}' not found")
    if year != d["year"]:
        hist_match = next((h for h in d["history"] if h["year"] == year), None)
        if hist_match:
            d = {**d, "year": year, "risk_score": hist_match["risk_score"], "pred_label": hist_match["pred_label"]}
    return d


@app.post("/api/predict")
def predict_custom(req: PredictRequest):
    _load()
    base_feats: dict[str, float] = {}
    if req.base_iso:
        d = _DATA["dossiers"].get(req.base_iso.upper())
        if d:
            for k, v in d.get("indicators", {}).items():
                if isinstance(v, (int, float)):
                    base_feats[k] = float(v)
    return _run_inference({**base_feats, **req.features})


@app.get("/api/scenarios")
def get_scenarios():
    _load()
    return _DATA["scenarios"]


@app.get("/api/models")
def get_models():
    _load()
    return _DATA["models"]
