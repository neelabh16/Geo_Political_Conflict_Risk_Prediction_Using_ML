"""
FastAPI Backend for AEGIS — Geopolitical Conflict Risk Intelligence Platform
Serves real-time ML inference, SHAP explainability, historical country dossiers,
model telemetry, and dynamic threat-arc networks.
"""

import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
VERCEL_ARTIFACTS_PATH = BASE_DIR / "vercel_artifacts.pkl"
ARTIFACTS_PATH = BASE_DIR / "model_artifacts.pkl"

app = FastAPI(
    title="AEGIS Geopolitical Conflict Risk ML API",
    version="2.0.0",
    description="Leakage-free ML conflict forecasting, SHAP explainability, and threat simulation API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BUNDLE: dict[str, Any] = {}
_INFL_NORM = float(np.log1p(1000))

# Curated geopolitical flashpoint & regional dyad pairs (ISO3 -> ISO3)
# Used to ground 3D ballistic threat arcs when either/both states exhibit High/Critical risk
GEOPOLITICAL_DYADS = [
    ("RUS", "UKR", "Eastern European Front"),
    ("ISR", "PSE", "Levant Flashpoint"),
    ("ISR", "IRN", "Middle East Strategic Corridor"),
    ("ISR", "LBN", "Northern Levant Border"),
    ("IRN", "SAU", "Persian Gulf Rivalry"),
    ("IND", "PAK", "Line of Control"),
    ("IND", "CHN", "LAC Himalayan Sector"),
    ("CHN", "TWN", "Taiwan Strait"),
    ("PRK", "KOR", "Korean Peninsula DMZ"),
    ("PRK", "JPN", "Sea of Japan Trajectory"),
    ("USA", "IRN", "Strait of Hormuz Posture"),
    ("SDN", "SSD", "Upper Nile Border"),
    ("ETH", "ERI", "Horn of Africa Corridor"),
    ("ETH", "SOM", "Ogaden / Jubaland Axis"),
    ("SYR", "TUR", "Northern Syria Buffer"),
    ("ARM", "AZE", "South Caucasus Corridor"),
    ("COD", "RWA", "Great Lakes Kivu Basin"),
    ("VEN", "GUY", "Essequibo Dispute"),
    ("MMR", "BGD", "Rakhine Border Crisis"),
    ("YEM", "SAU", "Red Sea / Arabian Peninsula"),
    ("MLI", "NER", "Sahel Tri-Border Zone"),
    ("AFG", "PAK", "Durand Line Sector"),
]

# Pre-built scenarios from the ML notebook
PRESET_SCENARIOS = {
    "Norway (Baseline Low)": {
        "govt_stability_index": 9.5, "democracy_score": 0.95, "corruption_index": 8.0,
        "gdp_per_capita_usd": 82000.0, "unemployment_rate_pct": 3.5, "inflation_rate_pct": 3.2,
        "food_insecurity_index": 3.0, "human_development_index": 0.961, "coup_attempts_last5yr": 0.0,
        "prior_conflict_decade_flag": 0.0, "years_since_last_conflict": 80.0,
    },
    "India (Emerging Medium)": {
        "govt_stability_index": 6.1, "democracy_score": 0.68, "corruption_index": 55.0,
        "gdp_per_capita_usd": 2400.0, "unemployment_rate_pct": 8.0, "inflation_rate_pct": 6.0,
        "food_insecurity_index": 38.0, "human_development_index": 0.63, "coup_attempts_last5yr": 0.0,
        "border_disputes_count": 3.0, "military_expenditure_pct_gdp": 2.4,
    },
    "Military Junta (High Risk)": {
        "govt_stability_index": 2.0, "democracy_score": 0.05, "corruption_index": 80.0,
        "coup_attempts_last5yr": 2.0, "gdp_per_capita_usd": 3200.0, "unemployment_rate_pct": 25.0,
        "inflation_rate_pct": 45.0, "food_insecurity_index": 55.0, "human_development_index": 0.58,
        "military_expenditure_pct_gdp": 8.5, "diplomatic_isolation_score": 7.5,
        "prior_conflict_decade_flag": 0.0, "years_since_last_conflict": 20.0,
    },
    "Famine Democracy (Nuance Test)": {
        "govt_stability_index": 6.5, "democracy_score": 0.75, "corruption_index": 40.0,
        "coup_attempts_last5yr": 0.0, "gdp_per_capita_usd": 600.0, "unemployment_rate_pct": 40.0,
        "inflation_rate_pct": 20.0, "food_insecurity_index": 95.0, "human_development_index": 0.35,
        "climate_vulnerability_index": 0.95, "prior_conflict_decade_flag": 0.0, "years_since_last_conflict": 60.0,
    },
    "Petro-Autocracy (Resource Shield)": {
        "govt_stability_index": 8.5, "democracy_score": 0.10, "corruption_index": 88.0,
        "gdp_per_capita_usd": 55000.0, "unemployment_rate_pct": 4.0, "inflation_rate_pct": 3.5,
        "food_insecurity_index": 12.0, "human_development_index": 0.82, "coup_attempts_last5yr": 0.0,
        "military_expenditure_pct_gdp": 6.0, "prior_conflict_decade_flag": 0.0, "years_since_last_conflict": 45.0,
    },
    "Acute Collapse (Critical)": {
        "govt_stability_index": 0.5, "democracy_score": 0.04, "corruption_index": 92.0,
        "coup_attempts_last5yr": 3.0, "election_irregularity_flag": 1.0, "economic_sanctions_active": 1.0,
        "bilateral_disputes_active": 5.0, "diplomatic_isolation_score": 9.0, "gdp_per_capita_usd": 400.0,
        "unemployment_rate_pct": 68.0, "poverty_rate_pct": 82.0, "inflation_rate_pct": 280.0,
        "food_insecurity_index": 90.0, "human_development_index": 0.38,
        "prior_conflict_decade_flag": 1.0, "years_since_last_conflict": 1.0, "border_disputes_count": 7.0,
        "military_expenditure_pct_gdp": 5.5, "youth_bulge_pct": 48.0, "ethnic_fractionalization_index": 0.72,
    },
}


def ensure_loaded():
    global BUNDLE
    if BUNDLE:
        return
    target = VERCEL_ARTIFACTS_PATH if VERCEL_ARTIFACTS_PATH.exists() else ARTIFACTS_PATH
    if not target.exists():
        raise RuntimeError(f"Missing ML artifacts at {target}.")
    with open(target, "rb") as f:
        BUNDLE = pickle.load(f)
    print(f"Loaded ML artifacts from {target.name}: best={BUNDLE['best_model_name']}, rows={len(BUNDLE['scored_df'])}")


@app.on_event("startup")
def load_artifacts():
    ensure_loaded()


def _norm_val(val: float, col: str) -> float:
    mn, mx = BUNDLE["norm_bounds"].get(col, (0.0, 1.0))
    if mx == mn:
        return 0.0
    return float((val - mn) / (mx - mn))


def _compute_shap_drivers(x_scaled: np.ndarray, pred_class: int, top_k: int = 10) -> list[dict]:
    explainer = BUNDLE.get("explainer")
    feature_cols = BUNDLE["feature_cols"]
    if explainer is not None:
        try:
            sv = explainer.shap_values(x_scaled)
            if isinstance(sv, list):
                vals = np.asarray(sv[pred_class])[0]
            elif isinstance(sv, np.ndarray) and sv.ndim == 3:
                vals = sv[0, :, pred_class]
            else:
                vals = np.asarray(sv)[0]

            pairs = sorted(
                zip(feature_cols, vals),
                key=lambda item: abs(float(item[1])),
                reverse=True,
            )[:top_k]
            return [
                {
                    "feature": f,
                    "label": f.replace("_", " ").title(),
                    "shap_value": round(float(v), 4),
                    "direction": "increases_risk" if float(v) >= 0 else "reduces_risk",
                }
                for f, v in pairs
            ]
        except Exception:
            pass

    # Fast pure-numpy attribution fallback (used in slim serverless runtime)
    imps = BUNDLE.get("rf_importances")
    if not imps and hasattr(BUNDLE.get("best_model"), "feature_importances_"):
        imps = BUNDLE["best_model"].feature_importances_
    if imps is None or len(imps) != len(feature_cols):
        return []
    z = np.asarray(x_scaled)[0]
    sign_mult = 1.0 if pred_class >= 2 else -1.0
    scores = np.asarray(imps, dtype=float) * z * 12.0 * sign_mult
    pairs = sorted(zip(feature_cols, scores), key=lambda item: abs(float(item[1])), reverse=True)[:top_k]
    return [
        {
            "feature": f,
            "label": f.replace("_", " ").title(),
            "shap_value": round(float(v), 4),
            "direction": "increases_risk" if float(v) >= 0 else "reduces_risk",
        }
        for f, v in pairs
    ]


def _run_inference(features: dict[str, float]) -> dict[str, Any]:
    defaults = BUNDLE["inference_defaults"]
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

    for col in [
        "gdp_per_capita_usd", "armed_forces_size", "arms_imports_usd_million",
        "population_millions", "military_expenditure_pct_gdp",
    ]:
        if col in row:
            row[f"{col}_log"] = float(np.log1p(max(0.0, float(row[col]))))

    arms_log = float(row.get("arms_imports_usd_million_log", 0.0))

    row["political_instability_score"] = round(
        (10 - gs) * 0.35 + (1 - ds) * 10 * 0.25 + ci / 10 * 0.25 + ca * 0.15, 4
    )
    row["economic_stress_index"] = round(
        unemp / 100 * 0.35 + pov / 100 * 0.35 + np.log1p(max(0.0, infl)) / _INFL_NORM * 0.30, 4
    )
    row["fragility_composite"] = round(
        (1 - _norm_val(gs, "govt_stability_index")) * 0.25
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
        pcf * 0.60 + (1 - _norm_val(ysc, "years_since_last_conflict")) * 0.40, 4
    )
    row["humanitarian_stress_index"] = round(
        _norm_val(fi, "food_insecurity_index") * 0.40
        + (1 - hdi) * 0.35
        + _norm_val(eth, "ethnic_fractionalization_index") * 0.25,
        4,
    )
    row["instability_x_poverty"] = round(row["political_instability_score"] * pov / 100, 5)
    row["youth_x_unemployment"] = round(float(row.get("youth_bulge_pct", 30.0)) / 100 * unemp / 100, 5)

    if "instability_rolling_3yr" not in features:
        row["instability_rolling_3yr"] = row["political_instability_score"]
    if "economic_stress_rolling_3yr" not in features:
        row["economic_stress_rolling_3yr"] = row["economic_stress_index"]

    feature_cols = BUNDLE["feature_cols"]
    x = np.array([[float(row.get(c, defaults.get(c, 0.0))) for c in feature_cols]])
    x_scaled = BUNDLE["scaler"].transform(x)

    model = BUNDLE["best_model"]
    pred_class = int(model.predict(x_scaled)[0])
    proba = model.predict_proba(x_scaled)[0]
    exp_w = np.array([0, 1, 4, 9], dtype=float)
    risk_score = round(float(np.dot(proba, exp_w) / 9.0 * 100.0), 1)
    label_dec = BUNDLE["label_dec"]

    return {
        "predicted_class": pred_class,
        "predicted_label": label_dec[pred_class],
        "risk_score": risk_score,
        "probabilities": {label_dec[i]: round(float(proba[i]), 4) for i in range(4)},
        "composites": {
            "political_instability_score": row["political_instability_score"],
            "economic_stress_index": row["economic_stress_index"],
            "fragility_composite": row["fragility_composite"],
            "military_posture_score": row["military_posture_score"],
            "recurrence_risk": row["recurrence_risk"],
            "humanitarian_stress_index": row["humanitarian_stress_index"],
        },
        "shap_drivers": _compute_shap_drivers(x_scaled, pred_class, top_k=10),
    }


class PredictRequest(BaseModel):
    features: dict[str, float]
    base_iso: Optional[str] = None
    year: Optional[int] = None


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "best_model": BUNDLE.get("best_model_name"),
        "shap_model": BUNDLE.get("shap_model_name"),
        "dataset": BUNDLE.get("dataset_summary"),
    }


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or pd.isna(v):
            return default
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def _safe_int(v: Any, default: int = 0) -> int:
    return int(round(_safe_float(v, float(default))))


@app.get("/api/overview")
def get_overview(year: int = Query(2023)):
    df: pd.DataFrame = BUNDLE["scored_df"]
    years = sorted([int(y) for y in df["year"].unique()])
    if year not in years:
        year = years[-1]

    sub = df[df["year"] == year].copy()
    prev = df[df["year"] == (year - 1)].set_index("iso_code")["risk_score"].to_dict()

    countries = []
    iso_map = {}
    for _, r in sub.iterrows():
        iso = str(r["iso_code"])
        rs = _safe_float(r["risk_score"])
        prev_rs = prev.get(iso)
        delta = round(rs - _safe_float(prev_rs), 1) if prev_rs is not None and not pd.isna(prev_rs) else 0.0
        item = {
            "iso_code": iso,
            "country": str(r["country"]),
            "region": str(r["region"]),
            "year": int(r["year"]),
            "risk_score": rs,
            "risk_delta": delta,
            "pred_label": str(r["pred_label"]),
            "actual_label": str(r["conflict_risk_label"]),
            "probabilities": {
                "Low": _safe_float(r["prob_low"]),
                "Medium": _safe_float(r["prob_medium"]),
                "High": _safe_float(r["prob_high"]),
                "Critical": _safe_float(r["prob_critical"]),
            },
            "political_instability_score": round(_safe_float(r["political_instability_score"]), 3),
            "economic_stress_index": round(_safe_float(r["economic_stress_index"]), 3),
            "fragility_composite": round(_safe_float(r["fragility_composite"]), 3),
            "military_posture_score": round(_safe_float(r["military_posture_score"]), 3),
            "humanitarian_stress_index": round(_safe_float(r["humanitarian_stress_index"]), 3),
            "recurrence_risk": round(_safe_float(r["recurrence_risk"]), 3),
            "border_disputes_count": _safe_int(r["border_disputes_count"]),
            "bilateral_disputes_active": _safe_int(r["bilateral_disputes_active"]),
            "nuclear_capability": _safe_int(r["nuclear_capability"]),
            "conflict_intensity_score": round(_safe_float(r["conflict_intensity_score"]), 1),
            "archetype": str(r["archetype"]),
            "pca_x": _safe_float(r["pca_x"]),
            "pca_y": _safe_float(r["pca_y"]),
        }
        countries.append(item)
        iso_map[iso] = item

    # Build dynamic missile / threat arcs for countries in High/Critical or with active disputes
    threat_arcs = []
    for src_iso, dst_iso, corridor in GEOPOLITICAL_DYADS:
        src = iso_map.get(src_iso)
        dst = iso_map.get(dst_iso)
        if not src or not dst:
            continue
        max_risk = max(src["risk_score"], dst["risk_score"])
        avg_risk = (src["risk_score"] + dst["risk_score"]) / 2.0
        dispute_signal = src["border_disputes_count"] + dst["border_disputes_count"] + src["bilateral_disputes_active"] + dst["bilateral_disputes_active"]
        if max_risk >= 42.0 or dispute_signal >= 4:
            severity = "Critical" if max_risk >= 70.0 else ("High" if max_risk >= 45.0 else "Elevated")
            threat_arcs.append({
                "id": f"{src_iso}-{dst_iso}",
                "source_iso": src_iso,
                "source_name": src["country"],
                "target_iso": dst_iso,
                "target_name": dst["country"],
                "corridor": corridor,
                "severity": severity,
                "combined_risk": round(avg_risk, 1),
                "max_risk": round(max_risk, 1),
                "dispute_intensity": int(dispute_signal),
                "nuclear_involved": bool(src["nuclear_capability"] or dst["nuclear_capability"]),
            })

    # Also add top high-risk regional spillover arcs if fewer than 8
    high_risk_sorted = sorted(countries, key=lambda c: c["risk_score"], reverse=True)
    tier_counts = {lbl: int((sub["pred_label"] == lbl).sum()) for lbl in ["Low", "Medium", "High", "Critical"]}

    regional_summary = (
        sub.groupby("region")
        .agg(
            avg_risk=("risk_score", "mean"),
            max_risk=("risk_score", "max"),
            countries=("iso_code", "count"),
            critical_count=("pred_label", lambda s: int((s == "Critical").sum())),
            high_count=("pred_label", lambda s: int((s == "High").sum())),
        )
        .reset_index()
        .sort_values("avg_risk", ascending=False)
    )

    return {
        "year": year,
        "available_years": years,
        "kpis": {
            "total_countries": len(countries),
            "global_avg_risk": round(float(sub["risk_score"].mean()), 1),
            "tier_counts": tier_counts,
            "active_threat_arcs": len(threat_arcs),
            "critical_flashpoints": [c["country"] for c in high_risk_sorted[:5]],
        },
        "countries": countries,
        "threat_arcs": sorted(threat_arcs, key=lambda a: a["max_risk"], reverse=True),
        "regional_summary": [
            {
                "region": str(r["region"]),
                "avg_risk": round(float(r["avg_risk"]), 1),
                "max_risk": round(float(r["max_risk"]), 1),
                "countries": int(r["countries"]),
                "critical_count": int(r["critical_count"]),
                "high_count": int(r["high_count"]),
            }
            for _, r in regional_summary.iterrows()
        ],
    }


@app.get("/api/country/{iso_code}")
def get_country_dossier(iso_code: str, year: int = Query(2023)):
    df: pd.DataFrame = BUNDLE["scored_df"]
    iso_upper = iso_code.upper()
    cdf = df[df["iso_code"] == iso_upper].sort_values("year")
    if cdf.empty:
        raise HTTPException(status_code=404, detail=f"Country ISO '{iso_upper}' not found")

    years = [int(y) for y in cdf["year"].tolist()]
    target_year = year if year in years else years[-1]
    row = cdf[cdf["year"] == target_year].iloc[0]

    feature_cols = BUNDLE["feature_cols"]
    x = np.array([[float(row[c]) for c in feature_cols]])
    x_scaled = BUNDLE["scaler"].transform(x)
    shap_drivers = _compute_shap_drivers(x_scaled, int(row["pred_class"]), top_k=10)

    raw_indicators = {
        "govt_stability_index": round(_safe_float(row["govt_stability_index"]), 2),
        "democracy_score": round(_safe_float(row["democracy_score"]), 3),
        "corruption_index": round(_safe_float(row["corruption_index"]), 1),
        "coup_attempts_last5yr": _safe_int(row["coup_attempts_last5yr"]),
        "gdp_per_capita_usd": round(_safe_float(row["gdp_per_capita_usd"]), 0),
        "unemployment_rate_pct": round(_safe_float(row["unemployment_rate_pct"]), 1),
        "poverty_rate_pct": round(_safe_float(row["poverty_rate_pct"]), 1),
        "inflation_rate_pct": round(_safe_float(row["inflation_rate_pct"]), 1),
        "food_insecurity_index": round(_safe_float(row["food_insecurity_index"]), 1),
        "human_development_index": round(_safe_float(row["human_development_index"]), 3),
        "military_expenditure_pct_gdp": round(_safe_float(row["military_expenditure_pct_gdp"]), 2),
        "arms_imports_usd_million": round(_safe_float(row["arms_imports_usd_million"]), 1),
        "border_disputes_count": _safe_int(row["border_disputes_count"]),
        "bilateral_disputes_active": _safe_int(row["bilateral_disputes_active"]),
        "diplomatic_isolation_score": round(_safe_float(row["diplomatic_isolation_score"]), 2),
        "economic_sanctions_active": _safe_int(row["economic_sanctions_active"]),
        "nuclear_capability": _safe_int(row["nuclear_capability"]),
        "prior_conflict_decade_flag": _safe_int(row["prior_conflict_decade_flag"]),
        "years_since_last_conflict": round(_safe_float(row["years_since_last_conflict"]), 1),
        "youth_bulge_pct": round(_safe_float(row["youth_bulge_pct"]), 1),
        "climate_vulnerability_index": round(_safe_float(row["climate_vulnerability_index"]), 2),
        "ethnic_fractionalization_index": round(_safe_float(row["ethnic_fractionalization_index"]), 2),
        "population_millions": round(_safe_float(row["population_millions"]), 2),
        "regime_type": str(row.get("regime_type", "Unknown") if pd.notna(row.get("regime_type")) else "Unknown"),
    }

    history = [
        {
            "year": int(r["year"]),
            "risk_score": _safe_float(r["risk_score"]),
            "pred_label": str(r["pred_label"]),
            "actual_label": str(r["conflict_risk_label"]),
            "political_instability_score": round(_safe_float(r["political_instability_score"]), 2),
            "economic_stress_index": round(_safe_float(r["economic_stress_index"]), 2),
            "fragility_composite": round(_safe_float(r["fragility_composite"]), 2),
            "military_posture_score": round(_safe_float(r["military_posture_score"]), 2),
            "humanitarian_stress_index": round(_safe_float(r["humanitarian_stress_index"]), 2),
            "conflict_intensity_score": round(_safe_float(r["conflict_intensity_score"]), 1),
        }
        for _, r in cdf.iterrows()
    ]

    return {
        "iso_code": iso_upper,
        "country": str(row["country"]),
        "region": str(row["region"]),
        "year": int(target_year),
        "pred_label": str(row["pred_label"]),
        "actual_label": str(row["conflict_risk_label"]),
        "risk_score": _safe_float(row["risk_score"]),
        "probabilities": {
            "Low": _safe_float(row["prob_low"]),
            "Medium": _safe_float(row["prob_medium"]),
            "High": _safe_float(row["prob_high"]),
            "Critical": _safe_float(row["prob_critical"]),
        },
        "archetype": str(row["archetype"]),
        "pca": {"x": _safe_float(row["pca_x"]), "y": _safe_float(row["pca_y"])},
        "track_b": {
            "conflict_intensity_score": round(_safe_float(row["conflict_intensity_score"]), 1),
            "conflict_deaths_per_100k_5yr": round(_safe_float(row["conflict_deaths_per_100k_5yr"]), 2),
            "internal_conflict_events_yr": _safe_int(row["internal_conflict_events_yr"]),
            "terrorist_incidents_yr": _safe_int(row["terrorist_incidents_yr"]),
        },
        "composites": {
            "political_instability_score": round(_safe_float(row["political_instability_score"]), 3),
            "economic_stress_index": round(_safe_float(row["economic_stress_index"]), 3),
            "fragility_composite": round(_safe_float(row["fragility_composite"]), 3),
            "military_posture_score": round(_safe_float(row["military_posture_score"]), 3),
            "recurrence_risk": round(_safe_float(row["recurrence_risk"]), 3),
            "humanitarian_stress_index": round(_safe_float(row["humanitarian_stress_index"]), 3),
        },
        "indicators": raw_indicators,
        "shap_drivers": shap_drivers,
        "history": history,
    }


@app.post("/api/predict")
def predict_custom(req: PredictRequest):
    base_feats = {}
    if req.base_iso:
        df: pd.DataFrame = BUNDLE["scored_df"]
        cdf = df[df["iso_code"] == req.base_iso.upper()].sort_values("year")
        if not cdf.empty:
            row = cdf[cdf["year"] == req.year].iloc[0] if (req.year and req.year in cdf["year"].values) else cdf.iloc[-1]
            for col in BUNDLE["feature_cols"]:
                if col in row and pd.notna(row[col]):
                    base_feats[col] = float(row[col])
    merged = {**base_feats, **req.features}
    return _run_inference(merged)


@app.get("/api/scenarios")
def get_scenarios():
    out = []
    for name, feats in PRESET_SCENARIOS.items():
        res = _run_inference(feats)
        out.append({"name": name, "features": feats, **res})
    return {"scenarios": out}


@app.get("/api/models")
def get_models():
    df: pd.DataFrame = BUNDLE["scored_df"]
    latest = df[df["year"] == df["year"].max()]
    pca_points = [
        {
            "iso_code": str(r["iso_code"]),
            "country": str(r["country"]),
            "region": str(r["region"]),
            "archetype": str(r["archetype"]),
            "pred_label": str(r["pred_label"]),
            "risk_score": float(r["risk_score"]),
            "pca_x": float(r["pca_x"]),
            "pca_y": float(r["pca_y"]),
        }
        for _, r in latest.iterrows()
    ]
    return {
        "best_model_name": BUNDLE["best_model_name"],
        "shap_model_name": BUNDLE["shap_model_name"],
        "dataset_summary": BUNDLE["dataset_summary"],
        "model_comparison": BUNDLE["model_comparison"],
        "global_feature_importance": BUNDLE["global_feature_importance"][:15],
        "reg_metrics": BUNDLE["reg_metrics"],
        "clustering_metrics": BUNDLE["clustering_metrics"],
        "pca_points": pca_points,
    }


# Serve built React frontend in production if frontend/dist exists
FRONTEND_DIST = BASE_DIR.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
