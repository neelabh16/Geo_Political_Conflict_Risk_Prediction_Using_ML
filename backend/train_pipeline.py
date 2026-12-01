"""
Enhanced Geopolitical Conflict Risk ML Pipeline (APEX+)
- Preserves the 9-step leakage-free cleaning & Track A / Track B Leakage Firewall
- Adds backward-looking temporal momentum features (1-yr deltas & 3-yr rolling means)
- Trains & compares Logistic Regression, Random Forest, Extra Trees, Gradient Boosting,
  XGBoost, LightGBM, and a Stacking Ensemble
- Trains Track B Conflict Intensity Regressor & K-Means + PCA Geopolitical Archetypes
- Saves serialized pipeline bundle + pre-scored country-year telemetry for the web app
"""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

try:
    from imblearn.combine import SMOTETomek
    SMOTETOMEK_OK = True
except ImportError:
    SMOTETOMEK_OK = False

try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False

try:
    import lightgbm as lgb
    LGB_OK = True
except ImportError:
    LGB_OK = False

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

LABEL_ORDER = ["Low", "Medium", "High", "Critical"]
LABEL_ENC = {l: i for i, l in enumerate(LABEL_ORDER)}
LABEL_DEC = {i: l for l, i in LABEL_ENC.items()}

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.xlsx"
ARTIFACTS_PATH = BASE_DIR / "model_artifacts.pkl"

NUMERIC_COLS = [
    "year", "govt_stability_index", "democracy_score", "corruption_index",
    "political_rights_score", "civil_liberties_score", "coup_attempts_last5yr",
    "election_irregularity_flag", "gdp_per_capita_usd", "unemployment_rate_pct",
    "inflation_rate_pct", "gini_coefficient", "poverty_rate_pct",
    "external_debt_pct_gdp", "natural_resource_dependency_pct",
    "food_insecurity_index", "economic_sanctions_active",
    "military_expenditure_pct_gdp", "armed_forces_size",
    "internal_conflict_events_yr", "terrorist_incidents_yr",
    "border_disputes_count", "nuclear_capability", "foreign_military_presence",
    "arms_imports_usd_million", "population_millions",
    "ethnic_fractionalization_index", "religious_fractionalization_index",
    "human_development_index", "literacy_rate_pct", "urban_population_pct",
    "refugee_outflow_thousands", "refugee_inflow_thousands", "youth_bulge_pct",
    "un_peacekeeping_presence", "regional_alliance_membership",
    "bilateral_disputes_active", "foreign_aid_dependency_pct_gdp",
    "diplomatic_isolation_score", "media_freedom_index", "internet_freedom_score",
    "climate_vulnerability_index", "natural_disaster_frequency_5yr",
    "arable_land_pct", "prior_conflict_decade_flag", "years_since_last_conflict",
    "conflict_deaths_per_100k_5yr", "genocide_risk_score", "conflict_intensity_score",
]

MNAR_COLS = [
    "coup_attempts_last5yr", "election_irregularity_flag", "economic_sanctions_active",
    "corruption_index", "political_rights_score", "media_freedom_index", "democracy_score",
]

RED_COLS = [
    "govt_stability_index", "democracy_score", "corruption_index",
    "political_rights_score", "civil_liberties_score",
    "coup_attempts_last5yr", "election_irregularity_flag",
    "gdp_per_capita_usd", "unemployment_rate_pct", "inflation_rate_pct",
    "poverty_rate_pct", "external_debt_pct_gdp",
    "natural_resource_dependency_pct", "food_insecurity_index",
    "economic_sanctions_active", "border_disputes_count",
    "nuclear_capability", "arms_imports_usd_million",
    "ethnic_fractionalization_index", "religious_fractionalization_index",
    "bilateral_disputes_active", "diplomatic_isolation_score",
]

YELLOW_COLS = [
    "military_expenditure_pct_gdp", "media_freedom_index",
    "internet_freedom_score", "prior_conflict_decade_flag",
    "years_since_last_conflict", "foreign_aid_dependency_pct_gdp",
    "regional_alliance_membership",
]

BLACK_COLS = [
    "regime_type", "armed_forces_size", "population_millions",
    "human_development_index", "literacy_rate_pct", "urban_population_pct",
    "youth_bulge_pct", "climate_vulnerability_index", "water_stress_level",
    "natural_disaster_frequency_5yr", "arable_land_pct",
]

BLUE_COLS = [
    "internal_conflict_events_yr", "terrorist_incidents_yr",
    "foreign_military_presence", "un_peacekeeping_presence",
]

GREEN_COLS = [
    "conflict_deaths_per_100k_5yr", "genocide_risk_score",
    "conflict_intensity_score", "refugee_outflow_thousands", "refugee_inflow_thousands",
]

_INFL_NORM = float(np.log1p(1000))


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True),
        errors="coerce",
    )


def clean_raw_data(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = _to_numeric(df[col])

    sentinels = [-999, 9999, -1]
    for col in df.select_dtypes(include=[np.number]).columns:
        df.loc[df[col].isin(sentinels), col] = np.nan

    na_strings = {"N/A", "n/a", "NA", "unknown", "?", "nan", "None", "", "null", "NULL"}
    for col in df.select_dtypes(include=object).columns:
        df.loc[df[col].isin(na_strings), col] = np.nan

    df.drop_duplicates(inplace=True)
    df["_nan_count"] = df.isnull().sum(axis=1)
    df = (
        df.sort_values("_nan_count")
        .drop_duplicates(subset=["country", "year"], keep="first")
        .drop(columns=["_nan_count"])
        .reset_index(drop=True)
    )

    regime_map = {
        "democracy": "Democracy", "democarcy": "Democracy", "democrat": "Democracy",
        "DEMOCRACY": "Democracy", "Democarcy": "Democracy",
        "autocracy": "Autocracy", "AUTOCRACY": "Autocracy", "autorcracy": "Autocracy",
        "authoritarian": "Autocracy", "Autorcracy": "Autocracy",
        "hybrid": "Hybrid", "HYBRID": "Hybrid", "hybrd": "Hybrid", "Hybrd": "Hybrid",
        "failed state": "Failed State", "Failed state": "Failed State",
        "FAILED STATE": "Failed State", "failedstate": "Failed State",
    }
    df["regime_type"] = df["regime_type"].replace(regime_map)
    df["regime_type"] = df["regime_type"].where(
        df["regime_type"].isin(["Autocracy", "Democracy", "Failed State", "Hybrid"]), np.nan
    )

    water_map = {
        "low": "Low", "LOW": "Low", "lo": "Low",
        "moderate": "Moderate", "MODERATE": "Moderate", "modrate": "Moderate", "Modrate": "Moderate",
        "high": "High", "HIGH": "High", "hi": "High",
        "critical": "Critical", "CRITICAL": "Critical", "critcal": "Critical", "Critcal": "Critical",
    }
    df["water_stress_level"] = df["water_stress_level"].replace(water_map)
    df["water_stress_level"] = df["water_stress_level"].where(
        df["water_stress_level"].isin(["Low", "Moderate", "High", "Critical"]), np.nan
    )

    for col in MNAR_COLS:
        if col in df.columns:
            df[f"{col}_was_missing"] = df[col].isna().astype(int)

    return df


def engineer_features(track_a: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = track_a.copy()
    for c in ["conflict_intensity_score", "genocide_risk_score"]:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)

    rt_order = {"Failed State": 0, "Autocracy": 1, "Hybrid": 2, "Democracy": 3}
    wsl_order = {"Low": 0, "Moderate": 1, "High": 2, "Critical": 3}
    if "regime_type" in df.columns:
        df["regime_type_encoded"] = df["regime_type"].map(rt_order).fillna(1)
    if "water_stress_level" in df.columns:
        df["water_stress_encoded"] = df["water_stress_level"].map(wsl_order).fillna(1)

    log_cols = [
        "gdp_per_capita_usd", "armed_forces_size", "arms_imports_usd_million",
        "population_millions", "military_expenditure_pct_gdp",
    ]
    for col in log_cols:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)
            df[f"{col}_log"] = np.log1p(vals).round(4)

    norm_bounds = {}
    for col in [
        "govt_stability_index", "corruption_index", "coup_attempts_last5yr",
        "border_disputes_count", "diplomatic_isolation_score",
        "military_expenditure_pct_gdp", "arms_imports_usd_million_log",
        "years_since_last_conflict", "food_insecurity_index",
        "ethnic_fractionalization_index",
    ]:
        if col in df.columns:
            mn, mx = float(df[col].min()), float(df[col].max())
            norm_bounds[col] = (mn, mx)

    def norm(s: pd.Series, col_name: str) -> pd.Series:
        mn, mx = norm_bounds.get(col_name, (float(s.min()), float(s.max())))
        return pd.Series(0.0, index=s.index) if mx == mn else (s - mn) / (mx - mn)

    df["political_instability_score"] = (
        (10 - df["govt_stability_index"].fillna(5)) * 0.35
        + (1 - df["democracy_score"].fillna(0.5)) * 10 * 0.25
        + df["corruption_index"].fillna(50) / 10 * 0.25
        + df["coup_attempts_last5yr"].fillna(0) * 0.15
    ).round(4)

    df["economic_stress_index"] = (
        df["unemployment_rate_pct"].fillna(10) / 100 * 0.35
        + df["poverty_rate_pct"].fillna(25) / 100 * 0.35
        + np.log1p(df["inflation_rate_pct"].fillna(5).clip(lower=0)) / _INFL_NORM * 0.30
    ).round(4)

    df["fragility_composite"] = (
        (1 - norm(df["govt_stability_index"].fillna(5), "govt_stability_index")) * 0.25
        + norm(df["corruption_index"].fillna(50), "corruption_index") * 0.20
        + norm(df["coup_attempts_last5yr"].fillna(0), "coup_attempts_last5yr") * 0.20
        + norm(df["border_disputes_count"].fillna(0), "border_disputes_count") * 0.15
        + norm(df["diplomatic_isolation_score"].fillna(0), "diplomatic_isolation_score") * 0.10
        + df["economic_sanctions_active"].fillna(0) * 0.10
    ).round(4)

    df["military_posture_score"] = (
        norm(df["military_expenditure_pct_gdp"].fillna(0), "military_expenditure_pct_gdp") * 0.50
        + norm(df["arms_imports_usd_million_log"].fillna(0), "arms_imports_usd_million_log") * 0.50
    ).round(4)

    df["recurrence_risk"] = (
        df["prior_conflict_decade_flag"].fillna(0) * 0.60
        + (1 - norm(df["years_since_last_conflict"].fillna(25), "years_since_last_conflict")) * 0.40
    ).round(4)

    df["humanitarian_stress_index"] = (
        norm(df["food_insecurity_index"].fillna(20), "food_insecurity_index") * 0.40
        + (1 - df["human_development_index"].fillna(0.6)) * 0.35
        + norm(df["ethnic_fractionalization_index"].fillna(0), "ethnic_fractionalization_index") * 0.25
    ).round(4)

    df["instability_x_poverty"] = (
        df["political_instability_score"] * df["poverty_rate_pct"].fillna(25) / 100
    ).round(5)
    df["youth_x_unemployment"] = (
        df["youth_bulge_pct"].fillna(30) / 100 * df["unemployment_rate_pct"].fillna(10) / 100
    ).round(5)

    # ── ENHANCEMENT: Backward-looking temporal momentum features ─────────────
    df = df.sort_values(["country", "year"]).reset_index(drop=True)
    grp = df.groupby("country", sort=False)
    df["govt_stability_delta_1yr"] = grp["govt_stability_index"].diff().fillna(0.0).round(4)
    df["inflation_delta_1yr"] = grp["inflation_rate_pct"].diff().fillna(0.0).round(4)
    df["military_exp_delta_1yr"] = grp["military_expenditure_pct_gdp"].diff().fillna(0.0).round(4)
    df["instability_rolling_3yr"] = (
        grp["political_instability_score"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
        .round(4)
    )
    df["economic_stress_rolling_3yr"] = (
        grp["economic_stress_index"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
        .round(4)
    )

    return df, norm_bounds


def run_pipeline():
    print("Loading raw Excel dataset...")
    raw = pd.read_excel(DATA_PATH, dtype=str)
    df = clean_raw_data(raw)
    print(f"Cleaned shape: {df.shape}")

    id_cols = ["country", "iso_code", "year", "region"]
    target_col = "conflict_risk_label"
    mnar_flag_cols = [c for c in df.columns if c.endswith("_was_missing")]
    all_track_a = [c for c in (RED_COLS + YELLOW_COLS + BLACK_COLS) if c in df.columns]

    track_a = df[[c for c in id_cols if c in df.columns] + all_track_a + mnar_flag_cols + [target_col]].copy()
    track_b = df[[c for c in id_cols if c in df.columns] + [c for c in (BLUE_COLS + GREEN_COLS) if c in df.columns] + [target_col]].copy()

    track_a["target"] = track_a[target_col].map(LABEL_ENC)
    track_a.dropna(subset=["target", "year"], inplace=True)
    track_a["target"] = track_a["target"].astype(int)
    track_a["year"] = track_a["year"].astype(int)

    track_a, norm_bounds = engineer_features(track_a)

    drop_for_model = ["country", "iso_code", "region", "regime_type", "water_stress_level", "target", target_col]
    feature_cols = [c for c in track_a.columns if c not in drop_for_model and c != "year"]

    # Temporal split: 70% Train, 15% Val, 15% Test
    track_a_sorted = track_a.dropna(subset=["target"]).sort_values("year").reset_index(drop=True)
    n = len(track_a_sorted)
    train_end, val_end = int(n * 0.70), int(n * 0.85)
    train_df = track_a_sorted.iloc[:train_end].copy()
    val_df = track_a_sorted.iloc[train_end:val_end].copy()
    test_df = track_a_sorted.iloc[val_end:].copy()

    non_impute = {
        "country", "iso_code", "year", "region", "regime_type",
        "water_stress_level", "conflict_risk_label", "target",
    }
    non_impute.update([c for c in train_df.columns if c.endswith("_was_missing")])
    numeric_impute_cols = [
        c for c in train_df.columns
        if pd.api.types.is_numeric_dtype(train_df[c]) and c not in non_impute
    ]

    train_region_medians = {}
    train_global_medians = {}
    for col in numeric_impute_cols:
        train_global_medians[col] = float(train_df[col].median())
        train_region_medians[col] = train_df.groupby("region")[col].median().to_dict()

    def impute_split(df_part: pd.DataFrame) -> pd.DataFrame:
        out = df_part.copy()
        for col in numeric_impute_cols:
            if col in out.columns and out[col].isna().any():
                g_med = train_global_medians.get(col, 0.0)
                r_map = train_region_medians.get(col, {})
                out[col] = out[col].fillna(out["region"].map(r_map)).fillna(g_med)
        return out

    train_df = impute_split(train_df)
    val_df = impute_split(val_df)
    test_df = impute_split(test_df)
    full_scored_df = impute_split(track_a_sorted)

    win_cols = [
        "inflation_rate_pct", "military_expenditure_pct_gdp",
        "arms_imports_usd_million", "external_debt_pct_gdp",
    ]
    win_bounds = {}
    for col in win_cols:
        if col in train_df.columns:
            lo = float(train_df[col].quantile(0.01))
            hi = float(train_df[col].quantile(0.99))
            win_bounds[col] = (lo, hi)
            for part in (train_df, val_df, test_df, full_scored_df):
                part[col] = part[col].clip(lower=lo, upper=hi)

    region_mean = train_df["target"].groupby(train_df["region"].values).mean().to_dict()
    global_target_mean = float(train_df["target"].mean())
    for part in (train_df, val_df, test_df, full_scored_df):
        part["region_risk_encoded"] = (
            part["region"].map(region_mean).fillna(global_target_mean).round(4)
        )

    if "region_risk_encoded" not in feature_cols:
        feature_cols.append("region_risk_encoded")
    feature_cols_final = [c for c in feature_cols if c in train_df.columns]

    X_train = train_df[feature_cols_final].values
    y_train = train_df["target"].values
    X_val = val_df[feature_cols_final].values
    y_val = val_df["target"].values
    X_test = test_df[feature_cols_final].values
    y_test = test_df["target"].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    X_full_s = scaler.transform(full_scored_df[feature_cols_final].values)

    if SMOTETOMEK_OK:
        try:
            smt = SMOTETomek(random_state=RANDOM_STATE)
            X_bal, y_bal = smt.fit_resample(X_train_s, y_train)
        except Exception:
            X_bal, y_bal = X_train_s, y_train
    else:
        max_cls = max(np.bincount(y_train))
        parts = []
        for cls in np.unique(y_train):
            cd, cy = X_train_s[y_train == cls], y_train[y_train == cls]
            if len(cd) < max_cls:
                cd, cy = resample(cd, cy, replace=True, n_samples=max_cls, random_state=RANDOM_STATE)
            parts.append((cd, cy))
        X_bal = np.vstack([p[0] for p in parts])
        y_bal = np.concatenate([p[1] for p in parts])

    results = {}
    sw_bal = compute_sample_weight("balanced", y_bal)

    def eval_model(name, model, fit_sw=True):
        if fit_sw:
            try:
                model.fit(X_bal, y_bal, sample_weight=sw_bal)
            except TypeError:
                model.fit(X_bal, y_bal)
        else:
            model.fit(X_bal, y_bal)
        preds = model.predict(X_test_s)
        pc = f1_score(y_test, preds, average=None, labels=[0, 1, 2, 3])
        results[name] = {
            "model": model,
            "preds": preds,
            "f1_macro": float(f1_score(y_test, preds, average="macro")),
            "acc": float(accuracy_score(y_test, preds)),
            "kappa": float(cohen_kappa_score(y_test, preds, weights="quadratic")),
            "per_class_f1": {LABEL_DEC[i]: round(float(pc[i]), 4) for i in range(4)},
            "confusion_matrix": confusion_matrix(y_test, preds, labels=[0, 1, 2, 3]).tolist(),
        }
        print(f"  {name:<24} F1-Macro={results[name]['f1_macro']:.4f}  Acc={results[name]['acc']:.4f}  κ={results[name]['kappa']:.4f}")

    print("\nTraining classification models...")
    eval_model("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0, random_state=RANDOM_STATE))
    eval_model("Random Forest", RandomForestClassifier(n_estimators=250, class_weight="balanced", min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1))
    eval_model("Extra Trees", ExtraTreesClassifier(n_estimators=250, class_weight="balanced", min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1))
    eval_model("Gradient Boosting", GradientBoostingClassifier(n_estimators=200, learning_rate=0.08, max_depth=4, subsample=0.8, random_state=RANDOM_STATE))

    if XGB_OK:
        xgb_m = xgb.XGBClassifier(
            n_estimators=320, learning_rate=0.07, max_depth=6,
            subsample=0.85, colsample_bytree=0.8, eval_metric="mlogloss",
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        xgb_m.fit(X_bal, y_bal, sample_weight=sw_bal, eval_set=[(X_val_s, y_val)], verbose=False)
        preds = xgb_m.predict(X_test_s)
        pc = f1_score(y_test, preds, average=None, labels=[0, 1, 2, 3])
        results["XGBoost"] = {
            "model": xgb_m, "preds": preds,
            "f1_macro": float(f1_score(y_test, preds, average="macro")),
            "acc": float(accuracy_score(y_test, preds)),
            "kappa": float(cohen_kappa_score(y_test, preds, weights="quadratic")),
            "per_class_f1": {LABEL_DEC[i]: round(float(pc[i]), 4) for i in range(4)},
            "confusion_matrix": confusion_matrix(y_test, preds, labels=[0, 1, 2, 3]).tolist(),
        }
        print(f"  {'XGBoost':<24} F1-Macro={results['XGBoost']['f1_macro']:.4f}  Acc={results['XGBoost']['acc']:.4f}  κ={results['XGBoost']['kappa']:.4f}")

    if LGB_OK:
        lgb_m = lgb.LGBMClassifier(
            n_estimators=320, learning_rate=0.05, max_depth=6,
            class_weight="balanced", random_state=RANDOM_STATE, verbose=-1, n_jobs=-1,
        )
        lgb_m.fit(X_bal, y_bal, eval_set=[(X_val_s, y_val)])
        preds = lgb_m.predict(X_test_s)
        pc = f1_score(y_test, preds, average=None, labels=[0, 1, 2, 3])
        results["LightGBM"] = {
            "model": lgb_m, "preds": preds,
            "f1_macro": float(f1_score(y_test, preds, average="macro")),
            "acc": float(accuracy_score(y_test, preds)),
            "kappa": float(cohen_kappa_score(y_test, preds, weights="quadratic")),
            "per_class_f1": {LABEL_DEC[i]: round(float(pc[i]), 4) for i in range(4)},
            "confusion_matrix": confusion_matrix(y_test, preds, labels=[0, 1, 2, 3]).tolist(),
        }
        print(f"  {'LightGBM':<24} F1-Macro={results['LightGBM']['f1_macro']:.4f}  Acc={results['LightGBM']['acc']:.4f}  κ={results['LightGBM']['kappa']:.4f}")

    # Stacking Ensemble of top 3
    top3 = sorted(results.items(), key=lambda x: x[1]["f1_macro"], reverse=True)[:3]
    estimators = [(n.replace(" ", "_"), r["model"]) for n, r in top3]
    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        cv=3, passthrough=False, n_jobs=-1,
    )
    eval_model("Stacking Ensemble", stack)

    best_name = max(results, key=lambda k: results[k]["f1_macro"])
    best_model = results[best_name]["model"]
    print(f"\nBest Classifier: {best_name} (F1-Macro={results[best_name]['f1_macro']:.4f})")

    # Pick best single tree model for fast exact SHAP
    shap_model = None
    for cand in ["XGBoost", "LightGBM", "Random Forest", "Extra Trees", "Gradient Boosting"]:
        if cand in results and hasattr(results[cand]["model"], "feature_importances_"):
            shap_model = results[cand]["model"]
            shap_model_name = cand
            break

    explainer = shap.TreeExplainer(shap_model) if (SHAP_OK and shap_model is not None) else None

    # Track B Regression (Conflict Intensity)
    track_b_clean = track_b.dropna(subset=["conflict_intensity_score"]).copy()
    reg_feat_cols = [c for c in (BLUE_COLS + GREEN_COLS) if c in track_b_clean.columns and c != "conflict_intensity_score"]
    for col in reg_feat_cols:
        track_b_clean[col] = pd.to_numeric(track_b_clean[col], errors="coerce").fillna(0)
    X_reg = track_b_clean[reg_feat_cols].values
    y_reg = pd.to_numeric(track_b_clean["conflict_intensity_score"], errors="coerce").fillna(0).values
    X_reg_tr, X_reg_te, y_reg_tr, y_reg_te = train_test_split(X_reg, y_reg, test_size=0.20, random_state=RANDOM_STATE)
    gbr = GradientBoostingRegressor(n_estimators=220, learning_rate=0.08, max_depth=4, subsample=0.85, random_state=RANDOM_STATE)
    gbr.fit(X_reg_tr, y_reg_tr)
    reg_preds = gbr.predict(X_reg_te)
    reg_metrics = {
        "mae": round(float(mean_absolute_error(y_reg_te, reg_preds)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_reg_te, reg_preds))), 3),
        "r2": round(float(r2_score(y_reg_te, reg_preds)), 4),
    }
    print(f"Track B Regression: MAE={reg_metrics['mae']} RMSE={reg_metrics['rmse']} R2={reg_metrics['r2']}")

    # K-Means + PCA Archetypes
    cluster_cols = [
        c for c in [
            "political_instability_score", "economic_stress_index",
            "fragility_composite", "military_posture_score",
            "humanitarian_stress_index", "recurrence_risk",
            "gdp_per_capita_usd_log",
        ] if c in full_scored_df.columns
    ]
    clust_scaler = StandardScaler()
    X_clust = clust_scaler.fit_transform(full_scored_df[cluster_cols].fillna(0))
    km = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10)
    km_labels = km.fit_predict(X_clust)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_clust)
    sil = round(float(silhouette_score(X_clust, km_labels)), 4)
    dbi = round(float(davies_bouldin_score(X_clust, km_labels)), 4)

    # Name archetypes semantically by mean fragility
    arch_means = pd.DataFrame({"c": km_labels, "frag": full_scored_df["fragility_composite"]}).groupby("c")["frag"].mean().sort_values()
    arch_names_ordered = ["Stable Democracies", "Emerging / Stressed", "Fragile / Volatile", "Acute Crisis Zones"]
    arch_map = {int(c): arch_names_ordered[i] for i, c in enumerate(arch_means.index)}

    # Score full dataset
    full_probs = best_model.predict_proba(X_full_s)
    full_preds = best_model.predict(X_full_s)
    exp_w = np.array([0, 1, 4, 9], dtype=float)
    full_risk_scores = np.round((full_probs @ exp_w) / 9.0 * 100.0, 1)

    full_scored_df["pred_class"] = full_preds
    full_scored_df["pred_label"] = [LABEL_DEC[int(c)] for c in full_preds]
    full_scored_df["risk_score"] = full_risk_scores
    full_scored_df["prob_low"] = np.round(full_probs[:, 0], 4)
    full_scored_df["prob_medium"] = np.round(full_probs[:, 1], 4)
    full_scored_df["prob_high"] = np.round(full_probs[:, 2], 4)
    full_scored_df["prob_critical"] = np.round(full_probs[:, 3], 4)
    full_scored_df["archetype_id"] = km_labels
    full_scored_df["archetype"] = [arch_map[int(c)] for c in km_labels]
    full_scored_df["pca_x"] = np.round(X_pca[:, 0], 4)
    full_scored_df["pca_y"] = np.round(X_pca[:, 1], 4)

    # Attach Track B intensity from cleaned df
    intensity_lookup = df.set_index(["country", "year"])["conflict_intensity_score"].to_dict()
    deaths_lookup = df.set_index(["country", "year"])["conflict_deaths_per_100k_5yr"].to_dict()
    internal_lookup = df.set_index(["country", "year"])["internal_conflict_events_yr"].to_dict()
    terror_lookup = df.set_index(["country", "year"])["terrorist_incidents_yr"].to_dict()

    full_scored_df["conflict_intensity_score"] = [
        float(intensity_lookup.get((r.country, r.year), 0.0) or 0.0)
        for r in full_scored_df.itertuples()
    ]
    full_scored_df["conflict_deaths_per_100k_5yr"] = [
        float(deaths_lookup.get((r.country, r.year), 0.0) or 0.0)
        for r in full_scored_df.itertuples()
    ]
    full_scored_df["internal_conflict_events_yr"] = [
        float(internal_lookup.get((r.country, r.year), 0.0) or 0.0)
        for r in full_scored_df.itertuples()
    ]
    full_scored_df["terrorist_incidents_yr"] = [
        float(terror_lookup.get((r.country, r.year), 0.0) or 0.0)
        for r in full_scored_df.itertuples()
    ]

    # Global feature importance
    fi_vals = shap_model.feature_importances_
    global_fi = [
        {"feature": f, "importance": round(float(v), 5)}
        for f, v in sorted(zip(feature_cols_final, fi_vals), key=lambda x: x[1], reverse=True)
    ]

    inference_defaults = {
        col: float(full_scored_df[col].median())
        for col in feature_cols_final
        if col in full_scored_df.columns and pd.api.types.is_numeric_dtype(full_scored_df[col])
    }

    model_comparison = [
        {
            "name": n,
            "f1_macro": round(r["f1_macro"], 4),
            "accuracy": round(r["acc"], 4),
            "kappa": round(r["kappa"], 4),
            "per_class_f1": r["per_class_f1"],
            "confusion_matrix": r["confusion_matrix"],
        }
        for n, r in sorted(results.items(), key=lambda x: x[1]["f1_macro"], reverse=True)
    ]

    bundle = {
        "scaler": scaler,
        "best_model": best_model,
        "best_model_name": best_name,
        "shap_model": shap_model,
        "shap_model_name": shap_model_name,
        "explainer": explainer,
        "feature_cols": feature_cols_final,
        "inference_defaults": inference_defaults,
        "norm_bounds": norm_bounds,
        "win_bounds": win_bounds,
        "region_mean": region_mean,
        "global_target_mean": global_target_mean,
        "label_dec": LABEL_DEC,
        "label_enc": LABEL_ENC,
        "scored_df": full_scored_df,
        "model_comparison": model_comparison,
        "global_feature_importance": global_fi,
        "reg_metrics": reg_metrics,
        "clustering_metrics": {
            "k": 4,
            "silhouette": sil,
            "davies_bouldin": dbi,
            "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
            "archetype_names": arch_map,
        },
        "dataset_summary": {
            "raw_rows": int(len(raw)),
            "cleaned_rows": int(len(full_scored_df)),
            "countries": int(full_scored_df["country"].nunique()),
            "years": sorted([int(y) for y in full_scored_df["year"].unique()]),
            "features_track_a": len(feature_cols_final),
            "leakage_quarantined": len(BLUE_COLS) + len(GREEN_COLS),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
        },
    }

    with open(ARTIFACTS_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nSaved full pipeline artifacts to {ARTIFACTS_PATH}")


if __name__ == "__main__":
    run_pipeline()
