export type RiskLabel = 'Low' | 'Medium' | 'High' | 'Critical'

export interface Probabilities {
  Low: number
  Medium: number
  High: number
  Critical: number
}

export interface CountrySummary {
  iso_code: string
  country: string
  region: string
  year: number
  risk_score: number
  risk_delta: number
  pred_label: RiskLabel
  actual_label: string
  probabilities: Probabilities
  political_instability_score: number
  economic_stress_index: number
  fragility_composite: number
  military_posture_score: number
  humanitarian_stress_index: number
  recurrence_risk: number
  border_disputes_count: number
  bilateral_disputes_active: number
  nuclear_capability: number
  conflict_intensity_score: number
  archetype: string
  pca_x: number
  pca_y: number
}

export interface ThreatArc {
  id: string
  source_iso: string
  source_name: string
  target_iso: string
  target_name: string
  corridor: string
  severity: 'Critical' | 'High' | 'Elevated'
  combined_risk: number
  max_risk: number
  dispute_intensity: number
  nuclear_involved: boolean
}

export interface RegionalSummary {
  region: string
  avg_risk: number
  max_risk: number
  countries: number
  critical_count: number
  high_count: number
}

export interface OverviewResponse {
  year: number
  available_years: number[]
  kpis: {
    total_countries: number
    global_avg_risk: number
    tier_counts: Record<RiskLabel, number>
    active_threat_arcs: number
    critical_flashpoints: string[]
  }
  countries: CountrySummary[]
  threat_arcs: ThreatArc[]
  regional_summary: RegionalSummary[]
}

export interface ShapDriver {
  feature: string
  label: string
  shap_value: number
  direction: 'increases_risk' | 'reduces_risk'
}

export interface CountryHistoryPoint {
  year: number
  risk_score: number
  pred_label: RiskLabel
  actual_label: string
  political_instability_score: number
  economic_stress_index: number
  fragility_composite: number
  military_posture_score: number
  humanitarian_stress_index: number
  conflict_intensity_score: number
}

export interface CountryDossier {
  iso_code: string
  country: string
  region: string
  year: number
  pred_label: RiskLabel
  actual_label: string
  risk_score: number
  probabilities: Probabilities
  archetype: string
  pca: { x: number; y: number }
  track_b: {
    conflict_intensity_score: number
    conflict_deaths_per_100k_5yr: number
    internal_conflict_events_yr: number
    terrorist_incidents_yr: number
  }
  composites: {
    political_instability_score: number
    economic_stress_index: number
    fragility_composite: number
    military_posture_score: number
    recurrence_risk: number
    humanitarian_stress_index: number
  }
  indicators: Record<string, number | string>
  shap_drivers: ShapDriver[]
  history: CountryHistoryPoint[]
}

export interface PredictionResult {
  predicted_class: number
  predicted_label: RiskLabel
  risk_score: number
  probabilities: Probabilities
  composites: Record<string, number>
  shap_drivers: ShapDriver[]
}

export interface ModelMetric {
  name: string
  f1_macro: number
  accuracy: number
  kappa: number
  per_class_f1: Record<RiskLabel, number>
  confusion_matrix: number[][]
}

export interface ModelsResponse {
  best_model_name: string
  shap_model_name: string
  dataset_summary: {
    raw_rows: number
    cleaned_rows: number
    countries: number
    years: number[]
    features_track_a: number
    leakage_quarantined: number
    train_rows: number
    val_rows: number
    test_rows: number
  }
  model_comparison: ModelMetric[]
  global_feature_importance: { feature: string; importance: number }[]
  reg_metrics: { mae: number; rmse: number; r2: number }
  clustering_metrics: {
    k: number
    silhouette: number
    davies_bouldin: number
    pca_explained_variance: number[]
    archetype_names: Record<string, string>
  }
  pca_points: {
    iso_code: string
    country: string
    region: string
    archetype: string
    pred_label: RiskLabel
    risk_score: number
    pca_x: number
    pca_y: number
  }[]
}

export interface ScenarioItem extends PredictionResult {
  name: string
  features: Record<string, number>
}
