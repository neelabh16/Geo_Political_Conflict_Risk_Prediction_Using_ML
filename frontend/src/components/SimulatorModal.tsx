import React, { useEffect, useState } from 'react'
import { Brain, RotateCcw, Sliders, Sparkles, X } from 'lucide-react'
import { api } from '../api'
import { RISK_BADGE_CLASSES, RISK_COLORS } from '../data/isoMap'
import type { CountrySummary, PredictionResult, RiskLabel, ScenarioItem } from '../types'

interface SimulatorModalProps {
  open: boolean
  onClose: () => void
  initialFeatures?: Record<string, number>
  initialCountryName?: string
  initialIso?: string
  countries: CountrySummary[]
  onApplyToGlobe?: (iso: string, riskScore: number, predLabel: RiskLabel) => void
}

interface SliderDef {
  key: string
  label: string
  min: number
  max: number
  step: number
  unit?: string
  group: 'Governance' | 'Economy' | 'Security' | 'Humanitarian'
}

const SLIDERS: SliderDef[] = [
  { key: 'govt_stability_index', label: 'Govt Stability Index', min: 0, max: 10, step: 0.1, group: 'Governance' },
  { key: 'democracy_score', label: 'Democracy Score', min: 0, max: 1, step: 0.01, group: 'Governance' },
  { key: 'corruption_index', label: 'Corruption Index', min: 0, max: 100, step: 1, group: 'Governance' },
  { key: 'coup_attempts_last5yr', label: 'Coup Attempts (5yr)', min: 0, max: 6, step: 1, group: 'Governance' },

  { key: 'gdp_per_capita_usd', label: 'GDP Per Capita', min: 200, max: 95000, step: 200, unit: '$', group: 'Economy' },
  { key: 'unemployment_rate_pct', label: 'Unemployment Rate', min: 1, max: 75, step: 0.5, unit: '%', group: 'Economy' },
  { key: 'poverty_rate_pct', label: 'Poverty Rate', min: 0, max: 85, step: 1, unit: '%', group: 'Economy' },
  { key: 'inflation_rate_pct', label: 'Inflation Rate', min: 0, max: 400, step: 1, unit: '%', group: 'Economy' },

  { key: 'military_expenditure_pct_gdp', label: 'Military Spending', min: 0, max: 15, step: 0.2, unit: '% GDP', group: 'Security' },
  { key: 'border_disputes_count', label: 'Border Disputes', min: 0, max: 10, step: 1, group: 'Security' },
  { key: 'diplomatic_isolation_score', label: 'Diplomatic Isolation', min: 0, max: 10, step: 0.5, group: 'Security' },
  { key: 'prior_conflict_decade_flag', label: 'Prior Conflict (10yr)', min: 0, max: 1, step: 1, group: 'Security' },

  { key: 'food_insecurity_index', label: 'Food Insecurity', min: 0, max: 100, step: 1, group: 'Humanitarian' },
  { key: 'human_development_index', label: 'Human Dev. Index', min: 0.2, max: 0.98, step: 0.01, group: 'Humanitarian' },
]

const DEFAULT_FEATURES: Record<string, number> = {
  govt_stability_index: 5.5,
  democracy_score: 0.52,
  corruption_index: 52,
  coup_attempts_last5yr: 0,
  gdp_per_capita_usd: 6500,
  unemployment_rate_pct: 12,
  poverty_rate_pct: 24,
  inflation_rate_pct: 8,
  military_expenditure_pct_gdp: 2.3,
  border_disputes_count: 1,
  diplomatic_isolation_score: 3,
  prior_conflict_decade_flag: 0,
  food_insecurity_index: 25,
  human_development_index: 0.68,
}

export const SimulatorModal: React.FC<SimulatorModalProps> = ({
  open,
  onClose,
  initialFeatures,
  initialCountryName,
  initialIso,
  countries,
  onApplyToGlobe,
}) => {
  const [features, setFeatures] = useState<Record<string, number>>(DEFAULT_FEATURES)
  const [baseIso, setBaseIso] = useState<string | undefined>(initialIso)
  const [labelName, setLabelName] = useState<string>(initialCountryName || 'Custom Scenario')
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [scenarios, setScenarios] = useState<ScenarioItem[]>([])
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (open) {
      api.getScenarios().then((r) => setScenarios(r.scenarios)).catch(() => {})
    }
  }, [open])

  useEffect(() => {
    if (initialFeatures) {
      setFeatures({ ...DEFAULT_FEATURES, ...initialFeatures })
      setBaseIso(initialIso)
      setLabelName(initialCountryName || 'Custom Scenario')
    }
  }, [initialFeatures, initialIso, initialCountryName])

  useEffect(() => {
    if (!open) return
    const timer = setTimeout(() => {
      setLoading(true)
      api
        .predict(features, baseIso)
        .then((res) => setResult(res))
        .catch(() => {})
        .finally(() => setLoading(false))
    }, 120)
    return () => clearTimeout(timer)
  }, [features, baseIso, open])

  if (!open) return null

  const updateField = (key: string, val: number) => {
    setFeatures((prev) => ({ ...prev, [key]: val }))
  }

  const applyPreset = (sc: ScenarioItem) => {
    setBaseIso(undefined)
    setLabelName(sc.name)
    setFeatures({ ...DEFAULT_FEATURES, ...sc.features })
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-md flex items-center justify-center p-4">
      <div className="glass-panel rounded-2xl w-full max-w-6xl max-h-[90vh] flex flex-col overflow-hidden border border-cyan-500/25">
        {/* Header */}
        <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/50">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-cyan-500/15 border border-cyan-400/30 text-cyan-300">
              <Sliders className="w-5 h-5" />
            </div>
            <div>
              <h2 className="font-display text-lg font-bold text-white">
                What-If Policy & Geopolitical Shock Simulator
              </h2>
              <p className="text-xs text-slate-400">
                Real-time ML inference with dynamic composite reconstruction & SHAP attribution ({labelName})
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Preset Scenarios Bar */}
        <div className="px-6 py-2.5 border-b border-slate-800/80 bg-slate-950/40 flex flex-wrap items-center gap-2 shrink-0">
          <span className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold shrink-0 mr-1">
            Presets:
          </span>
          {scenarios.map((sc) => (
            <button
              key={sc.name}
              onClick={() => applyPreset(sc)}
              className="shrink-0 px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-slate-200 flex items-center gap-2 transition cursor-pointer"
            >
              <span
                className="w-2 h-2 rounded-full"
                style={{ backgroundColor: RISK_COLORS[sc.predicted_label] }}
              />
              {sc.name}
            </button>
          ))}
          <button
            onClick={() => {
              setBaseIso(undefined)
              setLabelName('Custom Baseline')
              setFeatures(DEFAULT_FEATURES)
            }}
            className="shrink-0 ml-auto px-2.5 py-1.5 rounded-lg text-xs text-slate-400 hover:text-white flex items-center gap-1 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left: Sliders */}
          <div className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-2 gap-4">
            {(['Governance', 'Economy', 'Security', 'Humanitarian'] as const).map((group) => (
              <div key={group} className="glass-subtle rounded-xl p-4 space-y-3">
                <div className="text-xs font-display font-semibold uppercase tracking-wider text-cyan-300">
                  {group} Indicators
                </div>
                {SLIDERS.filter((s) => s.group === group).map((s) => {
                  const val = features[s.key] ?? DEFAULT_FEATURES[s.key]
                  return (
                    <div key={s.key}>
                      <div className="flex items-center justify-between text-xs mb-1">
                        <span className="text-slate-300">{s.label}</span>
                        <span className="font-mono-num text-cyan-200 font-semibold">
                          {s.unit === '$' ? `$${val.toLocaleString()}` : `${val}${s.unit ? ` ${s.unit}` : ''}`}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={s.min}
                        max={s.max}
                        step={s.step}
                        value={val}
                        onChange={(e) => updateField(s.key, parseFloat(e.target.value))}
                        className="w-full accent-cyan-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
                      />
                    </div>
                  )
                })}
              </div>
            ))}
          </div>

          {/* Right: Live ML Output & SHAP */}
          <div className="lg:col-span-5 space-y-4">
            <div className="glass-subtle rounded-xl p-5 border border-slate-700/60">
              <div className="flex items-center justify-between">
                <div>
                  <div className="text-[11px] uppercase tracking-wider text-slate-400">
                    Predicted Conflict Risk
                  </div>
                  <div className="flex items-baseline gap-2.5 mt-1">
                    <span
                      className="font-mono-num text-5xl font-bold"
                      style={{
                        color: result ? RISK_COLORS[result.predicted_label] : '#38bdf8',
                      }}
                    >
                      {result ? result.risk_score.toFixed(1) : '--'}
                    </span>
                    <span className="text-xs text-slate-500 font-mono-num">/ 100</span>
                  </div>
                </div>
                {result && (
                  <span
                    className={`px-3 py-1 rounded-full text-xs font-bold border ${
                      RISK_BADGE_CLASSES[result.predicted_label]
                    }`}
                  >
                    {result.predicted_label.toUpperCase()}
                  </span>
                )}
              </div>

              {loading && (
                <div className="mt-2 text-[11px] text-cyan-400 animate-pulse">
                  Running ML ensemble inference...
                </div>
              )}

              {/* Class probabilities */}
              {result && (
                <div className="grid grid-cols-4 gap-2 mt-4">
                  {(['Low', 'Medium', 'High', 'Critical'] as RiskLabel[]).map((tier) => {
                    const p = (result.probabilities[tier] || 0) * 100
                    return (
                      <div key={tier} className="bg-slate-950/60 rounded-lg p-2 border border-slate-800">
                        <div className="text-[10px] text-slate-400">{tier}</div>
                        <div
                          className="font-mono-num text-sm font-bold"
                          style={{ color: RISK_COLORS[tier] }}
                        >
                          {p.toFixed(1)}%
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}

              {/* Apply to 3D Globe button */}
              {result && onApplyToGlobe && (
                <div className="mt-4 pt-4 border-t border-slate-800 flex items-center gap-2">
                  <select
                    value={baseIso || ''}
                    onChange={(e) => setBaseIso(e.target.value || undefined)}
                    className="flex-1 bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-200"
                  >
                    <option value="">Select country to project onto 3D Globe...</option>
                    {countries
                      .slice()
                      .sort((a, b) => a.country.localeCompare(b.country))
                      .map((c) => (
                        <option key={c.iso_code} value={c.iso_code}>
                          {c.country} ({c.iso_code})
                        </option>
                      ))}
                  </select>
                  <button
                    disabled={!baseIso}
                    onClick={() => {
                      if (baseIso && result) {
                        onApplyToGlobe(baseIso, result.risk_score, result.predicted_label)
                        onClose()
                      }
                    }}
                    className="px-3 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:opacity-40 text-slate-950 font-semibold text-xs flex items-center gap-1.5 transition cursor-pointer"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    Project on Globe
                  </button>
                </div>
              )}
            </div>

            {/* Live SHAP Drivers */}
            <div className="glass-subtle rounded-xl p-4">
              <div className="flex items-center gap-2 mb-3">
                <Brain className="w-4 h-4 text-cyan-400" />
                <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Live SHAP Attribution
                </h3>
              </div>
              {result?.shap_drivers && result.shap_drivers.length > 0 ? (
                <div className="space-y-2">
                  {(() => {
                    const maxAbs = Math.max(
                      ...result.shap_drivers.map((d) => Math.abs(d.shap_value)),
                      0.01
                    )
                    return result.shap_drivers.slice(0, 7).map((d) => {
                      const pct = Math.min(100, (Math.abs(d.shap_value) / maxAbs) * 100)
                      const isPos = d.shap_value >= 0
                      return (
                        <div key={d.feature} className="text-xs">
                          <div className="flex items-center justify-between mb-0.5">
                            <span className="text-slate-300 truncate pr-2">{d.label}</span>
                            <span
                              className={`font-mono-num text-[11px] font-semibold ${
                                isPos ? 'text-rose-400' : 'text-emerald-400'
                              }`}
                            >
                              {isPos ? '+' : ''}
                              {d.shap_value.toFixed(3)}
                            </span>
                          </div>
                          <div className="h-1.5 bg-slate-900 rounded-full overflow-hidden">
                            <div
                              className={`h-full rounded-full ${
                                isPos ? 'bg-rose-500/85' : 'bg-emerald-500/85'
                              }`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      )
                    })
                  })()}
                </div>
              ) : (
                <div className="text-xs text-slate-400">Adjust sliders to inspect live SHAP attributions.</div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
