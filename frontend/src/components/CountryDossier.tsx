import React from 'react'
import {
  Activity,
  Brain,
  Flame,
  Sliders,
  TrendingUp,
  X,
} from 'lucide-react'
import { RISK_BADGE_CLASSES, RISK_COLORS } from '../data/isoMap'
import type { CountryDossier as CountryDossierType, RiskLabel } from '../types'

interface CountryDossierProps {
  dossier: CountryDossierType | null
  loading: boolean
  onClose: () => void
  onSimulateCountry: (dossier: CountryDossierType) => void
}

const TIERS: RiskLabel[] = ['Low', 'Medium', 'High', 'Critical']

export const CountryDossier: React.FC<CountryDossierProps> = ({
  dossier,
  loading,
  onClose,
  onSimulateCountry,
}) => {
  if (!dossier && !loading) return null

  return (
    <aside className="fixed right-4 top-20 bottom-20 w-[430px] max-w-[calc(100vw-2rem)] z-30 glass-panel rounded-2xl flex flex-col overflow-hidden">
      {/* Header */}
      <div className="px-5 py-4 border-b border-slate-800/80 flex items-start justify-between gap-3 bg-slate-900/40">
        {loading || !dossier ? (
          <div className="animate-pulse flex-1">
            <div className="h-5 w-40 bg-slate-800 rounded mb-2" />
            <div className="h-3 w-28 bg-slate-800 rounded" />
          </div>
        ) : (
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="font-display text-lg font-bold text-white truncate">
                {dossier.country}
              </h2>
              <span className="font-mono-num text-[11px] px-1.5 py-0.5 rounded bg-slate-800 text-cyan-300 border border-slate-700">
                {dossier.iso_code}
              </span>
              <span
                className={`text-[11px] font-semibold px-2 py-0.5 rounded-full border ${
                  RISK_BADGE_CLASSES[dossier.pred_label]
                }`}
              >
                {dossier.pred_label} Risk
              </span>
            </div>
            <div className="flex items-center gap-2 mt-1 text-xs text-slate-400">
              <span>{dossier.region}</span>
              <span>•</span>
              <span className="font-mono-num">{dossier.year}</span>
              <span>•</span>
              <span className="text-cyan-300/90">{dossier.archetype}</span>
            </div>
          </div>
        )}
        <button
          onClick={onClose}
          className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800/80 transition"
          title="Close dossier"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto p-5 space-y-5">
        {loading || !dossier ? (
          <div className="space-y-4 animate-pulse">
            <div className="h-28 bg-slate-800/60 rounded-xl" />
            <div className="h-44 bg-slate-800/60 rounded-xl" />
            <div className="h-36 bg-slate-800/60 rounded-xl" />
          </div>
        ) : (
          <>
            {/* Risk Score & Probabilities */}
            <div className="glass-subtle rounded-xl p-4">
              <div className="flex items-center justify-between gap-4">
                <div>
                  <div className="text-[11px] uppercase tracking-wider text-slate-400 font-medium">
                    Exponential Risk Score
                  </div>
                  <div className="flex items-baseline gap-2 mt-1">
                    <span
                      className="font-mono-num text-4xl font-bold"
                      style={{ color: RISK_COLORS[dossier.pred_label] }}
                    >
                      {dossier.risk_score.toFixed(1)}
                    </span>
                    <span className="text-xs text-slate-500 font-mono-num">/ 100</span>
                  </div>
                  <div className="text-[11px] text-slate-400 mt-1">
                    Ground truth:{' '}
                    <span className="text-slate-200 font-medium">{dossier.actual_label}</span>
                  </div>
                </div>

                <button
                  onClick={() => onSimulateCountry(dossier)}
                  className="flex items-center gap-1.5 px-3 py-2 rounded-xl bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-400/35 text-cyan-200 text-xs font-medium transition cursor-pointer"
                >
                  <Sliders className="w-3.5 h-3.5" />
                  What-If Sim
                </button>
              </div>

              {/* 4-Class Probabilities */}
              <div className="grid grid-cols-4 gap-2 mt-4">
                {TIERS.map((tier) => {
                  const p = (dossier.probabilities[tier] || 0) * 100
                  return (
                    <div key={tier} className="bg-slate-950/50 rounded-lg p-2 border border-slate-800/80">
                      <div className="flex items-center justify-between text-[10px] text-slate-400">
                        <span>{tier}</span>
                      </div>
                      <div
                        className="font-mono-num text-sm font-bold mt-0.5"
                        style={{ color: RISK_COLORS[tier] }}
                      >
                        {p.toFixed(1)}%
                      </div>
                      <div className="h-1 bg-slate-800 rounded-full mt-1 overflow-hidden">
                        <div
                          className="h-full rounded-full"
                          style={{ width: `${p}%`, backgroundColor: RISK_COLORS[tier] }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>

            {/* SHAP Feature Attribution */}
            <div className="glass-subtle rounded-xl p-4">
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <Brain className="w-4 h-4 text-cyan-400" />
                  <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-slate-200">
                    SHAP Risk Attribution
                  </h3>
                </div>
                <span className="text-[10px] text-slate-400">Model Drivers</span>
              </div>

              {dossier.shap_drivers.length === 0 ? (
                <div className="text-xs text-slate-400">SHAP attribution unavailable.</div>
              ) : (
                <div className="space-y-2">
                  {(() => {
                    const maxAbs = Math.max(
                      ...dossier.shap_drivers.map((d) => Math.abs(d.shap_value)),
                      0.01
                    )
                    return dossier.shap_drivers.slice(0, 8).map((d) => {
                      const pct = Math.min(100, (Math.abs(d.shap_value) / maxAbs) * 100)
                      const isPos = d.shap_value >= 0
                      return (
                        <div key={d.feature} className="text-xs">
                          <div className="flex items-center justify-between mb-0.5">
                            <span className="text-slate-300 truncate pr-2" title={d.label}>
                              {d.label}
                            </span>
                            <span
                              className={`font-mono-num text-[11px] font-semibold ${
                                isPos ? 'text-rose-400' : 'text-emerald-400'
                              }`}
                            >
                              {isPos ? '+' : ''}
                              {d.shap_value.toFixed(3)}
                            </span>
                          </div>
                          <div className="h-1.5 bg-slate-900 rounded-full overflow-hidden flex">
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
              )}
            </div>

            {/* Historical Trajectory (2000–2023) */}
            <div className="glass-subtle rounded-xl p-4">
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <TrendingUp className="w-4 h-4 text-amber-400" />
                  <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-slate-200">
                    2000–2023 Risk Trajectory
                  </h3>
                </div>
                <span className="font-mono-num text-[10px] text-slate-400">
                  {dossier.history.length} yrs
                </span>
              </div>

              {dossier.history.length > 1 && (
                <div className="w-full">
                  <svg viewBox="0 0 360 110" className="w-full h-28 overflow-visible">
                    {/* Horizontal grid lines */}
                    {[0, 25, 50, 75, 100].map((v) => {
                      const y = 95 - (v / 100) * 80
                      return (
                        <g key={v}>
                          <line
                            x1={26}
                            y1={y}
                            x2={352}
                            y2={y}
                            stroke="rgba(148,163,184,0.12)"
                            strokeDasharray="2 3"
                          />
                          <text
                            x={20}
                            y={y + 3}
                            textAnchor="end"
                            className="fill-slate-500 text-[8px] font-mono-num"
                          >
                            {v}
                          </text>
                        </g>
                      )
                    })}

                    {/* Area + Line */}
                    {(() => {
                      const pts = dossier.history.map((h, i) => {
                        const x =
                          26 + (i / Math.max(1, dossier.history.length - 1)) * 326
                        const y = 95 - (h.risk_score / 100) * 80
                        return { x, y, ...h }
                      })
                      const linePath = pts
                        .map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
                        .join(' ')
                      const areaPath = `${linePath} L ${pts[pts.length - 1].x.toFixed(
                        1
                      )} 95 L ${pts[0].x.toFixed(1)} 95 Z`
                      const activePt = pts.find((p) => p.year === dossier.year)

                      return (
                        <>
                          <defs>
                            <linearGradient id="riskAreaGrad" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.35" />
                              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0.0" />
                            </linearGradient>
                          </defs>
                          <path d={areaPath} fill="url(#riskAreaGrad)" />
                          <path
                            d={linePath}
                            fill="none"
                            stroke="#38bdf8"
                            strokeWidth="2"
                            strokeLinejoin="round"
                          />
                          {activePt && (
                            <circle
                              cx={activePt.x}
                              cy={activePt.y}
                              r={4.5}
                              fill={RISK_COLORS[dossier.pred_label]}
                              stroke="#fff"
                              strokeWidth="1.5"
                            />
                          )}
                          <text x={26} y={108} className="fill-slate-500 text-[8px] font-mono-num">
                            {dossier.history[0].year}
                          </text>
                          <text
                            x={352}
                            y={108}
                            textAnchor="end"
                            className="fill-slate-500 text-[8px] font-mono-num"
                          >
                            {dossier.history[dossier.history.length - 1].year}
                          </text>
                        </>
                      )
                    })()}
                  </svg>
                </div>
              )}
            </div>

            {/* Composite Structural Indices */}
            <div className="glass-subtle rounded-xl p-4">
              <div className="flex items-center gap-2 mb-3">
                <Activity className="w-4 h-4 text-purple-400" />
                <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Structural Composite Indices
                </h3>
              </div>
              <div className="grid grid-cols-2 gap-2.5 text-xs">
                {[
                  {
                    label: 'Political Instability',
                    val: dossier.composites.political_instability_score,
                    max: 10,
                  },
                  {
                    label: 'Economic Stress',
                    val: dossier.composites.economic_stress_index,
                    max: 1,
                  },
                  {
                    label: 'State Fragility',
                    val: dossier.composites.fragility_composite,
                    max: 1,
                  },
                  {
                    label: 'Military Posture',
                    val: dossier.composites.military_posture_score,
                    max: 1,
                  },
                  {
                    label: 'Humanitarian Stress',
                    val: dossier.composites.humanitarian_stress_index,
                    max: 1,
                  },
                  {
                    label: 'Recurrence Risk',
                    val: dossier.composites.recurrence_risk,
                    max: 1,
                  },
                ].map((item) => {
                  const pct = Math.min(100, (item.val / item.max) * 100)
                  return (
                    <div
                      key={item.label}
                      className="bg-slate-950/50 rounded-lg p-2.5 border border-slate-800/80"
                    >
                      <div className="text-[11px] text-slate-400 truncate">{item.label}</div>
                      <div className="font-mono-num text-sm font-bold text-slate-100 mt-0.5">
                        {item.val.toFixed(2)}
                      </div>
                      <div className="h-1 bg-slate-800 rounded-full mt-1.5 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-rose-500"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>

            {/* Track B: Conflict Intensity & Disputes */}
            <div className="glass-subtle rounded-xl p-4">
              <div className="flex items-center gap-2 mb-3">
                <Flame className="w-4 h-4 text-rose-400" />
                <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Track B & Security Telemetry
                </h3>
              </div>
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="flex items-center justify-between bg-slate-950/50 px-3 py-2 rounded-lg border border-slate-800/70">
                  <span className="text-slate-400">Intensity</span>
                  <span className="font-mono-num font-semibold text-rose-300">
                    {dossier.track_b.conflict_intensity_score}
                  </span>
                </div>
                <div className="flex items-center justify-between bg-slate-950/50 px-3 py-2 rounded-lg border border-slate-800/70">
                  <span className="text-slate-400">Border Disputes</span>
                  <span className="font-mono-num font-semibold text-amber-300">
                    {dossier.indicators.border_disputes_count}
                  </span>
                </div>
                <div className="flex items-center justify-between bg-slate-950/50 px-3 py-2 rounded-lg border border-slate-800/70">
                  <span className="text-slate-400">Internal Events</span>
                  <span className="font-mono-num font-semibold text-slate-200">
                    {dossier.track_b.internal_conflict_events_yr}
                  </span>
                </div>
                <div className="flex items-center justify-between bg-slate-950/50 px-3 py-2 rounded-lg border border-slate-800/70">
                  <span className="text-slate-400">Nuclear State</span>
                  <span className="font-mono-num font-semibold text-cyan-300">
                    {Number(dossier.indicators.nuclear_capability) > 0 ? 'YES' : 'NO'}
                  </span>
                </div>
                <div className="flex items-center justify-between bg-slate-950/50 px-3 py-2 rounded-lg border border-slate-800/70">
                  <span className="text-slate-400">GDP / Capita</span>
                  <span className="font-mono-num font-semibold text-slate-200">
                    ${Number(dossier.indicators.gdp_per_capita_usd).toLocaleString()}
                  </span>
                </div>
                <div className="flex items-center justify-between bg-slate-950/50 px-3 py-2 rounded-lg border border-slate-800/70">
                  <span className="text-slate-400">Regime</span>
                  <span className="font-semibold text-slate-200 truncate max-w-[90px]">
                    {dossier.indicators.regime_type}
                  </span>
                </div>
              </div>
            </div>
          </>
        )}
      </div>
    </aside>
  )
}
