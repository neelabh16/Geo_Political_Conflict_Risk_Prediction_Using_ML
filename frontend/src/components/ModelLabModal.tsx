import React, { useEffect, useState } from 'react'
import { Award, BarChart3, Cpu, Flame, Layers, ShieldCheck, X } from 'lucide-react'
import { api } from '../api'
import { RISK_COLORS } from '../data/isoMap'
import type { ModelsResponse } from '../types'

interface ModelLabModalProps {
  open: boolean
  onClose: () => void
  onSelectCountry: (iso: string) => void
}

const ARCH_COLORS: Record<string, string> = {
  'Stable Democracies': '#10b981',
  'Emerging / Stressed': '#38bdf8',
  'Fragile / Volatile': '#f59e0b',
  'Acute Crisis Zones': '#ef4444',
}

export const ModelLabModal: React.FC<ModelLabModalProps> = ({
  open,
  onClose,
  onSelectCountry,
}) => {
  const [data, setData] = useState<ModelsResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [hoveredPca, setHoveredPca] = useState<ModelsResponse['pca_points'][0] | null>(null)

  useEffect(() => {
    if (open && !data) {
      setLoading(true)
      api
        .getModels()
        .then(setData)
        .finally(() => setLoading(false))
    }
  }, [open, data])

  if (!open) return null

  const bestModel = data?.model_comparison[0]

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-md flex items-center justify-center p-4">
      <div className="glass-panel rounded-2xl w-full max-w-6xl max-h-[90vh] flex flex-col overflow-hidden border border-cyan-500/25">
        {/* Header */}
        <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/50">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-purple-500/15 border border-purple-400/30 text-purple-300">
              <Cpu className="w-5 h-5" />
            </div>
            <div>
              <h2 className="font-display text-lg font-bold text-white">
                ML Architecture, Leakage Firewall & Model Telemetry
              </h2>
              <p className="text-xs text-slate-400">
                Temporal Split (2000–2017 Train → 2017–2021 Val → 2021–2023 Test) • Zero Future Leakage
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

        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {loading || !data ? (
            <div className="h-64 flex items-center justify-center text-slate-400 text-sm animate-pulse">
              Loading ML pipeline telemetry...
            </div>
          ) : (
            <>
              {/* Top Pipeline KPIs */}
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <div className="glass-subtle rounded-xl p-4">
                  <div className="flex items-center gap-2 text-xs text-slate-400">
                    <Award className="w-4 h-4 text-emerald-400" />
                    Best Classifier
                  </div>
                  <div className="font-display text-base font-bold text-white mt-1">
                    {data.best_model_name}
                  </div>
                  <div className="font-mono-num text-xs text-emerald-400 mt-0.5">
                    F1-Macro {(bestModel?.f1_macro ?? 0).toFixed(4)} • Acc{' '}
                    {((bestModel?.accuracy ?? 0) * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="glass-subtle rounded-xl p-4">
                  <div className="flex items-center gap-2 text-xs text-slate-400">
                    <ShieldCheck className="w-4 h-4 text-cyan-400" />
                    Leakage Firewall
                  </div>
                  <div className="font-mono-num text-base font-bold text-white mt-1">
                    {data.dataset_summary.features_track_a} Track A Features
                  </div>
                  <div className="text-xs text-cyan-300 mt-0.5">
                    {data.dataset_summary.leakage_quarantined} concurrent/consequence cols quarantined
                  </div>
                </div>

                <div className="glass-subtle rounded-xl p-4">
                  <div className="flex items-center gap-2 text-xs text-slate-400">
                    <Flame className="w-4 h-4 text-rose-400" />
                    Track B Regression
                  </div>
                  <div className="font-mono-num text-base font-bold text-white mt-1">
                    R² = {data.reg_metrics.r2.toFixed(4)}
                  </div>
                  <div className="font-mono-num text-xs text-slate-400 mt-0.5">
                    MAE {data.reg_metrics.mae} • RMSE {data.reg_metrics.rmse}
                  </div>
                </div>

                <div className="glass-subtle rounded-xl p-4">
                  <div className="flex items-center gap-2 text-xs text-slate-400">
                    <Layers className="w-4 h-4 text-amber-400" />
                    K-Means + PCA (k={data.clustering_metrics.k})
                  </div>
                  <div className="font-mono-num text-base font-bold text-white mt-1">
                    Silhouette {data.clustering_metrics.silhouette.toFixed(3)}
                  </div>
                  <div className="font-mono-num text-xs text-slate-400 mt-0.5">
                    DBI {data.clustering_metrics.davies_bouldin.toFixed(3)} •{' '}
                    {data.dataset_summary.countries} countries
                  </div>
                </div>
              </div>

              {/* Model Comparison Table & Confusion Matrix */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                <div className="lg:col-span-7 glass-subtle rounded-xl p-4 overflow-x-auto">
                  <div className="flex items-center gap-2 mb-3">
                    <BarChart3 className="w-4 h-4 text-cyan-400" />
                    <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-slate-200">
                      Test Set Model Leaderboard (2021–2023 Out-of-Time)
                    </h3>
                  </div>
                  <table className="w-full text-xs text-left">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="py-2 pr-3">Model</th>
                        <th className="py-2 px-2 text-right">F1 Macro</th>
                        <th className="py-2 px-2 text-right">Accuracy</th>
                        <th className="py-2 px-2 text-right">Cohen κ</th>
                        <th className="py-2 px-2 text-right">Crit F1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.model_comparison.map((m, idx) => (
                        <tr
                          key={m.name}
                          className={`border-b border-slate-800/60 ${
                            idx === 0 ? 'bg-cyan-500/10 text-white' : 'text-slate-300'
                          }`}
                        >
                          <td className="py-2 pr-3 font-medium flex items-center gap-2">
                            {idx === 0 && (
                              <span className="w-1.5 h-1.5 rounded-full bg-cyan-400" />
                            )}
                            {m.name}
                          </td>
                          <td className="py-2 px-2 text-right font-mono-num font-semibold text-cyan-300">
                            {m.f1_macro.toFixed(4)}
                          </td>
                          <td className="py-2 px-2 text-right font-mono-num">
                            {(m.accuracy * 100).toFixed(2)}%
                          </td>
                          <td className="py-2 px-2 text-right font-mono-num">
                            {m.kappa.toFixed(4)}
                          </td>
                          <td className="py-2 px-2 text-right font-mono-num text-rose-300">
                            {m.per_class_f1.Critical.toFixed(3)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Confusion Matrix */}
                {bestModel && (
                  <div className="lg:col-span-5 glass-subtle rounded-xl p-4">
                    <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-slate-200 mb-3">
                      Confusion Matrix — {bestModel.name}
                    </h3>
                    <div className="grid grid-cols-5 gap-1.5 text-center text-[11px]">
                      <div />
                      {['Low', 'Med', 'High', 'Crit'].map((l) => (
                        <div key={l} className="text-slate-400 font-semibold py-1">
                          Pred {l}
                        </div>
                      ))}
                      {(['Low', 'Medium', 'High', 'Critical'] as const).map((rowLbl, rIdx) => (
                        <React.Fragment key={rowLbl}>
                          <div className="text-slate-400 font-semibold flex items-center justify-end pr-2">
                            {rowLbl}
                          </div>
                          {bestModel.confusion_matrix[rIdx].map((val, cIdx) => {
                            const rowSum = bestModel.confusion_matrix[rIdx].reduce((a, b) => a + b, 0) || 1
                            const ratio = val / rowSum
                            const isDiag = rIdx === cIdx
                            return (
                              <div
                                key={cIdx}
                                className="rounded-lg py-2.5 font-mono-num font-bold border border-slate-800/70"
                                style={{
                                  backgroundColor: isDiag
                                    ? `rgba(34, 211, 238, ${0.15 + ratio * 0.55})`
                                    : val > 0
                                      ? `rgba(244, 63, 94, ${0.08 + ratio * 0.45})`
                                      : 'rgba(15, 23, 42, 0.5)',
                                  color: isDiag ? '#e0f2fe' : val > 0 ? '#fecdd3' : '#475569',
                                }}
                              >
                                {val}
                              </div>
                            )
                          })}
                        </React.Fragment>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Feature Importance + PCA Scatter */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                <div className="lg:col-span-6 glass-subtle rounded-xl p-4">
                  <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-slate-200 mb-3">
                    Top Structural Predictors of Conflict ({data.shap_model_name})
                  </h3>
                  <div className="space-y-2">
                    {(() => {
                      const maxImp = Math.max(
                        ...data.global_feature_importance.map((f) => f.importance),
                        0.001
                      )
                      return data.global_feature_importance.slice(0, 12).map((f) => (
                        <div key={f.feature} className="text-xs">
                          <div className="flex justify-between mb-0.5">
                            <span className="text-slate-300 truncate pr-2">
                              {f.feature.replace(/_/g, ' ')}
                            </span>
                            <span className="font-mono-num text-cyan-300">
                              {(f.importance * 100).toFixed(2)}%
                            </span>
                          </div>
                          <div className="h-1.5 bg-slate-900 rounded-full overflow-hidden">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-purple-500"
                              style={{ width: `${(f.importance / maxImp) * 100}%` }}
                            />
                          </div>
                        </div>
                      ))
                    })()}
                  </div>
                </div>

                {/* PCA 2D Scatter */}
                <div className="lg:col-span-6 glass-subtle rounded-xl p-4 flex flex-col">
                  <div className="flex items-center justify-between mb-2">
                    <h3 className="font-display text-xs font-semibold uppercase tracking-wider text-slate-200">
                      Geopolitical Archetypes (PCA 2D Projection)
                    </h3>
                    {hoveredPca && (
                      <span className="text-xs text-cyan-300 font-medium">
                        {hoveredPca.country} • {hoveredPca.archetype} ({hoveredPca.risk_score})
                      </span>
                    )}
                  </div>

                  <div className="flex flex-wrap gap-3 mb-2 text-[11px]">
                    {Object.entries(ARCH_COLORS).map(([name, col]) => (
                      <span key={name} className="flex items-center gap-1.5 text-slate-300">
                        <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: col }} />
                        {name}
                      </span>
                    ))}
                  </div>

                  <div className="flex-1 min-h-[240px] bg-slate-950/60 rounded-xl border border-slate-800/70 p-2">
                    <svg viewBox="-4.5 -3.5 9 7" className="w-full h-full">
                      <line x1="-4.5" y1="0" x2="4.5" y2="0" stroke="rgba(148,163,184,0.15)" strokeWidth="0.03" />
                      <line x1="0" y1="-3.5" x2="0" y2="3.5" stroke="rgba(148,163,184,0.15)" strokeWidth="0.03" />
                      {data.pca_points.map((pt) => (
                        <circle
                          key={pt.iso_code}
                          cx={Math.max(-4.2, Math.min(4.2, pt.pca_x))}
                          cy={Math.max(-3.2, Math.min(3.2, -pt.pca_y))}
                          r={hoveredPca?.iso_code === pt.iso_code ? 0.16 : 0.095}
                          fill={ARCH_COLORS[pt.archetype] || '#94a3b8'}
                          fillOpacity={0.85}
                          stroke={RISK_COLORS[pt.pred_label]}
                          strokeWidth={0.025}
                          className="cursor-pointer transition-all"
                          onMouseEnter={() => setHoveredPca(pt)}
                          onMouseLeave={() => setHoveredPca(null)}
                          onClick={() => {
                            onSelectCountry(pt.iso_code)
                            onClose()
                          }}
                        />
                      ))}
                    </svg>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
