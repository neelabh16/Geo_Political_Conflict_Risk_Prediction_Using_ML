import { useEffect, useMemo, useState } from 'react'
import {
  ChevronLeft,
  ChevronRight,
  Cpu,
  Globe2,
  Pause,
  Play,
  Rocket,
  RotateCw,
  Search,
  Sliders,
  Zap,
} from 'lucide-react'
import { api } from './api'
import { CountryDossier } from './components/CountryDossier'
import { Globe3D } from './components/Globe3D'
import { ModelLabModal } from './components/ModelLabModal'
import { SimulatorModal } from './components/SimulatorModal'
import { RISK_BADGE_CLASSES, RISK_COLORS } from './data/isoMap'
import type {
  CountryDossier as CountryDossierType,
  OverviewResponse,
  RiskLabel,
} from './types'

export function App() {
  const [year, setYear] = useState<number>(2023)
  const [overview, setOverview] = useState<OverviewResponse | null>(null)
  const [loadingOverview, setLoadingOverview] = useState<boolean>(true)
  const [selectedIso, setSelectedIso] = useState<string | null>(null)
  const [dossier, setDossier] = useState<CountryDossierType | null>(null)
  const [loadingDossier, setLoadingDossier] = useState<boolean>(false)

  const [showMissiles, setShowMissiles] = useState<boolean>(true)
  const [autoRotate, setAutoRotate] = useState<boolean>(true)
  const [salvoTrigger, setSalvoTrigger] = useState<number>(0)
  const [selectedArcId, setSelectedArcId] = useState<string | null>(null)
  const [isPlayingYears, setIsPlayingYears] = useState<boolean>(false)

  const [searchQuery, setSearchQuery] = useState<string>('')
  const [tierFilter, setTierFilter] = useState<RiskLabel | 'ALL'>('ALL')
  const [leftOpen, setLeftOpen] = useState<boolean>(true)
  const [leftTab, setLeftTab] = useState<'flashpoints' | 'corridors' | 'regions'>('flashpoints')

  const [simOpen, setSimOpen] = useState<boolean>(false)
  const [simInit, setSimInit] = useState<{
    features?: Record<string, number>
    name?: string
    iso?: string
  }>({})
  const [labOpen, setLabOpen] = useState<boolean>(false)
  const [simOverride, setSimOverride] = useState<{
    iso: string
    risk_score: number
    pred_label: RiskLabel
  } | null>(null)

  // Fetch overview whenever year changes
  useEffect(() => {
    let cancelled = false
    setLoadingOverview(true)
    api
      .getOverview(year)
      .then((res) => {
        if (!cancelled) setOverview(res)
      })
      .catch((err) => console.error(err))
      .finally(() => {
        if (!cancelled) setLoadingOverview(false)
      })
    return () => {
      cancelled = true
    }
  }, [year])

  // Fetch dossier whenever selectedIso or year changes
  useEffect(() => {
    if (!selectedIso) {
      setDossier(null)
      return
    }
    let cancelled = false
    setLoadingDossier(true)
    api
      .getCountry(selectedIso, year)
      .then((res) => {
        if (!cancelled) setDossier(res)
      })
      .catch((err) => console.error(err))
      .finally(() => {
        if (!cancelled) setLoadingDossier(false)
      })
    return () => {
      cancelled = true
    }
  }, [selectedIso, year])

  // Timeline playback
  useEffect(() => {
    if (!isPlayingYears || !overview?.available_years?.length) return
    const years = overview.available_years
    const timer = setInterval(() => {
      setYear((prev) => {
        const idx = years.indexOf(prev)
        return years[(idx + 1) % years.length]
      })
    }, 1500)
    return () => clearInterval(timer)
  }, [isPlayingYears, overview?.available_years])

  const filteredCountries = useMemo(() => {
    if (!overview) return []
    return overview.countries
      .filter((c) => {
        if (tierFilter !== 'ALL' && c.pred_label !== tierFilter) return false
        if (searchQuery.trim()) {
          const q = searchQuery.toLowerCase()
          return (
            c.country.toLowerCase().includes(q) ||
            c.iso_code.toLowerCase().includes(q) ||
            c.region.toLowerCase().includes(q)
          )
        }
        return true
      })
      .sort((a, b) => b.risk_score - a.risk_score)
  }, [overview, tierFilter, searchQuery])

  const handleSimulateFromDossier = (d: CountryDossierType) => {
    const numericFeats: Record<string, number> = {}
    for (const [k, v] of Object.entries(d.indicators)) {
      if (typeof v === 'number') numericFeats[k] = v
    }
    setSimInit({ features: numericFeats, name: d.country, iso: d.iso_code })
    setSimOpen(true)
  }

  return (
    <div className="relative w-screen h-screen overflow-hidden bg-[#050811] text-slate-100">
      {/* 3D WebGL Globe Canvas */}
      <div className="absolute inset-0 z-0">
        <Globe3D
          countries={overview?.countries || []}
          threatArcs={overview?.threat_arcs || []}
          selectedIso={selectedIso}
          selectedArcId={selectedArcId}
          onSelectCountry={(iso) => {
            setSelectedArcId(null)
            setSelectedIso(iso)
            setAutoRotate(false)
          }}
          showMissiles={showMissiles}
          autoRotate={autoRotate}
          salvoTrigger={salvoTrigger}
          simulatedRiskOverride={simOverride}
        />
      </div>

      {/* Top Strategic Header */}
      <header className="fixed top-3 left-4 right-4 z-30 flex items-center justify-between gap-2 pointer-events-none">
        {/* Brand + Live KPIs */}
        <div className="glass-panel rounded-2xl px-3.5 py-2 flex items-center gap-3 pointer-events-auto shrink-0">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/25">
              <Globe2 className="w-4.5 h-4.5 text-slate-950" />
            </div>
            <div>
              <div className="font-display font-bold text-sm tracking-wide text-white flex items-center gap-2">
                AEGIS
                <span className="text-[10px] font-mono-num px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
                  ML v2.0
                </span>
              </div>
              <div className="text-[10px] text-slate-400">
                Geopolitical Conflict Risk Intelligence
              </div>
            </div>
          </div>

          {overview && (
            <div className="hidden xl:flex items-center gap-4 pl-4 border-l border-slate-800 text-xs">
              <div>
                <div className="text-[10px] text-slate-400">Global Avg Risk</div>
                <div className="font-mono-num font-bold text-cyan-300">
                  {overview.kpis.global_avg_risk.toFixed(1)}{' '}
                  <span className="text-slate-500 font-normal">/ 100</span>
                </div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400">Critical States</div>
                <div className="font-mono-num font-bold text-rose-400">
                  {overview.kpis.tier_counts.Critical}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400">Active Threat Arcs</div>
                <div className="font-mono-num font-bold text-amber-300">
                  {overview.kpis.active_threat_arcs}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Controls & Action Bar */}
        <div className="glass-panel rounded-2xl px-2.5 py-2 flex items-center gap-1.5 pointer-events-auto shrink-0">
          {/* Quick Search */}
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search country / ISO..."
              className="bg-slate-900/80 border border-slate-700/70 rounded-xl pl-8 pr-2.5 py-1.5 text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-cyan-400/60 w-36 xl:w-44"
            />
          </div>

          <button
            onClick={() => setShowMissiles((v) => !v)}
            className={`px-3 py-1.5 rounded-xl text-xs font-medium flex items-center gap-1.5 border transition cursor-pointer ${
              showMissiles
                ? 'bg-rose-500/20 text-rose-200 border-rose-500/45'
                : 'bg-slate-900/70 text-slate-400 border-slate-700/70 hover:text-white'
            }`}
            title="Toggle ballistic missile threat arcs"
          >
            <Rocket className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Missiles</span>
          </button>

          <button
            onClick={() => {
              setShowMissiles(true)
              setSalvoTrigger((n) => n + 1)
            }}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-gradient-to-r from-rose-600 to-orange-500 hover:from-rose-500 hover:to-orange-400 text-white shadow-lg shadow-rose-500/25 flex items-center gap-1.5 transition cursor-pointer"
            title="Simulate ballistic escalation salvo"
          >
            <Zap className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Simulate Escalation</span>
          </button>

          <button
            onClick={() => setAutoRotate((v) => !v)}
            className={`p-1.5 rounded-xl border transition cursor-pointer ${
              autoRotate
                ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                : 'bg-slate-900/70 text-slate-400 border-slate-700/70 hover:text-white'
            }`}
            title="Toggle globe auto-rotation"
          >
            <RotateCw className="w-4 h-4" />
          </button>

          <button
            onClick={() => {
              setSimInit({})
              setSimOpen(true)
            }}
            className="px-3 py-1.5 rounded-xl text-xs font-medium bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 border border-cyan-400/35 flex items-center gap-1.5 transition cursor-pointer"
          >
            <Sliders className="w-3.5 h-3.5" />
            What-If Sim
          </button>

          <button
            onClick={() => setLabOpen(true)}
            className="px-3 py-1.5 rounded-xl text-xs font-medium bg-purple-500/15 hover:bg-purple-500/25 text-purple-200 border border-purple-400/35 flex items-center gap-1.5 transition cursor-pointer"
          >
            <Cpu className="w-3.5 h-3.5" />
            ML Lab
          </button>
        </div>
      </header>

      {/* Left Collapsible Intelligence Feed */}
      <aside
        className={`fixed left-4 top-20 bottom-20 z-20 transition-all duration-300 flex items-start ${
          leftOpen ? 'w-[340px]' : 'w-10'
        }`}
      >
        {leftOpen ? (
          <div className="glass-panel rounded-2xl w-full h-full flex flex-col overflow-hidden">
            {/* Tier Filter Chips */}
            <div className="p-3 border-b border-slate-800/80 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="font-display text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Global Watchlist ({filteredCountries.length})
                </span>
                <button
                  onClick={() => setLeftOpen(false)}
                  className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
                  title="Collapse panel"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
              </div>

              <div className="grid grid-cols-5 gap-1 text-[10px]">
                {(['ALL', 'Critical', 'High', 'Medium', 'Low'] as const).map((tier) => {
                  const active = tierFilter === tier
                  const count =
                    tier === 'ALL'
                      ? overview?.kpis.total_countries ?? 0
                      : overview?.kpis.tier_counts[tier] ?? 0
                  return (
                    <button
                      key={tier}
                      onClick={() => setTierFilter(tier)}
                      className={`py-1 px-1 rounded-lg font-medium border transition cursor-pointer ${
                        active
                          ? 'bg-cyan-500/20 border-cyan-400/50 text-white'
                          : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      <div>{tier === 'ALL' ? 'All' : tier.slice(0, 4)}</div>
                      <div
                        className="font-mono-num font-bold"
                        style={{
                          color: tier === 'ALL' ? '#94a3b8' : RISK_COLORS[tier],
                        }}
                      >
                        {count}
                      </div>
                    </button>
                  )
                })}
              </div>

              {/* Sub-tabs */}
              <div className="flex gap-1 bg-slate-950/60 p-1 rounded-xl border border-slate-800/80 text-[11px]">
                {[
                  { id: 'flashpoints', label: 'Flashpoints' },
                  { id: 'corridors', label: 'Missile Arcs' },
                  { id: 'regions', label: 'Regions' },
                ].map((t) => (
                  <button
                    key={t.id}
                    onClick={() => setLeftTab(t.id as typeof leftTab)}
                    className={`flex-1 py-1 rounded-lg font-medium transition cursor-pointer ${
                      leftTab === t.id
                        ? 'bg-slate-800 text-cyan-300 shadow-sm'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Feed Content */}
            <div className="flex-1 overflow-y-auto p-3 space-y-2">
              {loadingOverview && !overview ? (
                <div className="text-xs text-slate-400 p-4 text-center animate-pulse">
                  Loading global intelligence...
                </div>
              ) : leftTab === 'flashpoints' ? (
                filteredCountries.map((c) => {
                  const isSel = c.iso_code === selectedIso
                  return (
                    <button
                      key={c.iso_code}
                      onClick={() => {
                        setSelectedIso(c.iso_code)
                        setAutoRotate(false)
                      }}
                      className={`w-full text-left p-2.5 rounded-xl border transition cursor-pointer ${
                        isSel
                          ? 'bg-cyan-500/15 border-cyan-400/50'
                          : 'bg-slate-900/50 hover:bg-slate-800/70 border-slate-800/70'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="min-w-0">
                          <div className="font-medium text-xs text-white truncate">
                            {c.country}
                          </div>
                          <div className="text-[10px] text-slate-400 truncate">
                            {c.region} • {c.archetype}
                          </div>
                        </div>
                        <div className="text-right shrink-0">
                          <div
                            className="font-mono-num text-sm font-bold"
                            style={{ color: RISK_COLORS[c.pred_label] }}
                          >
                            {c.risk_score.toFixed(1)}
                          </div>
                          <div className="text-[9px] font-mono-num text-slate-400">
                            {c.risk_delta > 0 ? `+${c.risk_delta}` : c.risk_delta} YoY
                          </div>
                        </div>
                      </div>
                    </button>
                  )
                })
              ) : leftTab === 'corridors' ? (
                (overview?.threat_arcs || []).map((arc) => {
                  const isArcSel = selectedArcId === arc.id
                  return (
                    <button
                      key={arc.id}
                      onClick={() => {
                        setSelectedIso(null)
                        setSelectedArcId(isArcSel ? null : arc.id)
                        setAutoRotate(false)
                        setShowMissiles(true)
                      }}
                      className={`w-full text-left p-3 rounded-xl border transition cursor-pointer ${
                        isArcSel
                          ? 'bg-cyan-500/15 border-cyan-400/55'
                          : 'bg-slate-900/55 hover:bg-slate-800/75 border-slate-800/80'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono-num text-xs font-bold text-white">
                          {arc.source_iso} → {arc.target_iso}
                        </span>
                        <span
                          className={`text-[10px] px-2 py-0.5 rounded-full font-semibold border ${
                            arc.severity === 'Critical'
                              ? RISK_BADGE_CLASSES.Critical
                              : arc.severity === 'High'
                                ? RISK_BADGE_CLASSES.High
                                : RISK_BADGE_CLASSES.Medium
                          }`}
                        >
                          {arc.severity}
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-300 mt-1">{arc.corridor}</div>
                      <div className="flex items-center justify-between mt-1.5 text-[10px] text-slate-400 font-mono-num">
                        <span>Max Risk: {arc.max_risk}</span>
                        <span>Disputes: {arc.dispute_intensity}</span>
                        {arc.nuclear_involved && (
                          <span className="text-amber-300 font-semibold">☢ NUC</span>
                        )}
                      </div>
                    </button>
                  )
                })
              ) : (
                (overview?.regional_summary || []).map((r) => (
                  <div
                    key={r.region}
                    className="p-2.5 rounded-xl bg-slate-900/50 border border-slate-800/70"
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-200 truncate pr-2">
                        {r.region}
                      </span>
                      <span className="font-mono-num font-bold text-cyan-300">
                        {r.avg_risk.toFixed(1)}
                      </span>
                    </div>
                    <div className="h-1.5 bg-slate-800 rounded-full mt-1.5 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-emerald-400 via-amber-400 to-rose-500"
                        style={{ width: `${Math.min(100, r.avg_risk)}%` }}
                      />
                    </div>
                    <div className="flex justify-between text-[10px] text-slate-400 mt-1 font-mono-num">
                      <span>{r.countries} states</span>
                      <span>
                        Crit: {r.critical_count} • High: {r.high_count}
                      </span>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        ) : (
          <button
            onClick={() => setLeftOpen(true)}
            className="glass-panel p-2.5 rounded-xl text-slate-300 hover:text-white cursor-pointer"
            title="Expand watchlist"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        )}
      </aside>

      {/* Active Corridor / Salvo HUD Pill */}
      {(selectedArcId || salvoTrigger > 0) && showMissiles && (
        <div className="fixed top-20 left-1/2 -translate-x-1/2 z-20 glass-panel rounded-full px-4 py-1.5 flex items-center gap-3 text-xs border border-rose-500/35 pointer-events-auto">
          <span className="w-2 h-2 rounded-full bg-rose-500 animate-ping" />
          {selectedArcId ? (
            (() => {
              const arc = overview?.threat_arcs.find((a) => a.id === selectedArcId)
              return arc ? (
                <span className="text-slate-200 font-medium">
                  Focused Trajectory:{' '}
                  <span className="font-mono-num text-cyan-300 font-bold">
                    {arc.source_iso} → {arc.target_iso}
                  </span>{' '}
                  • {arc.corridor}
                </span>
              ) : null
            })()
          ) : (
            <span className="text-rose-200 font-medium">
              Escalation Salvo Active • Ballistic Vectors Engaged
            </span>
          )}
          <button
            onClick={() => {
              setSelectedArcId(null)
              setSalvoTrigger(0)
            }}
            className="text-slate-400 hover:text-white text-[11px] underline cursor-pointer"
          >
            Reset
          </button>
        </div>
      )}

      {/* Right Country Intelligence Dossier */}
      <CountryDossier
        dossier={dossier}
        loading={loadingDossier}
        onClose={() => setSelectedIso(null)}
        onSimulateCountry={handleSimulateFromDossier}
      />

      {/* Bottom Temporal Scrubber & Legend */}
      <footer className="fixed bottom-3 left-4 right-4 z-30 flex items-center justify-between gap-4 pointer-events-none">
        {/* Legend */}
        <div className="hidden md:flex glass-panel rounded-2xl px-4 py-2 items-center gap-3 text-[11px] pointer-events-auto">
          <span className="text-slate-400 font-medium">Risk Tier:</span>
          {(['Low', 'Medium', 'High', 'Critical'] as RiskLabel[]).map((tier) => (
            <span key={tier} className="flex items-center gap-1.5 text-slate-200">
              <span
                className="w-2.5 h-2.5 rounded-full"
                style={{ backgroundColor: RISK_COLORS[tier] }}
              />
              {tier}
            </span>
          ))}
        </div>

        {/* Year Scrubber */}
        <div className="glass-panel rounded-2xl px-4 py-2 flex items-center gap-3 pointer-events-auto mx-auto md:mx-0 flex-1 max-w-xl">
          <button
            onClick={() => setIsPlayingYears((v) => !v)}
            className="p-1.5 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-300 border border-cyan-500/35 transition cursor-pointer"
            title={isPlayingYears ? 'Pause timeline' : 'Play 2000–2023 timeline'}
          >
            {isPlayingYears ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          </button>
          <span className="font-mono-num text-xs font-bold text-cyan-300 w-10">
            {year}
          </span>
          <input
            type="range"
            min={2000}
            max={2023}
            step={1}
            value={year}
            onChange={(e) => {
              setIsPlayingYears(false)
              setYear(parseInt(e.target.value, 10))
            }}
            className="flex-1 accent-cyan-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
          />
          <span className="font-mono-num text-[10px] text-slate-400 hidden sm:inline">
            2000–2023
          </span>
        </div>

        {/* Simulated Override Banner if active */}
        {simOverride && (
          <div className="glass-panel rounded-2xl px-3.5 py-2 flex items-center gap-2 text-xs border border-cyan-400/40 pointer-events-auto">
            <span className="text-cyan-300 font-medium">
              Sim Active: {simOverride.iso} → {simOverride.risk_score} ({simOverride.pred_label})
            </span>
            <button
              onClick={() => setSimOverride(null)}
              className="text-slate-400 hover:text-white text-[11px] underline cursor-pointer"
            >
              Clear
            </button>
          </div>
        )}
      </footer>

      {/* Modals */}
      <SimulatorModal
        open={simOpen}
        onClose={() => setSimOpen(false)}
        initialFeatures={simInit.features}
        initialCountryName={simInit.name}
        initialIso={simInit.iso}
        countries={overview?.countries || []}
        onApplyToGlobe={(iso, risk_score, pred_label) => {
          setSimOverride({ iso, risk_score, pred_label })
          setSelectedIso(iso)
          if (pred_label === 'Critical' || pred_label === 'High') {
            setShowMissiles(true)
            setSalvoTrigger((n) => n + 1)
          }
        }}
      />

      <ModelLabModal
        open={labOpen}
        onClose={() => setLabOpen(false)}
        onSelectCountry={(iso) => {
          setSelectedIso(iso)
          setAutoRotate(false)
        }}
      />
    </div>
  )
}

export default App
