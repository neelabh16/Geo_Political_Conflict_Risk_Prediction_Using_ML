import type {
  CountryDossier,
  ModelsResponse,
  OverviewResponse,
  PredictionResult,
  ScenarioItem,
} from './types'

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    throw new Error(`API error ${res.status}: ${await res.text()}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  getOverview: (year = 2023) =>
    fetchJson<OverviewResponse>(`/api/overview?year=${year}`),

  getCountry: (iso: string, year = 2023) =>
    fetchJson<CountryDossier>(`/api/country/${encodeURIComponent(iso)}?year=${year}`),

  predict: (features: Record<string, number>, baseIso?: string, year?: number) =>
    fetchJson<PredictionResult>('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features, base_iso: baseIso, year }),
    }),

  getModels: () => fetchJson<ModelsResponse>('/api/models'),

  getScenarios: () =>
    fetchJson<{ scenarios: ScenarioItem[] }>('/api/scenarios'),
}
