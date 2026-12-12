import { useEffect, useState } from 'react'
import { getMetrics } from '../api'

export default function MetricsDashboard() {
  const [data, setData] = useState(null)
  const [loaded, setLoaded] = useState(false)

  useEffect(() => {
    getMetrics()
      .then(setData)
      .catch(() => setData({ available: false }))
      .finally(() => setLoaded(true))
  }, [])

  if (!loaded) {
    return (
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <div key={i} className="skeleton h-24" />
        ))}
      </div>
    )
  }

  if (!data || data.available === false || !data.metrics) {
    return (
      <p className="rounded-xl border border-dashed border-ink-600 p-6 text-center text-sm text-slate-500">
        {data?.message || 'No evaluation results yet. Run the evaluation pipeline to populate this dashboard.'}
      </p>
    )
  }

  const m = data.metrics
  const cards = [
    ['Rank-1', m.rank1], ['Rank-5', m.rank5], ['Rank-10', m.rank10], ['mAP', m.mAP],
  ].filter(([, v]) => v !== undefined && v !== null)

  return (
    <div>
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        {cards.map(([label, v], i) => (
          <div
            key={label}
            className="animate-fade-up rounded-xl border border-ink-600 bg-ink-800/70 p-4 text-center"
            style={{ animationDelay: `${i * 60}ms` }}
          >
            <div className="bg-gradient-to-br from-brand-400 to-accent-400 bg-clip-text text-2xl font-bold text-transparent">
              {(v * 100).toFixed(1)}%
            </div>
            <div className="mt-1 text-xs text-slate-400">{label}</div>
          </div>
        ))}
      </div>
      {m.cmc_curve && (
        <p className="mt-3 text-xs text-slate-500">
          CMC: {m.cmc_curve.map((v) => (v * 100).toFixed(0) + '%').join(' · ')}
        </p>
      )}
    </div>
  )
}
