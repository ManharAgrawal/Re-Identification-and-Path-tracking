import { useEffect, useState } from 'react'
import { getHealth } from '../api'

export default function Header() {
  const [health, setHealth] = useState(null)

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth({ status: 'offline' }))
    const t = setInterval(() => {
      getHealth().then(setHealth).catch(() => setHealth({ status: 'offline' }))
    }, 30000)
    return () => clearInterval(t)
  }, [])

  const badge = !health
    ? { text: 'checking…', cls: 'bg-slate-500/20 text-slate-300 border-slate-500/40' }
    : health.status === 'healthy'
      ? health.checkpoint_available
        ? { text: 'model loaded', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40' }
        : { text: 'no checkpoint', cls: 'bg-amber-500/15 text-amber-300 border-amber-500/40' }
      : { text: 'offline', cls: 'bg-rose-500/15 text-rose-300 border-rose-500/40' }

  return (
    <header className="sticky top-0 z-20 border-b border-ink-600/60 bg-ink-900/80 backdrop-blur">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-brand-500 to-accent-500 text-lg font-bold text-white shadow-lg shadow-brand-500/20">
            R
          </div>
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-white">
              Person <span className="text-gradient">Re-Identification</span>
            </h1>
            <p className="text-xs text-slate-400">Cross-camera search &amp; path tracking</p>
          </div>
        </div>
        <span className={`rounded-full border px-3 py-1 text-xs font-medium ${badge.cls}`}>
          {badge.text}
        </span>
      </div>
    </header>
  )
}
