import { useState } from 'react'
import Header from './components/Header.jsx'
import SearchPanel from './components/SearchPanel.jsx'
import MatchGrid from './components/MatchGrid.jsx'
import IdentityPath from './components/IdentityPath.jsx'
import MetricsDashboard from './components/MetricsDashboard.jsx'

function SectionTitle({ children, right }) {
  return (
    <div className="mb-4 flex items-center justify-between">
      <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300">
        <span className="h-4 w-1 rounded-full bg-gradient-to-b from-brand-400 to-accent-500" />
        {children}
      </h2>
      {right}
    </div>
  )
}

export default function App() {
  const [results, setResults] = useState(null)
  const [searching, setSearching] = useState(false)
  const [status, setStatus] = useState({ msg: '', kind: 'info' })
  const [identityId, setIdentityId] = useState(null)

  const handleResults = (data) => {
    setResults(data)
    setSearching(false)
  }

  const handleStatus = (msg, kind = 'info') => {
    setStatus({ msg, kind })
    if (msg === 'Searching…' || msg.startsWith('Searching')) setSearching(true)
  }

  const statusColor = {
    info: 'text-brand-300',
    success: 'text-emerald-300',
    error: 'text-rose-300',
  }[status.kind] || 'text-brand-300'

  return (
    <div className="relative min-h-screen">
      {/* Animated background */}
      <div className="bg-scene" aria-hidden="true">
        <div className="blob blob-1" />
        <div className="blob blob-2" />
        <div className="blob blob-3" />
      </div>

      <Header />

      <main className="relative mx-auto max-w-7xl px-6 py-6">
        <div className="grid gap-6 lg:grid-cols-[380px_1fr]">
          {/* Left: search controls */}
          <section className="glass h-fit rounded-2xl p-5 shadow-2xl shadow-black/30">
            <SectionTitle>Image Search</SectionTitle>
            <SearchPanel
              onResults={handleResults}
              onStatus={handleStatus}
            />
            {status.msg && (
              <p className={`mt-3 animate-fade-in text-sm ${statusColor}`}>
                {status.msg}
              </p>
            )}
          </section>

          {/* Right: matches */}
          <section className="glass rounded-2xl p-5 shadow-2xl shadow-black/30">
            <SectionTitle
              right={results?.num_matches != null && (
                <span className="animate-pop rounded-full bg-brand-500/20 px-3 py-1 text-xs font-semibold text-brand-200 ring-1 ring-brand-400/30">
                  {results.num_matches} result{results.num_matches === 1 ? '' : 's'}
                </span>
              )}
            >
              Matches
            </SectionTitle>
            <MatchGrid
              results={results}
              loading={searching}
              onSelectIdentity={setIdentityId}
            />
            {results?.note && (
              <p className="mt-3 text-[11px] text-slate-500">{results.note}</p>
            )}
          </section>
        </div>

        {/* Identity path */}
        {identityId && (
          <div className="mt-6 animate-fade-up">
            <IdentityPath identityId={identityId} onClose={() => setIdentityId(null)} />
          </div>
        )}

        {/* Metrics */}
        <section className="glass mt-6 rounded-2xl p-5 shadow-2xl shadow-black/30">
          <SectionTitle>Evaluation Metrics</SectionTitle>
          <MetricsDashboard />
        </section>
      </main>

      <footer className="relative border-t border-white/[0.06] py-4 text-center text-xs text-slate-600">
        Cross-camera matches are predictions, not verified identities.
      </footer>
    </div>
  )
}
