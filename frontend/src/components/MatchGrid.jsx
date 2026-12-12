function simClass(s) {
  if (s >= 0.6) return 'sim-high'
  if (s >= 0.4) return 'sim-mid'
  return 'sim-low'
}

function MatchCard({ m, rank, onSelectIdentity, delay }) {
  return (
    <button
      onClick={() => onSelectIdentity?.(m.gallery_id)}
      className="group glow-card animate-fade-up overflow-hidden rounded-xl border border-white/[0.08] bg-ink-800/80 text-left backdrop-blur transition-all duration-200 hover:-translate-y-1 hover:border-brand-400/60"
      style={{ animationDelay: `${delay}ms` }}
      title={`Gallery ID ${m.gallery_id} — click to view identity path`}
    >
      <div className="relative h-36 w-full overflow-hidden bg-black/50">
        {m.image_url ? (
          <img
            src={m.image_url}
            alt={`match ${m.gallery_id}`}
            loading="lazy"
            className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-110"
            onError={(e) => { e.currentTarget.style.display = 'none' }}
          />
        ) : (
          <div className="flex h-full items-center justify-center text-xs text-slate-600">no image</div>
        )}
        {/* Rank badge */}
        <span className="absolute left-2 top-2 rounded-md bg-ink-950/70 px-1.5 py-0.5 text-[10px] font-bold text-slate-300 backdrop-blur">
          #{rank}
        </span>
        <span className={`absolute right-2 top-2 rounded-full bg-ink-950/80 px-2 py-0.5 text-[11px] font-bold backdrop-blur ${simClass(m.similarity)}`}>
          {(m.similarity * 100).toFixed(1)}%
        </span>
        {/* Hover overlay */}
        <div className="absolute inset-0 flex items-end bg-gradient-to-t from-ink-950/80 via-transparent to-transparent p-2 opacity-0 transition-opacity duration-200 group-hover:opacity-100">
          <span className="text-[10px] font-medium text-brand-300">View identity path →</span>
        </div>
      </div>
      <div className="p-2.5">
        <div className="truncate text-xs text-slate-400">
          {m.metadata?.filename || `gallery #${m.gallery_id}`}
        </div>
        <div className="mt-1.5 flex items-center justify-between">
          <span className="rounded-full bg-brand-500/15 px-2 py-0.5 text-[10px] font-medium text-brand-300 ring-1 ring-brand-400/20">
            ID {m.gallery_id}
          </span>
          {m.metadata?.quality && (
            <span className="text-[10px] uppercase tracking-wide text-slate-500">{m.metadata.quality}</span>
          )}
        </div>
      </div>
    </button>
  )
}

function Group({ title, sub, matches, onSelectIdentity, offset = 0 }) {
  return (
    <div className="mb-6">
      <div className="mb-3 flex items-baseline gap-2">
        <h3 className="truncate text-sm font-medium text-slate-200">{title}</h3>
        {sub && <span className="text-xs text-slate-500">{sub}</span>}
      </div>
      {matches.length ? (
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4">
          {matches.map((m, i) => (
            <MatchCard key={`${title}-${m.gallery_id}-${i}`} m={m} rank={i + 1}
              onSelectIdentity={onSelectIdentity} delay={offset + i * 40} />
          ))}
        </div>
      ) : (
        <p className="rounded-xl border border-dashed border-white/[0.08] p-4 text-xs text-slate-500">
          No matches for this image.
        </p>
      )}
    </div>
  )
}

export default function MatchGrid({ results, loading, onSelectIdentity }) {
  if (loading) {
    return (
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4">
        {Array.from({ length: 8 }).map((_, i) => (
          <div key={i} className="skeleton h-56" />
        ))}
      </div>
    )
  }

  if (!results) {
    return (
      <div className="flex h-48 items-center justify-center rounded-2xl border border-dashed border-white/[0.08] text-sm text-slate-500">
        Upload image(s) and run a search to see matches.
      </div>
    )
  }

  // Batch response: one group per uploaded image
  if (results.batch) {
    return (
      <div>
        {(results.results || []).map((r, gi) => (
          <Group
            key={gi}
            title={r.filename || `image ${gi + 1}`}
            sub={r.error ? `error: ${r.error}` : `${r.num_matches ?? (r.matches || []).length} match(es)`}
            matches={r.matches || []}
            onSelectIdentity={onSelectIdentity}
            offset={gi * 80}
          />
        ))}
      </div>
    )
  }

  const matches = results.matches || []
  if (!matches.length) {
    return (
      <div className="flex h-48 items-center justify-center rounded-2xl border border-dashed border-white/[0.08] text-sm text-slate-500">
        {results.message || 'No matches found.'}
      </div>
    )
  }

  return (
    <Group
      title="Search results"
      sub={results.num_people_detected > 1 ? `${results.num_people_detected} people — used #${results.person_index_used}` : undefined}
      matches={matches}
      onSelectIdentity={onSelectIdentity}
    />
  )
}
