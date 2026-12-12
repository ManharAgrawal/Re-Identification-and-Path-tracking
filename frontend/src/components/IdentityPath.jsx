import { useEffect, useState } from 'react'
import { getIdentityPath } from '../api'

function fmtTime(ts) {
  if (ts === null || ts === undefined) return '—'
  return new Date(ts * 1000).toLocaleTimeString()
}

function fmtDur(s) {
  if (s === null || s === undefined) return '—'
  if (s < 60) return `${s.toFixed(1)}s`
  return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`
}

export default function IdentityPath({ identityId, onClose }) {
  const [path, setPath] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    setLoading(true)
    setError(null)
    getIdentityPath(identityId)
      .then(setPath)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [identityId])

  return (
    <div className="animate-fade-up rounded-2xl border border-ink-600 bg-ink-800/70 p-5">
      <div className="mb-4 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-white">
          Identity Path {identityId ? `#${identityId}` : ''}
        </h3>
        <button
          onClick={onClose}
          className="rounded-lg border border-ink-600 px-3 py-1 text-xs text-slate-400 transition-colors hover:border-brand-400 hover:text-white"
        >
          Close
        </button>
      </div>

      {loading && (
        <div className="space-y-3">
          <div className="skeleton h-16" />
          <div className="skeleton h-24" />
        </div>
      )}

      {error && <p className="text-sm text-rose-300">{error}</p>}

      {path && !loading && (
        <div className="space-y-4">
          <p className="text-xs text-slate-400">
            {path.tracklets?.length ?? 0} tracklet(s) across{' '}
            {new Set((path.tracklets || []).map((t) => t.camera_id ?? 'gallery')).size} camera(s)
            {path.confidence != null && ` · confidence ${(path.confidence * 100).toFixed(1)}%`}
          </p>
          {path.note && <p className="text-xs text-amber-300/90">{path.note}</p>}

          {/* Chronological tracklets */}
          <div className="flex flex-wrap gap-3">
            {(path.tracklets || []).map((t, i) => (
              <div
                key={i}
                className="w-40 animate-fade-up rounded-xl border border-ink-600 bg-ink-900/70 p-3"
                style={{ animationDelay: `${i * 60}ms` }}
              >
                <div className="text-xs font-semibold text-brand-300">
                  Cam {t.camera_id ?? 'gallery'} · track {t.track_id}
                </div>
                <div className="mt-1 text-[11px] text-slate-400">
                  {t.first_timestamp != null
                    ? `${fmtTime(t.first_timestamp)} → ${fmtTime(t.last_timestamp)}`
                    : `idx ${t.dataset_index_first ?? '?'} → ${t.dataset_index_last ?? '?'}`}
                </div>
                <div className="text-[11px] text-slate-500">
                  {t.first_timestamp != null
                    ? fmtDur((t.last_timestamp ?? 0) - (t.first_timestamp ?? 0))
                    : `${t.num_crops ?? 0} image(s)`}
                </div>
                {t.image_url && (
                  <img
                    src={t.image_url}
                    alt=""
                    className="mt-2 h-20 w-full rounded-lg object-cover"
                    onError={(e) => { e.currentTarget.style.display = 'none' }}
                  />
                )}
              </div>
            ))}
          </div>

          {/* Transitions */}
          {(path.transitions || []).length > 0 && (
            <div>
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
                Camera transitions
              </h4>
              <div className="space-y-1">
                {path.transitions.map((tr, i) => (
                  <div
                    key={i}
                    className="flex items-center gap-3 rounded-lg bg-ink-900/60 px-3 py-2 text-xs"
                  >
                    <span className="font-medium text-slate-200">Cam {tr.from_camera}</span>
                    <span className="text-brand-400">→</span>
                    <span className="font-medium text-slate-200">Cam {tr.to_camera}</span>
                    <span className="ml-auto text-slate-500">
                      {tr.duration_seconds != null
                        ? `gap ${fmtDur(tr.duration_seconds)}`
                        : `idx gap ${tr.index_gap ?? '—'}`}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Camera layout diagram (server-rendered SVG) */}
          {path.camera_layout_svg && (
            <div
              className="overflow-x-auto rounded-xl border border-ink-600 [&_svg]:max-w-full"
              dangerouslySetInnerHTML={{ __html: path.camera_layout_svg }}
            />
          )}
        </div>
      )}
    </div>
  )
}
