import { useCallback, useRef, useState } from 'react'
import { searchImage, searchImagesBatch, uploadToGallery } from '../api'

export default function SearchPanel({ onResults, onDetections, onStatus }) {
  const [files, setFiles] = useState([])      // File[]
  const [previews, setPreviews] = useState([]) // object URLs
  const [topK, setTopK] = useState(10)
  const [personIndex, setPersonIndex] = useState(null)
  const [detections, setDetections] = useState([])
  const [loading, setLoading] = useState(false)
  const [galleryMsg, setGalleryMsg] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const inputRef = useRef(null)

  const acceptFiles = useCallback((list) => {
    const imgs = Array.from(list || []).filter(f => f.type.startsWith('image/'))
    if (!imgs.length) {
      onStatus?.('Please choose image files.', 'error')
      return
    }
    if (imgs.length > 10) {
      onStatus?.('Maximum 10 images per batch.', 'error')
      imgs.splice(10)
    }
    setFiles(imgs)
    setPreviews(imgs.map(f => URL.createObjectURL(f)))
    setDetections([])
    setPersonIndex(null)
    onStatus?.(`${imgs.length} image(s) ready.`, 'success')
  }, [onStatus])

  const onDrop = (e) => {
    e.preventDefault()
    setDragOver(false)
    acceptFiles(e.dataTransfer.files)
  }

  const clearAll = () => {
    previews.forEach(u => URL.revokeObjectURL(u))
    setFiles([]); setPreviews([]); setDetections([]); setPersonIndex(null)
  }

  const doSearch = async (idx = personIndex) => {
    if (!files.length) return
    setLoading(true)
    onStatus?.(files.length > 1 ? `Searching ${files.length} images…` : 'Searching…', 'info')
    try {
      if (files.length === 1) {
        const data = await searchImage(files[0], topK, idx)
        setDetections(data.detections || [])
        onDetections?.(data.detections || [])
        onResults?.(data)
        if (data.matches?.length) {
          let msg = `Found ${data.num_matches} match(es)`
          if ((data.num_people_detected || 0) > 1) msg += ` — person #${data.person_index_used}`
          if (data.checkpoint_available === false) msg += ' (no trained checkpoint — scores unreliable)'
          onStatus?.(msg, data.checkpoint_available === false ? 'info' : 'success')
        } else {
          onStatus?.(data.message || 'No matches found.', 'info')
        }
      } else {
        const data = await searchImagesBatch(files, topK)
        onResults?.({ batch: true, ...data })
        const ok = data.results.filter(r => r.matches?.length).length
        onStatus?.(`Processed ${data.num_images} images — ${ok} with matches`, 'success')
      }
    } catch (e) {
      onStatus?.(e.message, 'error')
      onResults?.(null)
    } finally {
      setLoading(false)
    }
  }

  const doGalleryUpload = async () => {
    if (!files.length) return
    setGalleryMsg('Uploading…')
    try {
      let added = 0, size = 0
      for (const f of files) {
        const d = await uploadToGallery(f)
        added += d.added || 0
        size = d.gallery_size ?? size
      }
      setGalleryMsg(`Added ${added} embedding(s) — gallery size ${size}`)
    } catch (e) {
      setGalleryMsg(e.message)
    }
  }

  return (
    <div className="space-y-4">
      {/* Drop zone */}
      <div
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        className={`cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition-all duration-200 ${
          dragOver
            ? 'border-brand-400 bg-brand-500/10 scale-[1.01]'
            : 'border-ink-600 bg-ink-800/60 hover:border-brand-500/60 hover:bg-ink-700/60'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          multiple
          className="hidden"
          onChange={(e) => acceptFiles(e.target.files)}
        />
        <div className="text-3xl mb-2">🖼️</div>
        <p className="text-sm text-slate-300">Drag &amp; drop images, or click to browse</p>
        <p className="mt-1 text-xs text-slate-500">Multiple allowed (max 10) · JPEG, PNG, BMP, WebP</p>
      </div>

      {/* Thumbnails */}
      {previews.length > 0 && (
        <div className="animate-fade-up">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs text-slate-400">{files.length} image(s)</span>
            <button onClick={clearAll} className="text-xs text-rose-300 hover:text-rose-200">
              Clear all
            </button>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {previews.map((src, i) => (
              <div key={i} className="relative overflow-hidden rounded-lg border border-ink-600">
                <img src={src} alt={`upload ${i + 1}`} className="h-20 w-full object-cover" />
                <span className="absolute bottom-1 left-1 rounded bg-ink-950/80 px-1.5 py-0.5 text-[10px] text-slate-300">
                  {files[i].name.length > 14 ? files[i].name.slice(0, 12) + '…' : files[i].name}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Person selector (single image only) */}
      {files.length === 1 && detections.length > 1 && (
        <div className="animate-pop rounded-xl border border-ink-600 bg-ink-800/60 p-3">
          <label className="mb-1 block text-xs font-medium text-slate-400">
            {detections.length} people detected — choose one:
          </label>
          <div className="flex flex-wrap gap-2">
            {detections.map((d) => (
              <button
                key={d.index}
                onClick={() => { setPersonIndex(d.index); doSearch(d.index) }}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-all ${
                  personIndex === d.index
                    ? 'bg-brand-500 text-white shadow-lg shadow-brand-500/30'
                    : 'bg-ink-700 text-slate-300 hover:bg-ink-600'
                }`}
              >
                #{d.index} · {(d.confidence * 100).toFixed(0)}%
                {!d.quality_ok && <span className="ml-1 text-amber-400">⚠</span>}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Controls */}
      <div className="flex items-center gap-3">
        <label className="text-xs text-slate-400">Top-K</label>
        <input
          type="number" min="1" max="50" value={topK}
          onChange={(e) => setTopK(Math.max(1, Math.min(50, parseInt(e.target.value) || 10)))}
          className="w-20 rounded-lg border border-ink-600 bg-ink-800 px-3 py-2 text-sm text-white focus:border-brand-400 focus:outline-none"
        />
        <button
          onClick={() => doSearch()}
          disabled={!files.length || loading}
          className="flex-1 rounded-xl bg-gradient-to-r from-brand-500 to-accent-500 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-brand-500/25 transition-all hover:shadow-brand-500/40 hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40 disabled:shadow-none"
        >
          {loading ? (
            <span className="inline-flex items-center gap-2">
              <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />
              Searching…
            </span>
          ) : files.length > 1 ? `Search ${files.length} Images` : 'Search Gallery'}
        </button>
      </div>

      <button
        onClick={doGalleryUpload}
        disabled={!files.length}
        className="w-full rounded-xl border border-ink-600 bg-ink-800/60 px-4 py-2 text-sm text-slate-300 transition-colors hover:border-brand-500/50 hover:text-white disabled:opacity-40"
      >
        + Add detected people to gallery ({files.length || 0} image(s))
      </button>
      {galleryMsg && <p className="text-xs text-slate-400">{galleryMsg}</p>}
    </div>
  )
}
