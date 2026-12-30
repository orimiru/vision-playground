import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from 'react'
import { createPortal } from 'react-dom'
import { downloadBlob, ResetButton, Stat } from '@/components/Controls'
import { ErrorState, LoadingState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import { fetchBinary, fetchJson } from '@/lib/assets'
import { ManifestError, type Manifest } from '@/lib/manifest'
import type { DemoProps } from '@/types/demo'
import {
  buildMarkdown,
  bytesToBase64,
  currentNoteIndex,
  currentStepIndex,
  formatClock,
  formatDuration,
  manualFilename,
  resolveText,
  seekTimeForStep,
  seriesPoints,
  timeAtFraction,
  timelineLayout,
  type ManualDoc,
  type StepText,
} from './logic'
import './print.css'
import { notesFileSchema, signalFileSchema, stepsFileSchema, type Lang, type NotesFile, type SignalFile, type Step, type StepsFile } from './types'

interface Loaded {
  doc: StepsFile
  signal: SignalFile
  notes: NotesFile
}

type Edits = Record<Lang, Record<number, StepText>>
const NO_EDITS: Edits = { ja: {}, en: {} }

function assetUrl(manifest: Manifest, assetBase: string, key: string): string {
  const entry = manifest.assets[key]
  if (!entry) throw new ManifestError(`manifest lacks asset '${key}'`)
  return assetBase + entry.path
}

/** Fraction (0–1) of an element's width at which a click happened; null for keyboard activation. */
function clickFraction(e: MouseEvent<HTMLElement | SVGElement>): number | null {
  if (e.detail === 0) return null
  const r = e.currentTarget.getBoundingClientRect()
  return r.width > 0 ? (e.clientX - r.left) / r.width : null
}

function SignalChart({ signal, duration, time, onSeek, ui }: { signal: SignalFile; duration: number; time: number; onSeek: (t: number) => void; ui: (k: string) => string }) {
  const W = 600
  const H = 120
  const maxChange = Math.max(...signal.change, signal.threshold) * 1.08
  const maxMotion = Math.max(...signal.motion) / 0.55
  const x = (t: number) => (Math.min(Math.max(t, 0), duration) / duration) * W
  const yThr = H - (signal.threshold / maxChange) * H
  return (
    <div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={ui('signalLabel')}
        className="h-32 w-full cursor-pointer touch-manipulation rounded-lg bg-ink"
        data-testid="vm-signal"
        onClick={(e) => {
          const f = clickFraction(e)
          if (f !== null) onSeek(timeAtFraction(f, duration))
        }}
      >
        {signal.motion.length > 0 && maxMotion > 0 && (
          <polyline points={seriesPoints(signal.motion, signal.dt, duration, maxMotion, W, H)} fill="none" stroke="var(--color-faint)" strokeWidth="1" vectorEffect="non-scaling-stroke" />
        )}
        <line x1="0" x2={W} y1={yThr} y2={yThr} stroke="var(--color-warn)" strokeWidth="1" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
        {signal.boundaries.map((b) => (
          <line
            key={b.time}
            x1={x(b.time)}
            x2={x(b.time)}
            y1="0"
            y2={H}
            stroke="var(--color-danger)"
            strokeWidth="1.5"
            strokeDasharray={b.forced ? '2 4' : undefined}
            vectorEffect="non-scaling-stroke"
            data-testid="vm-boundary"
          />
        ))}
        <polyline points={seriesPoints(signal.change, signal.dt, duration, maxChange, W, H)} fill="none" stroke="var(--color-accent)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
        <line x1={x(time)} x2={x(time)} y1="0" y2={H} stroke="var(--color-text)" strokeWidth="2" vectorEffect="non-scaling-stroke" data-testid="vm-signal-playhead" />
      </svg>
      <div className="mt-1 flex justify-between font-mono text-xs text-faint">
        <span>0:00</span>
        <span>{formatClock(duration)}</span>
      </div>
      <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
        <li className="flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 bg-accent" />
          {ui('signalChange')}
        </li>
        <li className="flex items-center gap-1.5">
          <span className="inline-block h-px w-4 bg-faint" />
          {ui('signalMotion')}
        </li>
        <li className="flex items-center gap-1.5">
          <span className="inline-block w-4 border-t border-dashed border-warn" />
          {ui('signalThreshold')}
        </li>
        <li className="flex items-center gap-1.5">
          <span className="inline-block h-3 w-0.5 bg-danger" />
          {ui('signalBoundary')}
        </li>
        {signal.boundaries.some((b) => b.forced) && (
          <li className="flex items-center gap-1.5">
            <span className="inline-block h-3 border-l-2 border-dotted border-danger" />
            {ui('signalForced')}
          </li>
        )}
      </ul>
    </div>
  )
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('video-manual')
  const lang: Lang = ui.lang === 'ja' ? 'ja' : 'en'
  const [data, setData] = useState<Loaded | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [time, setTime] = useState(0)
  const [edits, setEdits] = useState<Edits>(NO_EDITS)
  const [editing, setEditing] = useState<number | null>(null)
  const [exportError, setExportError] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)
  const listRef = useRef<HTMLOListElement>(null)
  const pendingSeek = useRef<number | null>(null)

  useEffect(() => {
    if (!manifest) return
    const ac = new AbortController()
    ;(async () => {
      const [rawSteps, rawSignal, rawNotes] = await Promise.all([
        fetchJson(assetUrl(manifest, assetBase, 'steps'), ac.signal),
        fetchJson(assetUrl(manifest, assetBase, 'signal'), ac.signal),
        fetchJson(assetUrl(manifest, assetBase, 'notes'), ac.signal),
      ])
      const doc = stepsFileSchema.parse(rawSteps)
      for (const s of doc.steps) assetUrl(manifest, assetBase, s.keyframe)
      assetUrl(manifest, assetBase, 'video')
      setData({ doc, signal: signalFileSchema.parse(rawSignal), notes: notesFileSchema.parse(rawNotes) })
    })().catch((e: unknown) => {
      if (!ac.signal.aborted) setError(e instanceof Error ? e.message : String(e))
    })
    return () => ac.abort()
  }, [manifest, assetBase, attempt])

  // Follow the playback position: every animation frame while playing (timeupdate alone
  // fires only ~4×/s), and on the media events otherwise.
  useEffect(() => {
    const v = videoRef.current
    if (!v || !data) return
    let raf = 0
    const sync = () => setTime((prev) => (Math.abs(prev - v.currentTime) > 0.02 ? v.currentTime : prev))
    const tick = () => {
      sync()
      if (!v.paused && !v.ended) raf = requestAnimationFrame(tick)
    }
    const onPlay = () => {
      cancelAnimationFrame(raf)
      raf = requestAnimationFrame(tick)
    }
    const onMeta = () => {
      if (pendingSeek.current !== null) {
        v.currentTime = pendingSeek.current
        pendingSeek.current = null
      }
    }
    const events = ['timeupdate', 'seeked', 'pause', 'ended'] as const
    v.addEventListener('play', onPlay)
    v.addEventListener('loadedmetadata', onMeta)
    for (const e of events) v.addEventListener(e, sync)
    return () => {
      cancelAnimationFrame(raf)
      v.removeEventListener('play', onPlay)
      v.removeEventListener('loadedmetadata', onMeta)
      for (const e of events) v.removeEventListener(e, sync)
    }
  }, [data])

  const seek = useCallback((t: number) => {
    setTime(t)
    const v = videoRef.current
    if (!v) return
    if (v.readyState >= 1) v.currentTime = t
    else {
      // Metadata not there yet (e.g. iPhone data saver ignores preload): remember and load.
      pendingSeek.current = t
      if (v.networkState === v.NETWORK_EMPTY || v.networkState === v.NETWORK_IDLE) v.load()
    }
  }, [])

  const steps = data?.doc.steps
  const current = steps ? currentStepIndex(steps, time) : -1

  // Keep the current step visible inside the list when the list scrolls on its own (desktop).
  useEffect(() => {
    const list = listRef.current
    if (!list || current < 0 || list.scrollHeight <= list.clientHeight + 4) return
    const item = list.children[current] as HTMLElement | undefined
    if (!item) return
    const top = item.offsetTop - list.offsetTop
    if (top < list.scrollTop || top + item.offsetHeight > list.scrollTop + list.clientHeight) {
      list.scrollTo({ top: Math.max(0, top - 8), behavior: 'smooth' })
    }
  }, [current])

  const texts = useMemo(() => (steps ? steps.map((s) => resolveText(s, lang, edits[lang][s.index])) : []), [steps, lang, edits])
  const layout = useMemo(() => (data ? timelineLayout(data.doc.steps, data.doc.duration) : []), [data])

  if (!manifest) return null
  if (error) return <ErrorState detail={error} onRetry={() => {
          setError(null)
          setAttempt((n) => n + 1)
        }} />
  if (!data || !steps) return <LoadingState />

  const { doc, signal, notes } = data
  const currentNote = currentNoteIndex(notes.notes, time)
  const quality = doc.review ? ui('quality', { right: doc.review.right, total: steps.length, partly: doc.review.partly, wrong: doc.review.wrong }) : ui('qualityNone')
  const keyframeUrl = (s: Step) => assetUrl(manifest, assetBase, s.keyframe)
  const sourceLine = `${manifest.source.description} — ${manifest.source.license}${manifest.source.url ? ` — ${manifest.source.url}` : ''}`
  const anyEdited = texts.some((t) => t.edited)
  const longest = Math.max(...steps.map((s) => s.end - s.start))

  const setEdit = (step: Step, patch: Partial<StepText>) =>
    setEdits((prev) => {
      const base = prev[lang][step.index] ?? { title: step.title[lang], instruction: step.instruction[lang], check: step.check[lang] }
      return { ...prev, [lang]: { ...prev[lang], [step.index]: { ...base, ...patch } } }
    })
  const restore = (step: Step) =>
    setEdits((prev) => {
      const rest = { ...prev[lang] }
      delete rest[step.index]
      return { ...prev, [lang]: rest }
    })
  const reset = () => {
    setEdits(NO_EDITS)
    setEditing(null)
    setExportError(false)
  }

  const manual = (images: (string | undefined)[]): ManualDoc => ({
    title: doc.task[lang],
    lang,
    duration: doc.duration,
    source: sourceLine,
    steps: steps.map((s, i) => ({ index: s.index, start: s.start, end: s.end, ...texts[i]!, tools: s.tools[lang], image: images[i] })),
    labels: {
      step: ui('stepWord'),
      time: ui('manualTime'),
      edited: ui('edited'),
      aiNotice: ui('manualNotice'),
      source: ui('manualSource'),
      totalTime: ui('totalTime'),
      tools: ui('tools'),
      check: ui('check'),
      quality,
    },
  })

  const exportMarkdown = async () => {
    setExportError(false)
    try {
      const images = await Promise.all(steps.map(async (s) => `data:image/webp;base64,${bytesToBase64(new Uint8Array(await fetchBinary(keyframeUrl(s))))}`))
      downloadBlob(new Blob([buildMarkdown(manual(images))], { type: 'text/markdown;charset=utf-8' }), manualFilename(manifest.sampleId, lang))
    } catch {
      setExportError(true)
    }
  }

  const printDoc = manual(steps.map(keyframeUrl))

  return (
    <div className="flex flex-col gap-4" data-testid="vm-root" data-current-step={current + 1}>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_24rem]">
        {/* On phones the column dissolves (display: contents) so the video can stay pinned while the step list scrolls. */}
        <div className="contents lg:flex lg:min-w-0 lg:flex-col lg:gap-3">
          <div className="stage sticky top-14 z-20 lg:static">
            <video
              ref={videoRef}
              src={assetUrl(manifest, assetBase, 'video')}
              poster={keyframeUrl(steps[0]!)}
              controls
              playsInline
              muted
              preload="metadata"
              aria-label={ui('videoLabel')}
              className="block max-h-[42dvh] w-full bg-black lg:max-h-[60dvh]"
              style={{ aspectRatio: `${manifest.conventions.imageWidth ?? 16} / ${manifest.conventions.imageHeight ?? 9}` }}
              data-testid="vm-video"
            />
          </div>

          <div>
            <div className="relative flex h-11 w-full overflow-hidden rounded-lg border border-line-strong" role="group" aria-label={ui('timeline')} data-testid="vm-timeline">
              {steps.map((s, i) => (
                <button
                  key={s.index}
                  type="button"
                  aria-label={ui('stepN', { n: s.index })}
                  aria-current={i === current ? 'step' : undefined}
                  onClick={(e) => {
                    const f = clickFraction(e)
                    seek(f === null ? seekTimeForStep(s) : Math.min(Math.max(s.start + f * (s.end - s.start), seekTimeForStep(s)), s.end - 0.05))
                  }}
                  style={{ width: `${layout[i]!.width}%` }}
                  className={`h-full min-w-0 shrink-0 border-r border-ink font-mono text-xs last:border-r-0 ${
                    i === current ? 'bg-accent text-ink' : i % 2 ? 'bg-raised text-muted' : 'bg-line text-muted'
                  }`}
                  data-testid={`vm-seg-${s.index}`}
                >
                  {s.index}
                </button>
              ))}
              <span
                aria-hidden="true"
                className="pointer-events-none absolute inset-y-0 w-0.5 bg-text"
                style={{ left: `${Math.min(100, (time / doc.duration) * 100)}%` }}
                data-testid="vm-playhead"
              />
            </div>
            <div className="mt-1 flex justify-between font-mono text-xs text-faint">
              <span data-testid="vm-clock">{formatClock(time)}</span>
              <span>{formatClock(doc.duration)}</span>
            </div>
          </div>

          <p className="text-xs text-faint">
            {ui('credit')}:{' '}
            {manifest.source.url ? (
              <a href={manifest.source.url} target="_blank" rel="noreferrer" className="underline">
                {manifest.source.author ?? manifest.source.description}
              </a>
            ) : (
              (manifest.source.author ?? manifest.source.description)
            )}{' '}
            — {manifest.source.license}
          </p>
        </div>

        <div className="flex min-w-0 flex-col gap-3">
          <div className="card flex flex-col gap-3 p-4">
            <div>
              <p className="text-xs text-faint">{ui('taskTitle')}</p>
              <p className="text-lg font-semibold leading-snug" data-testid="vm-task">
                {doc.task[lang]}
              </p>
            </div>
            <div className="flex items-end justify-between gap-4">
              <div className="flex gap-6">
                <Stat label={ui('stepsCount')} value={<span data-testid="vm-count">{steps.length}</span>} />
                <Stat label={ui('totalTime')} value={formatDuration(doc.duration, lang)} />
              </div>
              <ResetButton onClick={reset} disabled={!anyEdited && editing === null} />
            </div>
          </div>
          <div className="card flex flex-col gap-2 p-4 text-sm leading-relaxed" data-testid="vm-evidence">
            <p className="font-medium" data-testid="vm-inputs">
              {ui('inputsNote')}
            </p>
            <p className="text-muted" data-testid="vm-quality">
              {quality}
            </p>
            <p className="text-xs text-warn" data-testid="vm-ai-note">
              {ui('aiNote')}
            </p>
          </div>

          <ol ref={listRef} className="flex flex-col gap-2 lg:max-h-[70dvh] lg:overflow-y-auto lg:pr-1" aria-label={ui('steps')} data-testid="vm-steps">
            {steps.map((s, i) => {
              const text = texts[i]!
              const active = i === current
              const isEditing = editing === s.index
              return (
                <li key={s.index} className={`card shrink-0 overflow-hidden transition-colors ${active ? 'border-accent' : ''}`} aria-current={active ? 'step' : undefined} data-testid={`vm-step-${s.index}`}>
                  <button type="button" onClick={() => seek(seekTimeForStep(s))} className="flex min-h-11 w-full items-start gap-3 p-3 text-left" data-testid={`vm-step-go-${s.index}`}>
                    <img src={keyframeUrl(s)} alt="" loading="lazy" className="h-14 w-24 shrink-0 rounded-md object-cover" />
                    <span className="min-w-0 flex-1">
                      <span className="flex flex-wrap items-center gap-x-2 font-mono text-xs text-faint">
                        <span className={active ? 'text-accent' : ''}>{String(s.index).padStart(2, '0')}</span>
                        <span>
                          {formatClock(s.start)}–{formatClock(s.end)}
                        </span>
                        {active && <span className="text-accent">● {ui('nowPlaying')}</span>}
                      </span>
                      <span className="mt-0.5 block font-medium leading-snug text-text" data-testid={`vm-title-${s.index}`}>
                        {text.title}
                      </span>
                      <span className="mt-0.5 block text-sm leading-relaxed text-muted" data-testid={`vm-instruction-${s.index}`}>
                        {text.instruction}
                      </span>
                      {text.check && (
                        <span className="mt-1 block text-sm leading-relaxed text-muted" data-testid={`vm-check-${s.index}`}>
                          <span className="text-faint">✓ {ui('check')}: </span>
                          {text.check}
                        </span>
                      )}
                      {s.tools[lang].length > 0 && (
                        <span className="mt-1.5 flex flex-wrap gap-1" data-testid={`vm-tools-${s.index}`}>
                          {s.tools[lang].map((tool) => (
                            <span key={tool} className="rounded-full border border-line-strong px-2 py-0.5 text-xs text-muted">
                              {tool}
                            </span>
                          ))}
                        </span>
                      )}
                    </span>
                  </button>
                  <div className="flex flex-wrap items-center gap-2 px-3 pb-3">
                    {text.edited && (
                      <span className="rounded-full border border-positive/50 px-2 py-0.5 text-xs text-positive" data-testid={`vm-edited-${s.index}`}>
                        ✎ {ui('edited')}
                      </span>
                    )}
                    {!text.edited && s.review && s.review !== 'right' && (
                      <span className="rounded-full border border-warn/50 px-2 py-0.5 text-xs text-warn" data-testid={`vm-review-${s.index}`}>
                        {ui(s.review === 'wrong' ? 'reviewWrong' : 'reviewPartly')}
                      </span>
                    )}
                    <span className="flex-1" />
                    {text.edited && (
                      <button type="button" className="btn" onClick={() => restore(s)} data-testid={`vm-restore-${s.index}`}>
                        {ui('restore')}
                      </button>
                    )}
                    <button type="button" className="btn" aria-pressed={isEditing} onClick={() => setEditing(isEditing ? null : s.index)} data-testid={`vm-edit-${s.index}`}>
                      {isEditing ? ui('done') : ui('edit')}
                    </button>
                  </div>
                  {isEditing && (
                    <div className="flex flex-col gap-2 border-t border-line p-3">
                      <label className="flex flex-col gap-1 text-xs text-muted">
                        {ui('titleField')}
                        <input
                          type="text"
                          value={edits[lang][s.index]?.title ?? s.title[lang]}
                          maxLength={120}
                          onChange={(e) => setEdit(s, { title: e.target.value })}
                          className="min-h-11 rounded-lg border border-line-strong bg-ink px-3 text-base text-text"
                          data-testid={`vm-input-title-${s.index}`}
                        />
                      </label>
                      <label className="flex flex-col gap-1 text-xs text-muted">
                        {ui('instructionField')}
                        <textarea
                          value={edits[lang][s.index]?.instruction ?? s.instruction[lang]}
                          maxLength={600}
                          rows={3}
                          onChange={(e) => setEdit(s, { instruction: e.target.value })}
                          className="rounded-lg border border-line-strong bg-ink px-3 py-2 text-base text-text"
                          data-testid={`vm-input-instruction-${s.index}`}
                        />
                      </label>
                      <label className="flex flex-col gap-1 text-xs text-muted">
                        {ui('checkField')}
                        <input
                          type="text"
                          value={edits[lang][s.index]?.check ?? s.check[lang]}
                          maxLength={300}
                          onChange={(e) => setEdit(s, { check: e.target.value })}
                          className="min-h-11 rounded-lg border border-line-strong bg-ink px-3 text-base text-text"
                          data-testid={`vm-input-check-${s.index}`}
                        />
                      </label>
                    </div>
                  )}
                </li>
              )
            })}
          </ol>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <section className="card p-4">
          <h3 className="text-sm font-medium">{ui('timePerStep')}</h3>
          <ul className="mt-3 flex flex-col gap-1" data-testid="vm-bars">
            {steps.map((s, i) => (
              <li key={s.index}>
                <button type="button" onClick={() => seek(seekTimeForStep(s))} aria-label={ui('stepN', { n: s.index })} className="flex min-h-11 w-full items-center gap-2 text-left text-xs">
                  <span className={`w-5 shrink-0 font-mono ${i === current ? 'text-accent' : 'text-faint'}`}>{s.index}</span>
                  <span className="relative block h-6 min-w-0 flex-1">
                    <span className={`absolute inset-y-0 left-0 rounded ${i === current ? 'bg-accent' : 'bg-line-strong'}`} style={{ width: `${Math.max(2, ((s.end - s.start) / longest) * 100)}%` }} />
                  </span>
                  <span className="w-14 shrink-0 text-right font-mono tabular-nums text-muted">{formatDuration(s.end - s.start, lang)}</span>
                </button>
              </li>
            ))}
          </ul>
        </section>

        <section className="card p-4">
          <h3 className="text-sm font-medium">{ui('signalTitle')}</h3>
          <p className="mb-3 mt-1 text-xs leading-relaxed text-muted">{ui('signalBody')}</p>
          <SignalChart signal={signal} duration={doc.duration} time={time} onSeek={seek} ui={ui} />
        </section>
      </div>

      <section className="card p-4" data-testid="vm-notes">
        <h3 className="text-sm font-medium">{ui('notesTitle')}</h3>
        <p className="mb-3 mt-1 text-xs leading-relaxed text-muted">{ui('notesBody', { n: notes.framesPerNote, windows: notes.notes.length })}</p>
        <ol className="flex max-h-80 flex-col gap-1 overflow-y-auto pr-1">
          {notes.notes.map((n, i) => (
            <li key={n.start}>
              <button
                type="button"
                onClick={() => seek(Math.min(n.start + 0.02, (n.start + n.end) / 2))}
                aria-current={i === currentNote ? 'true' : undefined}
                className={`flex min-h-11 w-full items-start gap-3 rounded-lg border px-3 py-2 text-left text-sm leading-relaxed ${i === currentNote ? 'border-accent text-text' : 'border-line text-muted'}`}
                data-testid={`vm-note-${i + 1}`}
              >
                <span className={`shrink-0 font-mono text-xs leading-6 ${i === currentNote ? 'text-accent' : 'text-faint'}`}>{formatClock(n.start)}</span>
                <span className="min-w-0">{n.text[lang]}</span>
              </button>
            </li>
          ))}
        </ol>
      </section>

      <section className="card p-4">
        <h3 className="text-sm font-medium">{ui('gallery')}</h3>
        <ul className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4" data-testid="vm-gallery">
          {steps.map((s, i) => (
            <li key={s.index}>
              <button
                type="button"
                onClick={() => seek(s.keyframeTime)}
                aria-label={ui('galleryItem', { n: s.index })}
                className={`relative block w-full overflow-hidden rounded-lg border ${i === current ? 'border-accent' : 'border-line'}`}
                data-testid={`vm-key-${s.index}`}
              >
                <img src={keyframeUrl(s)} alt="" loading="lazy" className="block aspect-video w-full object-cover" />
                <span className="absolute left-1 top-1 rounded bg-ink/80 px-1.5 font-mono text-xs">
                  {s.index} · {formatClock(s.keyframeTime)}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </section>

      <section className="card flex flex-col gap-3 p-4">
        <h3 className="text-sm font-medium">{ui('export')}</h3>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="btn btn-primary" onClick={() => void exportMarkdown()} data-testid="vm-export-md">
            {ui('exportMarkdown')}
          </button>
          <button type="button" className="btn" onClick={() => window.print()} data-testid="vm-export-print">
            {ui('exportPrint')}
          </button>
        </div>
        {exportError && (
          <p role="alert" className="text-sm text-danger">
            {ui('exportFailed')}
          </p>
        )}
        <p className="text-xs leading-relaxed text-faint">{ui('exportHint')}</p>
      </section>

      {createPortal(
        <div className="vm-print-root" lang={lang} data-testid="vm-print">
          <h1>{printDoc.title}</h1>
          <p className="vm-print-notice">{printDoc.labels.aiNotice}</p>
          <p className="vm-print-meta">
            {printDoc.labels.totalTime}: {formatDuration(doc.duration, lang)}
            <br />
            {printDoc.labels.source}: {sourceLine}
            {printDoc.labels.quality && (
              <>
                <br />
                {printDoc.labels.quality}
              </>
            )}
          </p>
          {printDoc.steps.map((s) => (
            <div key={s.index} className="vm-print-step">
              <img src={s.image} alt="" />
              <div>
                <h2>
                  {printDoc.labels.step} {s.index}: {s.title}
                  {s.edited && <span className="vm-print-edited">{printDoc.labels.edited}</span>}
                </h2>
                <p>{s.instruction}</p>
                {s.tools.length > 0 && (
                  <p className="vm-print-extra">
                    <strong>{printDoc.labels.tools}:</strong> {s.tools.join(lang === 'ja' ? '、' : ', ')}
                  </p>
                )}
                {s.check && (
                  <p className="vm-print-extra">
                    <strong>{printDoc.labels.check}:</strong> {s.check}
                  </p>
                )}
                <p className="vm-print-time">
                  {printDoc.labels.time}: {formatClock(s.start)}–{formatClock(s.end)} ({formatDuration(s.end - s.start, lang)})
                </p>
              </div>
            </div>
          ))}
        </div>,
        document.body,
      )}
    </div>
  )
}
