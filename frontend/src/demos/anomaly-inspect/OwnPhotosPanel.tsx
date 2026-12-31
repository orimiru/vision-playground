/**
 * "Try it with your own photos" — On-device AI. An addition to the precomputed samples:
 * nothing here is downloaded or run until the visitor opens the panel and taps "load", and
 * a failure in this panel leaves the samples untouched.
 *
 * Flow: register photos of a good item (the memory) → check another photo → heat map of the
 * areas that differ from the registered photos, a score and an adjustable threshold.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ParameterSlider, Segmented, Stat } from '@/components/Controls'
import { ImageStage } from '@/components/ImageStage'
import { InferenceModeBadge } from '@/components/InferenceModeBadge'
import { OnDeviceDiagnostics, OnDeviceLoader } from '@/components/OnDevice'
import { PhotoInput } from '@/components/PhotoInput'
import { useDemoText } from '@/hooks/useDemoText'
import { megabytes } from '@/lib/ondevice/download'
import { toOnDeviceError } from '@/lib/ondevice/errors'
import { decodePhoto } from '@/lib/ondevice/image'
import type { OnDeviceRuntime } from '@/lib/ondevice/runtime'
import { useOnDevice } from '@/lib/ondevice/useOnDevice'
import { paintHeat, upsample } from './logic'
import { defaultThreshold, DIM, DISPLAY_AT, distances, heatLevels, imageScore, MAX_GOOD, MIN_GOOD, RECOMMENDED_GOOD, toDisplay, WORK_SIDE } from './ownLogic'
import { embedPhoto, FEATURE_MODEL, MODELS, searchPair } from './ownPhotos'

interface Good {
  id: number
  tokens: Float32Array
  thumbUrl: string
  /** Per patch of this photo: best similarity to each other registered photo (by id). */
  best: Map<number, Float32Array>
}

interface Check {
  tokens: Float32Array
  gw: number
  gh: number
  photoUrl: string
  width: number
  height: number
  /** Per patch of this photo: best similarity to each registered photo (by id). */
  best: Map<number, Float32Array>
  /** Model run + search, milliseconds. */
  ms: number
  /** Counts the checks, so a new result can be told from the previous one. */
  seq: number
}

type Task = { kind: 'good' | 'check'; file: File }
type Failure = 'photo' | 'runtime'
type View = 'heat' | 'photo'

const UP = 4
const THUMB = 160

function cropBlob(canvas: HTMLCanvasElement, crop: { x: number; y: number; width: number; height: number }, maxSide: number): Promise<{ blob: Blob | null; width: number; height: number }> {
  const k = Math.min(1, maxSide / Math.max(crop.width, crop.height))
  const out = document.createElement('canvas')
  out.width = Math.max(1, Math.round(crop.width * k))
  out.height = Math.max(1, Math.round(crop.height * k))
  const ctx = out.getContext('2d')
  if (ctx) {
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(canvas, crop.x, crop.y, crop.width, crop.height, 0, 0, out.width, out.height)
  }
  return new Promise((resolve) =>
    out.toBlob(
      (blob) => {
        const size = { width: out.width, height: out.height }
        out.width = out.height = 0
        resolve({ blob, ...size })
      },
      'image/jpeg',
      0.9,
    ),
  )
}

export default function OwnPhotosPanel() {
  const ui = useDemoText('anomaly-inspect')
  const od = useOnDevice(MODELS)
  const [open, setOpen] = useState(false)
  const [goods, setGoods] = useState<Good[]>([])
  const [check, setCheck] = useState<Check | null>(null)
  const [progress, setProgress] = useState<{ kind: Task['kind']; done: number; total: number } | null>(null)
  const [failure, setFailure] = useState<Failure | null>(null)
  const [skipped, setSkipped] = useState(0)
  const [threshold, setThreshold] = useState(DISPLAY_AT)
  const [view, setView] = useState<View>('heat')
  const [info, setInfo] = useState<string[]>([])

  // the async work reads and writes these; the state above is a copy for rendering
  const goodsRef = useRef<Good[]>([])
  const checkRef = useRef<Check | null>(null)
  const tasks = useRef<Task[]>([])
  const running = useRef(false)
  /** Good photos accepted but not finished yet (queued or being learned). */
  const pendingGood = useRef(0)
  const alive = useRef(true)
  const nextId = useRef(1)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  /** Copy the working state into React state. A changed set of good photos gives a new default threshold. */
  const commit = useCallback((goodsChanged: boolean) => {
    setGoods([...goodsRef.current])
    setCheck(checkRef.current && { ...checkRef.current })
    if (goodsChanged) setThreshold(DISPLAY_AT)
  }, [])

  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
      tasks.current = []
      for (const g of goodsRef.current) URL.revokeObjectURL(g.thumbUrl)
      if (checkRef.current) URL.revokeObjectURL(checkRef.current.photoUrl)
    }
  }, [])

  const runTask = async (rt: OnDeviceRuntime, task: Task) => {
    const photo = await decodePhoto(task.file, WORK_SIDE)
    let searchMs = 0
    try {
      const emb = await embedPhoto(rt, photo)
      const line = [`photo: ${photo.originalWidth}×${photo.originalHeight}→${photo.width}×${photo.height}`, `grid: ${emb.gw}×${emb.gh}`]
      if (task.kind === 'good') {
        const thumb = await cropBlob(photo.canvas, emb.crop, THUMB)
        if (!thumb.blob) throw new Error('the photo could not be encoded for display')
        const good: Good = { id: nextId.current++, tokens: emb.tokens, thumbUrl: URL.createObjectURL(thumb.blob), best: new Map() }
        const others = goodsRef.current.map((g) => ({ ...g, best: new Map(g.best) }))
        for (const other of others) {
          const pair = await searchPair(rt, good.tokens, other.tokens)
          good.best.set(other.id, pair.aBest)
          other.best.set(good.id, pair.bBest)
          searchMs += pair.ms
        }
        let current = checkRef.current
        if (current) {
          const pair = await searchPair(rt, current.tokens, good.tokens)
          current = { ...current, best: new Map(current.best).set(good.id, pair.aBest) }
          searchMs += pair.ms
        }
        if (!alive.current) {
          URL.revokeObjectURL(good.thumbUrl)
          return
        }
        goodsRef.current = [...others, good]
        checkRef.current = current
      } else {
        const shown = await cropBlob(photo.canvas, emb.crop, WORK_SIDE)
        if (!shown.blob) throw new Error('the photo could not be encoded for display')
        const best = new Map<number, Float32Array>()
        for (const g of goodsRef.current) {
          const pair = await searchPair(rt, emb.tokens, g.tokens)
          best.set(g.id, pair.aBest)
          searchMs += pair.ms
        }
        if (!alive.current) return
        if (checkRef.current) URL.revokeObjectURL(checkRef.current.photoUrl)
        checkRef.current = { tokens: emb.tokens, gw: emb.gw, gh: emb.gh, photoUrl: URL.createObjectURL(shown.blob), width: shown.width, height: shown.height, best, ms: emb.inferMs + searchMs, seq: nextId.current++ }
      }
      od.noteRun(emb.inferMs)
      setInfo([...line, `search: ${Math.round(searchMs)} ms`])
    } finally {
      // the working copy is no longer needed: give its memory back
      photo.canvas.width = photo.canvas.height = 0
    }
  }

  const drain = async () => {
    const rt = od.runtime
    if (!rt || running.current) return
    running.current = true
    let done = 0
    try {
      while (alive.current && tasks.current.length > 0) {
        const task = tasks.current.shift()!
        setProgress({ kind: task.kind, done, total: done + 1 + tasks.current.length })
        try {
          await runTask(rt, task)
          if (alive.current) commit(task.kind === 'good')
        } catch (e) {
          if (!alive.current) return
          const err = toOnDeviceError(e)
          od.noteError(err)
          setFailure(err.kind === 'photo' ? 'photo' : 'runtime')
          // an unreadable file does not stop the others; a runtime failure does
          if (err.kind !== 'photo') {
            pendingGood.current -= tasks.current.filter((t) => t.kind === 'good').length
            tasks.current = []
          }
        }
        if (task.kind === 'good') pendingGood.current--
        done++
      }
    } finally {
      running.current = false
      if (alive.current) setProgress(null)
    }
  }

  const add = (kind: Task['kind'], file: File) => {
    if (!running.current && tasks.current.length === 0) {
      setFailure(null)
      setSkipped(0)
    }
    if (kind === 'good') {
      if (goodsRef.current.length + pendingGood.current >= MAX_GOOD) {
        setSkipped((n) => n + 1)
        return
      }
      pendingGood.current++
    }
    tasks.current.push({ kind, file })
    void drain()
  }

  const remove = (id: number) => {
    const gone = goodsRef.current.find((g) => g.id === id)
    if (!gone) return
    URL.revokeObjectURL(gone.thumbUrl)
    goodsRef.current = goodsRef.current.filter((g) => g.id !== id).map((g) => ({ ...g, best: new Map([...g.best].filter(([k]) => k !== id)) }))
    if (checkRef.current) checkRef.current = { ...checkRef.current, best: new Map([...checkRef.current.best].filter(([k]) => k !== id)) }
    setSkipped(0)
    commit(true)
  }

  const removeAll = () => {
    for (const g of goodsRef.current) URL.revokeObjectURL(g.thumbUrl)
    if (checkRef.current) URL.revokeObjectURL(checkRef.current.photoUrl)
    goodsRef.current = []
    checkRef.current = null
    setSkipped(0)
    setFailure(null)
    commit(true)
  }

  /** Leave-one-out score of every registered photo and the default threshold they give (raw scale). */
  const memory = useMemo(() => {
    if (goods.length < MIN_GOOD) return null
    const loo = goods.map((g) => imageScore(distances(goods.filter((o) => o.id !== g.id).map((o) => g.best.get(o.id)!))!))
    const thresholdRaw = defaultThreshold(loo)
    return thresholdRaw && thresholdRaw > 0 ? { loo, thresholdRaw } : null
  }, [goods])

  const result = useMemo(() => {
    if (!check || !memory) return null
    const bests = goods.map((g) => check.best.get(g.id))
    if (bests.some((b) => !b)) return null
    const dist = distances(bests as Float32Array[])!
    const raw = imageScore(dist)
    return { dist, raw, score: toDisplay(raw, memory.thresholdRaw) }
  }, [check, goods, memory])

  // heat map: the same colouring as the prepared samples, relative to the threshold
  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx || !check) return
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    if (view === 'photo' || !result || !memory) return
    const fine = upsample(heatLevels(result.dist, memory.thresholdRaw), check.gw, check.gh, UP)
    const small = document.createElement('canvas')
    small.width = check.gw * UP
    small.height = check.gh * UP
    const sctx = small.getContext('2d')
    if (!sctx) return
    sctx.putImageData(new ImageData(paintHeat(fine, threshold), small.width, small.height), 0, 0)
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(small, 0, 0, canvas.width, canvas.height)
  }, [check, result, memory, threshold, view])

  const busy = progress !== null
  const ready = od.status === 'ready'
  const above = result ? result.score >= threshold : false
  const patches = goods.reduce((n, g) => n + g.tokens.length / DIM, 0)
  const extra = [...info, ...(goods.length ? [`memory: ${goods.length} photos / ${patches} patches`] : [])]

  return (
    <section className="card flex flex-col gap-3 p-4" data-testid="own-panel" aria-label={ui('own.title')}>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <div className="flex min-w-0 flex-col gap-1.5">
          <InferenceModeBadge mode="on-device" />
          <h2 className="text-base font-medium">{ui('own.title')}</h2>
          {!open && <p className="text-sm text-muted">{ui('own.teaser')}</p>}
        </div>
        <button type="button" className="btn" aria-expanded={open} onClick={() => setOpen((v) => !v)} data-testid="own-toggle">
          {open ? ui('own.close') : ui('own.open')}
        </button>
      </div>
      {open && (
        <>
          <p className="text-sm leading-relaxed text-muted">{ui('own.intro', { mb: megabytes(FEATURE_MODEL.bytes), total: megabytes(od.bytes) })}</p>
          <ul className="flex list-disc flex-col gap-1 pl-5 text-sm leading-relaxed text-muted" data-testid="own-caveats">
            <li>{ui('own.caveatShoot', { n: RECOMMENDED_GOOD })}</li>
            <li>{ui('own.caveatSmall')}</li>
            <li>{ui('own.caveatFails')}</li>
            <li>{ui('own.caveatThreshold')}</li>
          </ul>
          <OnDeviceLoader state={od} />

          {ready && (
            <>
              <div className="flex flex-col gap-2" data-testid="own-register">
                <h3 className="text-sm font-medium">{ui('own.step1', { n: RECOMMENDED_GOOD, max: MAX_GOOD })}</h3>
                {goods.length > 0 && (
                  <ul className="grid grid-cols-4 gap-1.5 sm:grid-cols-8" data-testid="own-goods" data-count={goods.length}>
                    {goods.map((g, i) => (
                      <li key={g.id} className="relative overflow-hidden rounded-lg border border-line bg-surface" data-testid="own-good" data-loo={memory ? memory.loo[i] : undefined}>
                        <img src={g.thumbUrl} alt={ui('own.goodAlt', { i: i + 1 })} className="aspect-square w-full object-cover" draggable={false} />
                        {memory && (
                          <span className="absolute inset-x-0 bottom-0 bg-ink/80 px-1 text-center font-mono text-[11px] leading-5 text-text" title={ui('own.looHint')}>
                            {Math.round(toDisplay(memory.loo[i]!, memory.thresholdRaw))}
                          </span>
                        )}
                        <button
                          type="button"
                          className="absolute right-0 top-0 flex h-11 w-11 items-start justify-end"
                          onClick={() => remove(g.id)}
                          disabled={busy}
                          aria-label={ui('own.remove', { i: i + 1 })}
                          data-testid="own-remove"
                        >
                          <span aria-hidden className="flex h-6 w-6 items-center justify-center rounded-bl-lg bg-ink/80 text-sm leading-none text-text">
                            ×
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
                <p className="text-sm text-muted" data-testid="own-count" data-count={goods.length}>
                  {goods.length === 0
                    ? ui('own.countNone')
                    : goods.length < MIN_GOOD
                      ? ui('own.countOne')
                      : goods.length < RECOMMENDED_GOOD
                        ? ui('own.countFew', { k: goods.length, n: RECOMMENDED_GOOD })
                        : ui('own.countOk', { k: goods.length })}
                  {memory && <span className="text-faint"> {ui('own.looNote')}</span>}
                </p>
                {goods.length < MAX_GOOD ? (
                  <PhotoInput multiple onPhoto={(f) => add('good', f)} busy={progress?.kind === 'good'} disabled={busy} />
                ) : (
                  <p className="text-sm text-muted" data-testid="own-full">
                    {ui('own.full', { max: MAX_GOOD })}
                  </p>
                )}
                {skipped > 0 && (
                  <p className="text-sm text-muted" data-testid="own-skipped">
                    {ui('own.skipped', { n: skipped, max: MAX_GOOD })}
                  </p>
                )}
                {goods.length > 0 && (
                  <button type="button" className="btn w-fit" onClick={removeAll} disabled={busy} data-testid="own-reset">
                    {ui('own.removeAll')}
                  </button>
                )}
              </div>

              <div className="flex flex-col gap-2" data-testid="own-check">
                <h3 className="text-sm font-medium">{ui('own.step2')}</h3>
                {goods.length < MIN_GOOD ? (
                  <p className="rounded-xl border border-line px-3 py-3 text-sm text-muted" data-testid="own-need-more">
                    {ui('own.needMore', { min: MIN_GOOD })}
                  </p>
                ) : (
                  <PhotoInput onPhoto={(f) => add('check', f)} busy={progress?.kind === 'check'} disabled={busy} />
                )}
              </div>

              {progress && (
                <p role="status" className="text-sm text-muted" data-testid="own-progress">
                  {ui(progress.kind === 'good' ? 'own.progressGood' : 'own.progressCheck', { i: progress.done + 1, n: progress.total })}
                </p>
              )}
              {failure && (
                <div role="alert" className="flex flex-col gap-1 rounded-xl border border-line px-3 py-3" data-testid="own-failure" data-kind={failure}>
                  <p className="text-sm font-medium">{ui(`own.failure.${failure}.title`)}</p>
                  <p className="text-sm text-muted">{ui(`own.failure.${failure}.body`)}</p>
                </div>
              )}

              {check && (
                <div className="flex flex-col gap-3" data-testid="own-result" data-seq={check.seq} data-ms={Math.round(check.ms)} data-raw={result?.raw} data-threshold-raw={memory?.thresholdRaw} data-grid={`${check.gw}x${check.gh}`} data-size={`${check.width}x${check.height}`}>
                  <div className="flex flex-col gap-1.5 rounded-xl border border-line-strong px-3 py-2.5" data-testid="own-banner">
                    <InferenceModeBadge mode="on-device" />
                    <p className="text-sm leading-relaxed text-muted">{ui('own.banner')}</p>
                  </div>
                  <ImageStage width={check.width} height={check.height} label={ui('own.stageLabel')} maxHeight="62dvh">
                    <img src={check.photoUrl} alt="" draggable={false} data-testid="own-photo" />
                    <canvas ref={canvasRef} width={check.width} height={check.height} data-testid="own-heat" />
                  </ImageStage>
                  {result && memory ? (
                    <>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <Segmented
                          label={ui('view')}
                          value={view}
                          onChange={setView}
                          options={[
                            { value: 'heat', label: ui('own.viewHeat') },
                            { value: 'photo', label: ui('viewPhoto') },
                          ]}
                        />
                        <span className="text-xs text-faint">{ui('own.done', { s: (check.ms / 1000).toFixed(1), k: goods.length })}</span>
                      </div>
                      <div className="flex items-end justify-between gap-3" aria-live="polite">
                        <div className="flex min-w-0 flex-col">
                          <span className="text-xs text-faint">{ui('own.readingLabel')}</span>
                          <span className={`text-lg font-semibold leading-tight ${above ? 'text-warn' : 'text-text'}`} data-testid="own-reading" data-above={above}>
                            {ui(above ? 'own.above' : 'own.below')}
                          </span>
                        </div>
                        <div className="shrink-0 whitespace-nowrap">
                          <Stat label={ui('own.score')} value={<span data-testid="own-score">{Math.round(result.score)}</span>} unit={`/ ${Math.round(threshold)}`} />
                        </div>
                      </div>
                      <ParameterSlider label={ui('own.threshold')} value={threshold} min={0} max={100} step={1} onChange={setThreshold} />
                      <div className="flex items-center justify-between gap-3">
                        <p className="text-xs leading-relaxed text-faint">{ui('own.thresholdNote', { k: goods.length })}</p>
                        <button type="button" className="btn shrink-0 whitespace-nowrap" onClick={() => setThreshold(DISPLAY_AT)} disabled={threshold === DISPLAY_AT} data-testid="own-threshold-reset">
                          {ui('own.thresholdReset')}
                        </button>
                      </div>
                      <p className="text-xs leading-relaxed text-faint" data-testid="own-disclaimer">
                        {ui('own.disclaimer')}
                      </p>
                    </>
                  ) : (
                    <p className="text-sm text-muted" data-testid="own-stale">
                      {ui('own.needMore', { min: MIN_GOOD })}
                    </p>
                  )}
                </div>
              )}
              <p className="text-xs leading-relaxed text-faint">{ui('own.sampleSwitchNote')}</p>
            </>
          )}
          {(od.status !== 'idle' || od.unsupported) && <OnDeviceDiagnostics state={od} extra={extra} />}
        </>
      )}
    </section>
  )
}
