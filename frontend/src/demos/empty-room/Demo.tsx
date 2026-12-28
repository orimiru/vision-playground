import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { BeforeAfterSlider } from '@/components/BeforeAfterSlider'
import { ResetButton, Segmented, Stat } from '@/components/Controls'
import { ImageStage } from '@/components/ImageStage'
import { ErrorState, LoadingState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import { fetchJson, loadImage } from '@/lib/assets'
import { ManifestError } from '@/lib/manifest'
import type { DemoProps } from '@/types/demo'
import { compositionPlan, interiorPoint, objectAt, toggleObject, type Plan } from './compose'
import { canRedo, canUndo, EMPTY_HISTORY, historyReducer } from './history'
import { objectsFileSchema, sampleDataSchema, type RoomObject } from './types'

type View = 'edit' | 'compare'

interface Loaded {
  objects: RoomObject[]
  order: string[]
  original: HTMLImageElement
  empty: HTMLImageElement
  patches: Map<string, HTMLImageElement>
  /** `empty` cut out with each patch's alpha, built on first use. */
  joint: Map<string, HTMLCanvasElement>
}

const COLORS = ['#22d3ee', '#f87171', '#4ade80', '#fbbf24', '#c084fc', '#fb923c', '#7dd3fc', '#f472b6']

function tracePolys(ctx: CanvasRenderingContext2D, polys: number[][]) {
  ctx.beginPath()
  for (const p of polys) {
    ctx.moveTo(p[0]!, p[1]!)
    for (let i = 2; i < p.length; i += 2) ctx.lineTo(p[i]!, p[i + 1]!)
    ctx.closePath()
  }
}

function jointPatch(data: Loaded, o: RoomObject): HTMLCanvasElement {
  let c = data.joint.get(o.id)
  if (!c) {
    c = document.createElement('canvas')
    c.width = o.patch.width
    c.height = o.patch.height
    const g = c.getContext('2d')!
    g.drawImage(data.empty, -o.patch.x, -o.patch.y)
    g.globalCompositeOperation = 'destination-in' // keep the joint pixels only where the patch has alpha
    g.drawImage(data.patches.get(o.id)!, 0, 0)
    data.joint.set(o.id, c)
  }
  return c
}

function drawPlan(ctx: CanvasRenderingContext2D, data: Loaded, plan: Plan) {
  ctx.globalCompositeOperation = 'source-over'
  if (plan.kind === 'all') {
    ctx.drawImage(data.empty, 0, 0)
    return
  }
  ctx.drawImage(data.original, 0, 0)
  if (plan.kind === 'original') return
  for (const step of plan.steps) {
    const o = data.objects.find((x) => x.id === step.id)!
    ctx.drawImage(step.variant === 'solo' ? data.patches.get(o.id)! : jointPatch(data, o), o.patch.x, o.patch.y)
  }
}

/** The four pipeline stages for one object, drawn from the published data (no extra images). */
function StepsView({ data, object, captions }: { data: Loaded; object: RoomObject; captions: string[] }) {
  const refs = useRef<Array<HTMLCanvasElement | null>>([])
  // crop: the repainted area with some context, same for all four tiles
  const crop = useMemo(() => {
    const pad = Math.round(Math.max(object.patch.width, object.patch.height) * 0.12) + 8
    const x = Math.max(0, object.patch.x - pad)
    const y = Math.max(0, object.patch.y - pad)
    const w = Math.min(data.original.naturalWidth, object.patch.x + object.patch.width + pad) - x
    const h = Math.min(data.original.naturalHeight, object.patch.y + object.patch.height + pad) - y
    return { x, y, w, h }
  }, [data, object])

  useEffect(() => {
    refs.current.forEach((canvas, stage) => {
      const ctx = canvas?.getContext('2d')
      if (!canvas || !ctx) return
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      ctx.clearRect(0, 0, crop.w, crop.h)
      ctx.translate(-crop.x, -crop.y)
      ctx.drawImage(data.original, 0, 0)
      const lw = Math.max(2, crop.w / 160)
      ctx.lineWidth = lw
      if (stage === 0) {
        ctx.strokeStyle = '#22d3ee'
        ctx.strokeRect(...object.box)
      } else if (stage === 1) {
        tracePolys(ctx, object.polys)
        ctx.fillStyle = 'rgba(34,211,238,0.45)'
        ctx.fill()
      } else if (stage === 2) {
        tracePolys(ctx, object.removalPolys)
        ctx.fillStyle = 'rgba(248,113,113,0.4)'
        ctx.fill()
        tracePolys(ctx, object.polys)
        ctx.fillStyle = 'rgba(34,211,238,0.45)'
        ctx.fill()
      } else {
        ctx.drawImage(data.patches.get(object.id)!, object.patch.x, object.patch.y)
      }
    })
  }, [data, object, crop])

  return (
    <ol className="grid grid-cols-2 gap-2 sm:grid-cols-4" data-testid="steps">
      {captions.map((caption, i) => (
        <li key={caption} className="flex flex-col gap-1">
          <canvas
            ref={(el) => {
              refs.current[i] = el
            }}
            width={crop.w}
            height={crop.h}
            className="w-full rounded-lg border border-line bg-ink"
            style={{ aspectRatio: `${crop.w} / ${crop.h}`, maxHeight: '14rem', objectFit: 'contain' }}
          />
          <span className="text-xs text-muted">
            <span className="font-mono text-faint">{i + 1}</span> {caption}
          </span>
        </li>
      ))}
    </ol>
  )
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('empty-room')
  const lang = ui.lang === 'ja' ? 'ja' : 'en'
  const [data, setData] = useState<Loaded | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [history, dispatch] = useReducer(historyReducer, EMPTY_HISTORY)
  const [view, setView] = useState<View>('edit')
  const [showMask, setShowMask] = useState(false)
  const [focus, setFocus] = useState<string | null>(null)
  const [touched, setTouched] = useState(false)
  const stageCanvas = useRef<HTMLCanvasElement>(null)
  const overlayCanvas = useRef<HTMLCanvasElement>(null)
  const compareCanvas = useRef<HTMLCanvasElement>(null)

  const width = manifest?.conventions.imageWidth ?? 1
  const height = manifest?.conventions.imageHeight ?? 1

  useEffect(() => {
    if (!manifest) return
    let cancelled = false
    const ac = new AbortController()
    ;(async () => {
      sampleDataSchema.parse(manifest.data)
      const { objects: objEntry, original, empty } = manifest.assets
      if (!objEntry || !original || !empty) throw new ManifestError('manifest lacks objects/original/empty')
      const file = objectsFileSchema.parse(await fetchJson(assetBase + objEntry.path, ac.signal))
      const patchUrls = file.objects.map((o) => {
        const entry = manifest.assets[o.patch.asset]
        if (!entry) throw new ManifestError(`manifest lacks ${o.patch.asset}`)
        return assetBase + entry.path
      })
      const [origImg, emptyImg, ...patchImgs] = await Promise.all([loadImage(assetBase + original.path), loadImage(assetBase + empty.path), ...patchUrls.map(loadImage)])
      if (cancelled) return
      setData({
        objects: file.objects,
        order: file.order,
        original: origImg!,
        empty: emptyImg!,
        patches: new Map(file.objects.map((o, i) => [o.id, patchImgs[i]!])),
        joint: new Map(),
      })
    })().catch((e: unknown) => {
      if (!cancelled) setError(e instanceof Error ? e.message : String(e))
    })
    return () => {
      cancelled = true
      ac.abort()
    }
  }, [manifest, assetBase, attempt])

  const removed = history.present
  const plan = useMemo(() => (data ? compositionPlan(data.objects, data.order, removed) : null), [data, removed])

  // names: "Chair 1 / Chair 2" only when a label occurs more than once
  const names = useMemo(() => {
    const m = new Map<string, string>()
    if (!data) return m
    const total = new Map<string, number>()
    for (const o of data.objects) total.set(o.label[lang], (total.get(o.label[lang]) ?? 0) + 1)
    const seen = new Map<string, number>()
    for (const o of [...data.objects].sort((a, b) => a.box[0] - b.box[0])) {
      const label = o.label[lang]
      const n = (seen.get(label) ?? 0) + 1
      seen.set(label, n)
      m.set(o.id, total.get(label)! > 1 ? `${label} ${n}` : label)
    }
    return m
  }, [data, lang])

  useEffect(() => {
    if (!data || !plan) return
    // the mask view shows what the AI saw, so it is drawn over the untouched photo
    const stage = stageCanvas.current?.getContext('2d')
    if (stage) drawPlan(stage, data, showMask ? { kind: 'original' } : plan)
    const compare = compareCanvas.current?.getContext('2d')
    if (compare) drawPlan(compare, data, plan)
  }, [data, plan, view, showMask])

  // overlay: tappable outlines before the first tap, or the full mask view
  useEffect(() => {
    const canvas = overlayCanvas.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx || !data) return
    ctx.clearRect(0, 0, width, height)
    const lw = Math.max(1.5, width / 420)
    if (showMask) {
      ctx.fillStyle = 'rgba(4,6,10,0.35)'
      ctx.fillRect(0, 0, width, height)
      data.objects.forEach((o, i) => {
        const color = COLORS[i % COLORS.length]!
        const gone = removed.includes(o.id)
        tracePolys(ctx, o.removalPolys)
        ctx.setLineDash([lw * 3, lw * 3])
        ctx.strokeStyle = color
        ctx.lineWidth = lw * 0.8
        ctx.stroke()
        ctx.setLineDash([])
        tracePolys(ctx, o.polys)
        ctx.globalAlpha = gone ? 0.18 : 0.5
        ctx.fillStyle = color
        ctx.fill()
        ctx.globalAlpha = 1
        ctx.lineWidth = lw
        ctx.stroke()
      })
      const fontPx = Math.max(13, Math.round(width / 52))
      ctx.font = `600 ${fontPx}px ui-sans-serif, system-ui, sans-serif`
      ctx.textAlign = 'center'
      ctx.textBaseline = 'middle'
      for (const o of data.objects) {
        const p = interiorPoint(o.polys)
        const text = names.get(o.id) ?? o.id
        const tw = ctx.measureText(text).width + fontPx
        const x = Math.min(Math.max(p.x, tw / 2 + 2), width - tw / 2 - 2)
        ctx.fillStyle = 'rgba(8,9,11,0.82)'
        ctx.fillRect(x - tw / 2, p.y - fontPx * 0.8, tw, fontPx * 1.6)
        ctx.fillStyle = '#f4f4f2'
        ctx.fillText(text, x, p.y)
      }
    } else if (!touched) {
      ctx.strokeStyle = 'rgba(255,255,255,0.75)'
      ctx.lineWidth = lw
      ctx.setLineDash([lw * 3, lw * 3])
      for (const o of data.objects) {
        tracePolys(ctx, o.polys)
        ctx.stroke()
      }
      ctx.setLineDash([])
    }
  }, [data, showMask, touched, removed, names, width, height, view])

  const toggle = useCallback(
    (id: string) => {
      if (!data) return
      setTouched(true)
      setFocus(id)
      dispatch({ type: 'set', removed: toggleObject(data.objects, removed, id) })
    },
    [data, removed],
  )

  if (!manifest) return null
  if (error) return <ErrorState detail={error} onRetry={() => {
          setError(null)
          setAttempt((n) => n + 1)
        }} />
  if (!data) return <LoadingState />

  const onTap = (x: number, y: number) => {
    const id = objectAt(x, y, data.objects, width * 0.02)
    if (id) toggle(id)
  }
  const reset = () => {
    dispatch({ type: 'reset' })
    setView('edit')
    setShowMask(false)
    setFocus(null)
    setTouched(false)
  }
  const allRemoved = removed.length === data.objects.length
  const focused = data.objects.find((o) => o.id === focus) ?? data.objects[0]!
  const pristine = !touched && !showMask && view === 'edit' && !canUndo(history) && !canRedo(history)

  return (
    <div className="flex flex-col gap-4">
      <div className="grid gap-4 lg:grid-cols-[1fr_20rem]">
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Segmented
              label={ui('view')}
              value={view}
              onChange={setView}
              options={[
                { value: 'edit', label: ui('viewEdit') },
                { value: 'compare', label: ui('viewCompare') },
              ]}
            />
            <button type="button" className="btn" aria-pressed={showMask} onClick={() => setShowMask((v) => !v)} disabled={view !== 'edit'} data-testid="mask-toggle">
              {ui('maskToggle')}
            </button>
          </div>

          {view === 'edit' ? (
            <div className="relative">
              <ImageStage width={width} height={height} onTap={onTap} label={ui('stageLabel')}>
                <canvas ref={stageCanvas} width={width} height={height} data-testid="room-canvas" />
                <canvas ref={overlayCanvas} width={width} height={height} data-testid="overlay" />
              </ImageStage>
              {!touched && !showMask && (
                <p className="pointer-events-none absolute left-1/2 top-3 -translate-x-1/2 whitespace-nowrap rounded-full bg-ink/85 px-4 py-2 text-sm backdrop-blur" data-testid="hint">
                  {ui('tapHint')}
                </p>
              )}
            </div>
          ) : (
            <BeforeAfterSlider
              aspect={width / height}
              label={ui('compareLabel')}
              beforeLabel={ui('before')}
              afterLabel={ui('after')}
              before={<img src={data.original.src} alt="" draggable={false} />}
              after={<canvas ref={compareCanvas} width={width} height={height} data-testid="compare-canvas" />}
            />
          )}

          <p className="rounded-lg border border-warn/40 bg-warn/10 px-3 py-2 text-xs leading-relaxed text-text" data-testid="ai-note">
            {ui('aiNote')}
          </p>
        </div>

        <div className="flex flex-col gap-4">
          <div className="card flex flex-col gap-3 p-4">
            <div className="flex items-end justify-between gap-4" aria-live="polite">
              <Stat
                label={ui('removed')}
                value={
                  <>
                    <span data-testid="removed-count">{removed.length}</span>
                    <span className="text-base font-normal text-muted"> / {data.objects.length}</span>
                  </>
                }
              />
              <ResetButton onClick={reset} disabled={pristine} />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <button type="button" className="btn" onClick={() => dispatch({ type: 'undo' })} disabled={!canUndo(history)} data-testid="undo">
                {ui('undo')}
              </button>
              <button type="button" className="btn" onClick={() => dispatch({ type: 'redo' })} disabled={!canRedo(history)} data-testid="redo">
                {ui('redo')}
              </button>
              <button
                type="button"
                className="btn btn-primary col-span-2"
                onClick={() => {
                  setTouched(true)
                  dispatch(allRemoved ? { type: 'restoreAll' } : { type: 'removeAll', ids: data.order })
                }}
                data-testid="remove-all"
              >
                {allRemoved ? ui('restoreAll') : ui('removeAll')}
              </button>
            </div>
          </div>

          <div className="card flex flex-col gap-2 p-4">
            <p className="text-sm text-muted">{ui('items', { n: data.objects.length })}</p>
            <ul className="flex flex-wrap gap-2" data-testid="items">
              {[...data.objects]
                .sort((a, b) => a.box[0] - b.box[0])
                .map((o) => {
                  const gone = removed.includes(o.id)
                  return (
                    <li key={o.id}>
                      <button
                        type="button"
                        aria-pressed={gone}
                        aria-label={`${names.get(o.id)}: ${gone ? ui('stateRemoved') : ui('statePresent')}`}
                        data-testid={`item-${o.id}`}
                        onClick={() => toggle(o.id)}
                        className={`btn !gap-1.5 !px-3 ${gone ? 'line-through decoration-accent' : ''}`}
                      >
                        <span>{names.get(o.id)}</span>
                        <span className="font-mono text-xs text-faint no-underline">{Math.round(o.score * 100)}%</span>
                      </button>
                    </li>
                  )
                })}
            </ul>
            <p className="text-xs leading-relaxed text-faint">{ui('itemsNote')}</p>
          </div>
        </div>
      </div>

      <section className="card flex flex-col gap-3 p-4" aria-label={ui('stepsTitle')}>
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-base font-medium">{ui('stepsTitle')}</h2>
          <span className="text-sm text-muted" data-testid="steps-object">
            {names.get(focused.id)}
          </span>
        </div>
        <StepsView data={data} object={focused} captions={[ui('step1'), ui('step2'), ui('step3'), ui(focused.inpainting.method === 'lama' ? 'step4Lama' : 'step4Sdxl')]} />
        <p className="text-xs leading-relaxed text-faint">{ui('stepsNote')}</p>
      </section>
    </div>
  )
}
