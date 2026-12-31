import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { downloadBlob, ParameterSlider, ResetButton, Segmented } from '@/components/Controls'
import { InferenceModeBadge } from '@/components/InferenceModeBadge'
import { ErrorState, LoadingState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import { loadImage } from '@/lib/assets'
import { ManifestError } from '@/lib/manifest'
import type { DemoProps } from '@/types/demo'
import { BACKGROUND_IDS, DEFAULT_CUSTOM_COLOR, SWATCH, type BackgroundId } from './backgrounds'
import {
  actualFormat,
  ASPECT_IDS,
  ASPECTS,
  clampPlacement,
  contactPoints,
  DEFAULT_PLACEMENT,
  DEFAULT_SHADOW,
  dragPlacement,
  EXPORT_LONG_SIDE,
  exportFilename,
  fitBox,
  hitTest,
  MIME,
  pinchPlacement,
  previewSize,
  productMatrix,
  SIZE_MAX,
  SIZE_MIN,
  sizeForAspect,
  type AspectId,
  type ExportFormat,
  type Size,
} from './compose'
import OwnPhotoPanel, { type OwnResult } from './OwnPhotoPanel'
import { canEncodeWebp, canvasToBlob, renderScene, type Scene, type StudioAssets } from './render'
import { sampleDataSchema } from './types'

type View = 'after' | 'before'

interface Loaded {
  assets: StudioAssets
  hull: ReadonlyArray<readonly [number, number]>
  /** The unedited photo for the "original" view. */
  original: { src: string; width: number; height: number }
}

/** Name used in export file names for the visitor's own photo. */
const OWN_PHOTO_ID = 'my-photo'

const DEFAULT_SCENE: Scene = { background: 'studio', customColor: DEFAULT_CUSTOM_COLOR, placement: DEFAULT_PLACEMENT, shadow: DEFAULT_SHADOW }
const DEFAULT_ASPECT: AspectId = '1:1'
/** The canvas never takes more than this share of the viewport height, so there is always page left to scroll with. */
const MAX_STAGE_VH = 0.62

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('product-studio')
  const [sample, setSample] = useState<Loaded | null>(null)
  /** The visitor's own photo, cut out on this device; null = show the precomputed sample. */
  const [own, setOwn] = useState<OwnResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [scene, setScene] = useState<Scene>(DEFAULT_SCENE)
  const [aspect, setAspect] = useState<AspectId>(DEFAULT_ASPECT)
  const [view, setView] = useState<View>('after')
  const [touched, setTouched] = useState(false)
  const [webp, setWebp] = useState<boolean | null>(null)
  const [busy, setBusy] = useState(false)
  const [exportError, setExportError] = useState(false)
  const [box, setBox] = useState<Size>({ width: 0, height: 0 })

  const wrapRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const sceneRef = useRef(scene)
  useEffect(() => {
    sceneRef.current = scene
  }, [scene])
  const pointers = useRef(new Map<number, { x: number; y: number }>())
  const gesture = useRef<{ dragging: boolean; pinch?: { dist: number; size: number } }>({ dragging: false })

  useEffect(() => {
    if (!manifest) return
    let cancelled = false
    ;(async () => {
      const d = sampleDataSchema.parse(manifest.data)
      const cut = manifest.assets.cutout
      const orig = manifest.assets.original
      if (!cut || !orig) throw new ManifestError('manifest lacks cutout/original')
      const [cutout, original] = await Promise.all([loadImage(assetBase + cut.path), loadImage(assetBase + orig.path)])
      if (cancelled) return
      setSample({
        assets: { cutout, cutoutSize: d.cutout, outline: [...contactPoints(d.contact), ...d.hull] },
        hull: d.hull,
        original: { src: original.src, width: manifest.conventions.imageWidth ?? original.naturalWidth, height: manifest.conventions.imageHeight ?? original.naturalHeight },
      })
    })().catch((e: unknown) => {
      if (!cancelled) setError(e instanceof Error ? e.message : String(e))
    })
    return () => {
      cancelled = true
    }
  }, [manifest, assetBase, attempt])

  useEffect(() => {
    let alive = true
    void canEncodeWebp().then((ok) => alive && setWebp(ok))
    return () => {
      alive = false
    }
  }, [])

  const ownData = useMemo<Loaded | null>(
    () =>
      own && {
        assets: { cutout: own.cutout.canvas, cutoutSize: own.cutout.size, outline: [...contactPoints(own.cutout.contact), ...own.cutout.hull] },
        hull: own.cutout.hull,
        original: { src: own.photoUrl, ...own.photoSize },
      },
    [own],
  )
  const data = ownData ?? sample

  const onOwnResult = useCallback((r: OwnResult | null) => {
    setOwn(r)
    // a different product: start again from the default placement, keep background and shadow
    setScene((s) => ({ ...s, placement: DEFAULT_PLACEMENT }))
    setView('after')
    if (r) requestAnimationFrame(() => wrapRef.current?.scrollIntoView({ block: 'center', behavior: 'smooth' }))
  }, [])

  // CSS size of the stage: as wide as the column allows, never taller than MAX_STAGE_VH of the viewport
  const ratio = ASPECTS[aspect]
  const ready = data !== null
  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const measure = () => {
      const w = el.clientWidth
      if (w > 0) setBox(fitBox(ratio, w, Math.max(240, window.innerHeight * MAX_STAGE_VH)))
    }
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    window.addEventListener('resize', measure)
    return () => {
      ro.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [ratio, ready])

  const backing = useMemo(() => previewSize(box, typeof window === 'undefined' ? 1 : window.devicePixelRatio), [box])

  // draw only when something changed, once per animation frame
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !data || box.width === 0) return
    const id = requestAnimationFrame(() => {
      if (canvas.width !== backing.width || canvas.height !== backing.height) {
        canvas.width = backing.width
        canvas.height = backing.height
      }
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      renderScene(ctx, backing, scene, data.assets)
      canvas.dataset.rendered = String(Number(canvas.dataset.rendered ?? 0) + 1)
    })
    return () => cancelAnimationFrame(id)
  }, [data, scene, backing, box.width])

  const setPlacement = useCallback((fn: (p: Scene['placement']) => Scene['placement']) => {
    setScene((s) => ({ ...s, placement: clampPlacement(fn(s.placement)) }))
  }, [])

  if (!manifest) return null
  if (error)
    return (
      <ErrorState
        detail={error}
        onRetry={() => {
          setError(null)
          setAttempt((n) => n + 1)
        }}
      />
    )
  if (!data) return <LoadingState />

  /** Client coordinates → canvas backing-store pixels. */
  const toCanvasPx = (e: { clientX: number; clientY: number }) => {
    const r = canvasRef.current!.getBoundingClientRect()
    return { x: ((e.clientX - r.left) / r.width) * backing.width, y: ((e.clientY - r.top) / r.height) * backing.height, k: backing.width / r.width }
  }
  const onProduct = (e: { clientX: number; clientY: number }, slopCss: number) => {
    const p = toCanvasPx(e)
    const m = productMatrix(sceneRef.current.placement, data.assets.cutoutSize, backing)
    return hitTest(m, data.hull, data.assets.cutoutSize, p.x, p.y, slopCss * p.k)
  }

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    try {
      e.currentTarget.setPointerCapture(e.pointerId)
    } catch {
      // a pointer that is no longer active cannot be captured; the gesture still works inside the canvas
    }
    if (pointers.current.size === 1) {
      // a finger is imprecise and the canvas already owns the touch: drag from anywhere.
      // With a mouse the product itself has to be grabbed.
      gesture.current = { dragging: e.pointerType !== 'mouse' || onProduct(e, 8) }
    } else if (pointers.current.size === 2) {
      const [a, b] = [...pointers.current.values()] as [{ x: number; y: number }, { x: number; y: number }]
      gesture.current = { dragging: false, pinch: { dist: Math.hypot(a.x - b.x, a.y - b.y), size: sceneRef.current.placement.size } }
    }
    if (gesture.current.dragging || gesture.current.pinch) setTouched(true)
  }

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const prev = pointers.current.get(e.pointerId)
    if (!prev) {
      if (e.pointerType === 'mouse') e.currentTarget.style.cursor = onProduct(e, 8) ? 'grab' : 'default'
      return
    }
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    const g = gesture.current
    if (g.pinch && pointers.current.size >= 2) {
      const [a, b] = [...pointers.current.values()] as [{ x: number; y: number }, { x: number; y: number }]
      const pinch = g.pinch
      setPlacement((p) => pinchPlacement(p, pinch.size, pinch.dist, Math.hypot(a.x - b.x, a.y - b.y)))
    } else if (g.dragging) {
      const k = toCanvasPx(e).k
      setPlacement((p) => dragPlacement(p, (e.clientX - prev.x) * k, (e.clientY - prev.y) * k, backing))
    }
  }

  const onPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    pointers.current.delete(e.pointerId)
    // after a pinch the remaining finger continues as a drag
    gesture.current = { dragging: pointers.current.size === 1 && (gesture.current.dragging || !!gesture.current.pinch) }
  }

  const onKeyDown = (e: React.KeyboardEvent) => {
    const step = e.shiftKey ? 0.05 : 0.01
    const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key]
    if (!d) return
    e.preventDefault()
    setTouched(true)
    setPlacement((p) => ({ ...p, x: p.x + d[0]!, y: p.y + d[1]! }))
  }

  const reset = () => {
    setScene(DEFAULT_SCENE)
    setAspect(DEFAULT_ASPECT)
    setView('after')
    setTouched(false)
    setExportError(false)
  }
  const isDefault = scene === DEFAULT_SCENE && aspect === DEFAULT_ASPECT && view === 'after'

  const exportSize = sizeForAspect(ratio, EXPORT_LONG_SIDE)
  const download = async (format: ExportFormat) => {
    setBusy(true)
    setExportError(false)
    try {
      // full resolution, off-screen; the preview canvas is left alone
      const c = document.createElement('canvas')
      c.width = exportSize.width
      c.height = exportSize.height
      const ctx = c.getContext('2d')
      if (!ctx) throw new Error('no 2d context')
      renderScene(ctx, exportSize, sceneRef.current, data.assets)
      const blob = await canvasToBlob(c, MIME[format], format === 'webp' ? 0.92 : undefined)
      // name the file after what the browser really produced, never after what was asked for
      const actual = actualFormat(format, blob.type)
      if (format === 'webp' && actual !== 'webp') setWebp(false)
      downloadBlob(blob, exportFilename(own ? OWN_PHOTO_ID : manifest.sampleId, aspect, actual))
    } catch {
      setExportError(true)
    } finally {
      setBusy(false)
    }
  }

  const p = scene.placement
  const s = scene.shadow
  const pct = (v: number) => `${Math.round(v * 100)}%`
  const deg = (v: number) => `${Math.round(v)}°`

  return (
    <div className="flex flex-col gap-4">
      <OwnPhotoPanel result={own} onResult={onOwnResult} />
      {/* kept in the document (hidden) so tests can read the on-device cut-out's pixels */}
      {own && <div hidden ref={(el) => el?.replaceChildren(own.cutout.canvas)} />}
    <div className="grid gap-4 lg:grid-cols-[1fr_21rem]">
      <div className="flex min-w-0 flex-col gap-3">
        {own && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl border border-line px-3 py-2.5" data-testid="own-banner">
            <InferenceModeBadge mode="on-device" />
            <p className="min-w-0 flex-1 basis-56 text-sm leading-relaxed text-muted">{ui('own.banner')}</p>
            <button type="button" className="btn" onClick={() => onOwnResult(null)} data-testid="own-banner-back">
              {ui('own.backToSample')}
            </button>
          </div>
        )}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Segmented
            label={ui('view')}
            value={view}
            onChange={setView}
            options={[
              { value: 'before', label: ui('before') },
              { value: 'after', label: ui('after') },
            ]}
          />
          <ResetButton onClick={reset} disabled={isDefault} />
        </div>

        <div ref={wrapRef} className="flex w-full justify-center">
          <div className={`stage select-none ${view === 'after' ? '' : 'hidden'}`} style={{ width: box.width || undefined, height: box.height || undefined }}>
            <canvas
              ref={canvasRef}
              data-testid="studio-canvas"
              data-product-x={p.x.toFixed(4)}
              data-product-y={p.y.toFixed(4)}
              data-product-size={p.size.toFixed(4)}
              role="img"
              aria-label={ui('canvasLabel')}
              tabIndex={0}
              className="block h-full w-full select-none"
              // the canvas owns one- and two-finger gestures; the page scrolls everywhere else
              style={{ touchAction: 'none' }}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              onPointerCancel={onPointerUp}
              // no text selection / native drag-and-drop from a mouse drag over the canvas (it would
              // cancel the pointer); focus is kept for the arrow keys without scrolling the page
              onMouseDown={(e) => {
                e.preventDefault()
                e.currentTarget.focus({ preventScroll: true })
              }}
              onDragStart={(e) => e.preventDefault()}
              onKeyDown={onKeyDown}
            />
            {!touched && (
              <p className="pointer-events-none absolute left-1/2 top-3 -translate-x-1/2 whitespace-nowrap rounded-full bg-ink/85 px-4 py-2 text-sm backdrop-blur" data-testid="hint">
                {ui('dragHint')}
              </p>
            )}
          </div>
          {view === 'before' && (
            <figure className="stage" data-testid="before">
              <img
                src={data.original.src}
                alt={ui(own ? 'own.beforeAlt' : 'beforeAlt')}
                width={data.original.width}
                height={data.original.height}
                className="block h-auto w-auto max-w-full"
                style={{ maxHeight: `${MAX_STAGE_VH * 100}dvh` }}
                draggable={false}
              />
              <figcaption className="pointer-events-none absolute left-2 top-2 rounded-md bg-ink/75 px-2 py-0.5 text-xs">{ui(own ? 'own.beforeBadge' : 'beforeBadge')}</figcaption>
            </figure>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2" aria-live="polite">
          <button type="button" className="btn btn-primary" disabled={busy || view !== 'after'} onClick={() => void download('png')} data-testid="download-png">
            {ui('downloadPng')}
          </button>
          {webp && (
            <button type="button" className="btn" disabled={busy || view !== 'after'} onClick={() => void download('webp')} data-testid="download-webp">
              {ui('downloadWebp')}
            </button>
          )}
          <span className="text-xs text-faint" data-testid="export-size">
            {ui('exportSize', { w: exportSize.width, h: exportSize.height })}
          </span>
          {webp === false && (
            <span className="basis-full text-xs text-faint" data-testid="webp-unsupported">
              {ui('webpUnsupported')}
            </span>
          )}
          {exportError && (
            <span role="alert" className="basis-full text-xs text-danger">
              {ui('exportFailed')}
            </span>
          )}
        </div>
      </div>

      <div className="flex min-w-0 flex-col gap-4">
        <fieldset className="card flex min-w-0 flex-col gap-3 p-4" disabled={view !== 'after'}>
          <legend className="sr-only">{ui('background')}</legend>
          <span className="text-sm text-muted" aria-hidden>
            {ui('background')}
          </span>
          <div role="radiogroup" aria-label={ui('background')} className="grid grid-cols-3 gap-2 sm:grid-cols-4 lg:grid-cols-3">
            {BACKGROUND_IDS.map((id) => (
              <button
                key={id}
                type="button"
                role="radio"
                aria-checked={scene.background === id}
                data-testid={`bg-${id}`}
                onClick={() => setScene((sc) => ({ ...sc, background: id as BackgroundId }))}
                className="flex min-h-11 items-center gap-2 rounded-[10px] border border-line-strong px-2 text-left text-xs text-muted aria-checked:border-accent aria-checked:text-text"
              >
                <span aria-hidden className="h-6 w-6 shrink-0 rounded-md border border-line-strong" style={{ background: id === 'custom' ? scene.customColor : SWATCH[id] }} />
                <span className="truncate">{ui(`bg.${id}`)}</span>
              </button>
            ))}
          </div>
          <label className="flex min-h-11 items-center justify-between gap-3 text-sm text-muted">
            {ui('customColor')}
            <input
              type="color"
              value={scene.customColor}
              data-testid="custom-color"
              onChange={(e) => setScene((sc) => ({ ...sc, background: 'custom', customColor: e.target.value }))}
              className="h-11 w-16 cursor-pointer rounded-md border border-line-strong bg-raised p-1"
            />
          </label>
          <div className="flex flex-col gap-1.5">
            <span className="text-sm text-muted" aria-hidden>
              {ui('aspect')}
            </span>
            <Segmented label={ui('aspect')} value={aspect} onChange={setAspect} options={ASPECT_IDS.map((a) => ({ value: a, label: a }))} />
          </div>
        </fieldset>

        <fieldset className="card flex min-w-0 flex-col gap-3 p-4" disabled={view !== 'after'}>
          <legend className="sr-only">{ui('product')}</legend>
          <span className="text-sm text-muted" aria-hidden>
            {ui('product')}
          </span>
          <ParameterSlider label={ui('size')} value={p.size} min={SIZE_MIN} max={SIZE_MAX} step={0.01} onChange={(v) => setPlacement((q) => ({ ...q, size: v }))} format={pct} />
          <ParameterSlider label={ui('rotation')} value={p.rotation} min={-180} max={180} step={1} onChange={(v) => setPlacement((q) => ({ ...q, rotation: v }))} format={deg} />
        </fieldset>

        <fieldset className="card flex min-w-0 flex-col gap-3 p-4" disabled={view !== 'after'}>
          <legend className="sr-only">{ui('shadow')}</legend>
          <span className="text-sm text-muted" aria-hidden>
            {ui('shadow')}
          </span>
          <ParameterSlider label={ui('shadowStrength')} value={s.strength} min={0} max={1} step={0.01} onChange={(v) => setScene((sc) => ({ ...sc, shadow: { ...sc.shadow, strength: v } }))} format={pct} />
          <ParameterSlider label={ui('shadowAngle')} value={s.angle} min={0} max={360} step={1} onChange={(v) => setScene((sc) => ({ ...sc, shadow: { ...sc.shadow, angle: v } }))} format={deg} />
          <ParameterSlider label={ui('shadowBlur')} value={s.blur} min={0} max={1} step={0.01} onChange={(v) => setScene((sc) => ({ ...sc, shadow: { ...sc.shadow, blur: v } }))} format={pct} />
        </fieldset>

        <p className="text-xs leading-relaxed text-faint" data-testid="studio-note">
          {ui(own ? 'own.note' : 'note')}
        </p>
      </div>
    </div>
    </div>
  )
}
