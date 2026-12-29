import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { ParameterSlider, ResetButton, Segmented } from '@/components/Controls'
import { ImageStage } from '@/components/ImageStage'
import { ErrorState, LoadingState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import { fetchBinary } from '@/lib/assets'
import { ManifestError, typedArrayFor } from '@/lib/manifest'
import type { DemoProps } from '@/types/demo'
import {
  boxesByVolume,
  cellColor,
  containerEdges,
  EMPTY_COLOR,
  errorPoints,
  fillResult,
  formatCm,
  formatPercent,
  formatPoints,
  type Mode,
  OVER_COLOR,
  pickRect,
  pickRegion,
  rampColor,
  seenShare,
} from './fill'
import { HeightMapView, type MapLayer } from './HeightMapView'
import { sampleDataSchema, type SampleData } from './types'

const Volume3D = lazy(() => import('./Volume3D'))

type View = 'photo' | 'top' | '3d'

interface Loaded {
  meta: SampleData
  height: Uint16Array
  truth: Uint16Array
  seen: Uint8Array
  pixelHeight: Uint16Array
}

/** Reference carton for "how many more boxes", metres. */
const REF_BOX = [0.6, 0.4, 0.4] as const
const css = (c: readonly number[], a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('load-rate')
  const [data, setData] = useState<Loaded | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [mode, setMode] = useState<Mode>('volume')
  const [view, setView] = useState<View>('photo')
  const [limit, setLimit] = useState<number | null>(null)
  const [threshold, setThreshold] = useState<number | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const [tint, setTint] = useState(true)
  const [layer, setLayer] = useState<MapLayer>('estimate')
  const [showTruth, setShowTruth] = useState(false)
  const overlayRef = useRef<HTMLCanvasElement>(null)

  const width = manifest?.conventions.imageWidth ?? 1
  const height = manifest?.conventions.imageHeight ?? 1
  const imageUrl = manifest?.assets.image ? assetBase + manifest.assets.image.path : null

  useEffect(() => {
    if (!manifest) return
    const ac = new AbortController()
    ;(async () => {
      const meta = sampleDataSchema.parse(manifest.data)
      const { height: hEntry, truthHeight: tEntry, seen: sEntry, pixelHeight: pEntry } = manifest.assets
      if (!hEntry || !tEntry || !sEntry || !pEntry) throw new ManifestError('manifest lacks the height maps')
      const [hBuf, tBuf, sBuf, pBuf] = await Promise.all([hEntry, tEntry, sEntry, pEntry].map((e) => fetchBinary(assetBase + e.path, ac.signal)))
      const h = typedArrayFor(hEntry, hBuf!)
      const t = typedArrayFor(tEntry, tBuf!)
      const s = typedArrayFor(sEntry, sBuf!)
      const p = typedArrayFor(pEntry, pBuf!)
      const cells = meta.grid.nx * meta.grid.ny
      if (!(h instanceof Uint16Array) || !(t instanceof Uint16Array) || !(s instanceof Uint8Array) || !(p instanceof Uint16Array)) throw new ManifestError('height maps have the wrong type')
      if (h.length !== cells || t.length !== cells || s.length !== cells) throw new ManifestError('height maps do not match the grid')
      if (p.length !== meta.pixelHeight.width * meta.pixelHeight.height) throw new ManifestError('pixel heights do not match their size')
      setData({ meta, height: h, truth: t, seen: s, pixelHeight: p })
    })().catch((e: unknown) => {
      if (!ac.signal.aborted) setError(e instanceof Error ? e.message : String(e))
    })
    return () => ac.abort()
  }, [manifest, assetBase, attempt])

  const meta = data?.meta
  const maxLimit = meta?.container.limit ?? 1
  const lim = limit ?? maxLimit
  const thr = threshold ?? meta?.floorThreshold ?? 0.05
  const cell = meta?.container.cell ?? 1

  const est = useMemo(() => (data ? fillResult(data.height, cell, mode, lim, thr) : null), [data, cell, mode, lim, thr])
  const truth = useMemo(() => (data ? fillResult(data.truth, cell, mode, lim, thr) : null), [data, cell, mode, lim, thr])
  const seen = useMemo(() => (data ? seenShare(data.seen) : 0), [data])
  const polygons = useMemo(() => meta?.segments.map((s) => s.polygon) ?? [], [meta])
  const rects = useMemo(() => meta?.segments.map((s) => s.est) ?? [], [meta])
  const edges = useMemo(() => (meta ? containerEdges(meta.projection, meta.container.length, meta.container.width, lim) : []), [meta, lim])

  // Photo overlay: every pixel coloured by its measured height (free floor / cargo / above the limit).
  useEffect(() => {
    const canvas = overlayRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx || !data || view !== 'photo') return
    const { width: pw, height: ph, noData } = data.meta.pixelHeight
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    if (!tint) return
    const img = new ImageData(pw, ph)
    for (let i = 0; i < data.pixelHeight.length; i++) {
      const v = data.pixelHeight[i]!
      if (v === noData) continue
      const m = v / 1000
      const [r, g, b] = cellColor(m, thr, lim)
      img.data[4 * i] = r
      img.data[4 * i + 1] = g
      img.data[4 * i + 2] = b
      img.data[4 * i + 3] = m <= thr ? 95 : m > lim + 0.03 ? 165 : 110
    }
    const small = document.createElement('canvas')
    small.width = pw
    small.height = ph
    small.getContext('2d')?.putImageData(img, 0, 0)
    ctx.imageSmoothingEnabled = true
    ctx.drawImage(small, 0, 0, canvas.width, canvas.height)
  }, [data, view, tint, thr, lim])

  if (!manifest) return null
  if (error)
    return (
      <ErrorState
        detail={error}
        onRetry={() => {
          setError(null)
          setAttempt((a) => a + 1)
        }}
      />
    )
  if (!data || !meta || !est || !truth || !imageUrl) return <LoadingState />

  const err = errorPoints(est.fill, truth.fill)
  const sel = selected !== null ? meta.segments[selected] : undefined
  const unit = mode === 'volume' ? 'm³' : 'm²'
  const changed = limit !== null || threshold !== null || mode !== 'volume' || selected !== null || !tint || layer !== 'estimate' || showTruth
  const reset = () => {
    setLimit(null)
    setThreshold(null)
    setMode('volume')
    setSelected(null)
    setTint(true)
    setLayer('estimate')
    setShowTruth(false)
  }
  const toggle = 'btn aria-pressed:border-accent aria-pressed:text-accent'

  return (
    <div className="flex flex-col gap-4">
      {/* ------------------------------------------------ headline number */}
      <section className="card flex flex-col gap-2.5 p-4" aria-live="polite" data-testid="result">
        <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-2">
          <div className="flex flex-col">
            <span className="text-xs text-faint">{ui(mode === 'volume' ? 'fillVolume' : 'fillFloor')}</span>
            <span className="font-mono text-4xl font-semibold leading-none tabular-nums sm:text-5xl">
              <span data-testid="fill-value">{formatPercent(est.fill)}</span>
              <span className="ml-1 text-xl font-normal text-muted">%</span>
            </span>
          </div>
          <Segmented<Mode>
            label={ui('modeLabel')}
            value={mode}
            onChange={setMode}
            options={[
              { value: 'volume', label: ui('modeVolume') },
              { value: 'floor', label: ui('modeFloor') },
            ]}
          />
        </div>
        <div className="relative h-3 w-full overflow-hidden rounded-full bg-raised" role="img" aria-label={ui('barLabel', { est: formatPercent(est.fill), truth: formatPercent(truth.fill) })}>
          <div className="h-full rounded-full bg-accent" style={{ width: `${Math.min(100, est.fill * 100)}%` }} />
          <div className="absolute top-0 h-full w-0.5 bg-text" style={{ left: `calc(${Math.min(100, truth.fill * 100)}% - 1px)` }} data-testid="truth-marker" />
        </div>
        <p className="text-sm text-muted" data-testid="truth-line">
          {ui('truth')} <span className="font-mono text-text" data-testid="truth-value">{formatPercent(truth.fill)}</span> %
          <span className="mx-2 text-faint">/</span>
          {ui('error')} <span className={`font-mono ${Math.abs(err) <= 3 ? 'text-positive' : 'text-warn'}`} data-testid="error-value">{formatPoints(err)}</span> {ui('points')}
          <span className="ml-2 text-xs text-faint">{ui('truthNote')}</span>
        </p>
      </section>

      {/* ------------------------------------------------ views */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Segmented<View>
          label={ui('viewLabel')}
          value={view}
          onChange={setView}
          options={[
            { value: 'photo', label: ui('viewPhoto') },
            { value: 'top', label: ui('viewTop') },
            { value: '3d', label: ui('view3d') },
          ]}
        />
        {view === 'photo' && (
          <button type="button" className={toggle} aria-pressed={tint} onClick={() => setTint((v) => !v)} data-testid="tint-toggle">
            {ui('tint')}
          </button>
        )}
        {view === 'top' && (
          <Segmented<MapLayer>
            label={ui('layerLabel')}
            value={layer}
            onChange={setLayer}
            options={[
              { value: 'estimate', label: ui('layerEstimate') },
              { value: 'truth', label: ui('layerTruth') },
              { value: 'diff', label: ui('layerDiff') },
            ]}
          />
        )}
        {view === '3d' && (
          <button type="button" className={toggle} aria-pressed={showTruth} onClick={() => setShowTruth((v) => !v)} data-testid="truth-toggle">
            {ui('truthBoxes')}
          </button>
        )}
      </div>

      {view === 'photo' && (
        <ImageStage
          width={width}
          height={height}
          label={ui('photoLabel')}
          onTap={(x, y) => setSelected(pickRegion(polygons, x, y))}
        >
          <img src={imageUrl} alt="" draggable={false} />
          <canvas ref={overlayRef} width={width / 2} height={height / 2} data-testid="overlay" />
          <svg viewBox={`0 0 ${width} ${height}`} aria-hidden="true" data-testid="photo-svg">
            {edges.map((e, i) => (
              <line
                key={i}
                x1={e.a[0]}
                y1={e.a[1]}
                x2={e.b[0]}
                y2={e.b[1]}
                stroke={css(EMPTY_COLOR, e.kind === 'floor' ? 0.9 : 0.75)}
                strokeWidth={width / 420}
                strokeDasharray={e.kind === 'floor' ? undefined : `${width / 90} ${width / 130}`}
              />
            ))}
            {sel && <polygon points={pairs(sel.polygon)} fill="rgba(255,255,255,0.16)" stroke="#ffffff" strokeWidth={width / 300} strokeLinejoin="round" data-testid="selected-outline" />}
          </svg>
        </ImageStage>
      )}
      {view === 'top' && (
        <HeightMapView
          layer={layer}
          height={data.height}
          truth={data.truth}
          seen={data.seen}
          nx={meta.grid.nx}
          ny={meta.grid.ny}
          cell={cell}
          limit={lim}
          threshold={thr}
          rects={rects}
          selected={selected}
          onPick={(x, y) => setSelected(pickRect(rects, x, y))}
          label={ui('topLabel')}
        />
      )}
      {view === '3d' && (
        <Suspense fallback={<LoadingState />}>
          <Volume3D
            height={data.height}
            nx={meta.grid.nx}
            ny={meta.grid.ny}
            cell={cell}
            length={meta.container.length}
            width={meta.container.width}
            limit={lim}
            maxLimit={maxLimit}
            threshold={thr}
            truthBoxes={meta.truth.boxes}
            showTruth={showTruth}
            label={ui('label3d')}
            text={{ loading: ui('loading3d'), noWebgl: ui('noWebgl') }}
          />
        </Suspense>
      )}

      {/* ------------------------------------------------ legend + hint */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted" data-testid="legend">
        {view === 'top' && layer === 'diff' ? (
          <>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-3 w-3 rounded-sm" style={{ background: css(OVER_COLOR) }} />
              {ui('legendOver')}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-3 w-3 rounded-sm" style={{ background: 'rgb(96,165,250)' }} />
              {ui('legendUnder')}
            </span>
          </>
        ) : (
          <>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-3 w-3 rounded-sm" style={{ background: css(EMPTY_COLOR, 0.55) }} />
              {ui('legendEmpty')}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-3 w-14 rounded-sm" style={{ background: `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map((t) => css(rampColor(t))).join(',')})` }} />
              {ui('legendCargo', { limit: lim.toFixed(2) })}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-3 w-3 rounded-sm" style={{ background: css(OVER_COLOR) }} />
              {ui('legendAbove')}
            </span>
            {view === 'top' && layer === 'estimate' && <span>{ui('legendUnseen', { seen: formatPercent(seen) })}</span>}
          </>
        )}
      </div>
      <p className="text-sm text-muted" data-testid="hint">
        {ui(view === 'photo' ? 'hintPhoto' : view === 'top' ? 'hintTop' : 'hint3d')}
      </p>

      {/* ------------------------------------------------ selected carton */}
      {sel && (
        <section className="card flex flex-col gap-2 p-4 text-sm" data-testid="carton">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-medium">{ui('cartonTitle')}</h3>
            <button type="button" className="btn" onClick={() => setSelected(null)}>
              {ui('cartonClose')}
            </button>
          </div>
          <dl className="grid grid-cols-[auto_1fr_1fr] gap-x-4 gap-y-1">
            <dt />
            <dd className="text-xs text-faint">{ui('cartonSize')}</dd>
            <dd className="text-xs text-faint">{ui('cartonTop')}</dd>
            <dt className="text-muted">{ui('cartonEst')}</dt>
            <dd className="font-mono tabular-nums" data-testid="carton-est">
              {formatCm(sel.est.l)} × {formatCm(sel.est.w)} cm
            </dd>
            <dd className="font-mono tabular-nums">{formatCm(sel.est.top)} cm</dd>
            {sel.truth && (
              <>
                <dt className="text-muted">{ui('cartonTruth')}</dt>
                <dd className="font-mono tabular-nums" data-testid="carton-truth">
                  {formatCm(sel.truth.l)} × {formatCm(sel.truth.w)} cm
                </dd>
                <dd className="font-mono tabular-nums">{formatCm(sel.truth.top)} cm</dd>
              </>
            )}
          </dl>
          <p className="text-xs text-faint">{ui(sel.truth ? 'cartonNote' : 'cartonNoTruth')}</p>
        </section>
      )}

      {/* ------------------------------------------------ controls */}
      <section className="card flex flex-col gap-4 p-4">
        <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-sm sm:grid-cols-4">
          <div>
            <dt className="text-xs text-faint">{ui('used')}</dt>
            <dd className="font-mono tabular-nums" data-testid="used-value">
              {est.used.toFixed(2)} {unit}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-faint">{ui('free')}</dt>
            <dd className="font-mono tabular-nums" data-testid="free-value">
              {est.free.toFixed(2)} {unit}
            </dd>
          </div>
          {mode === 'volume' && (
            <div className="col-span-2">
              <dt className="text-xs text-faint">{ui('boxes', { l: REF_BOX[0] * 100, w: REF_BOX[1] * 100, h: REF_BOX[2] * 100 })}</dt>
              <dd className="font-mono tabular-nums" data-testid="boxes-value">
                {ui('boxesValue', { n: boxesByVolume(est.free, REF_BOX) })}
              </dd>
            </div>
          )}
        </dl>
        {mode === 'volume' ? (
          <ParameterSlider label={ui('limit')} value={lim} min={0.5} max={maxLimit} step={0.05} onChange={setLimit} format={(v) => `${v.toFixed(2)} m`} />
        ) : (
          <ParameterSlider label={ui('threshold')} value={thr} min={0.02} max={0.5} step={0.01} onChange={setThreshold} format={(v) => `${Math.round(v * 100)} cm`} />
        )}
        <p className="text-xs text-faint">{ui(mode === 'volume' ? 'limitNote' : 'thresholdNote')}</p>
        <div>
          <ResetButton onClick={reset} disabled={!changed} />
        </div>
      </section>

      {/* ------------------------------------------------ what is AI, what is geometry, how accurate */}
      <section className="grid gap-3 text-sm sm:grid-cols-3" data-testid="ai-vs-geometry">
        <div className="card p-4">
          <h3 className="eyebrow mb-1">{ui('geoTitle')}</h3>
          <p className="text-muted">{ui('geoBody', { cameras: meta.cameras.filter((c) => c.role === 'measure').length })}</p>
        </div>
        <div className="card p-4">
          <h3 className="eyebrow mb-1">{ui('aiTitle')}</h3>
          <p className="text-muted">{ui('aiBody', { n: meta.segments.length })}</p>
        </div>
        <div className="card p-4">
          <h3 className="eyebrow mb-1">{ui('accTitle')}</h3>
          <p className="text-muted" data-testid="accuracy">
            {ui('accBody', { scenes: meta.evaluation.scenes, mean: meta.evaluation.meanAbsErrorPt.toFixed(1), max: meta.evaluation.maxAbsErrorPt.toFixed(1) })}
          </p>
        </div>
      </section>
    </div>
  )
}

function pairs(flat: number[]): string {
  const out: string[] = []
  for (let i = 0; i + 1 < flat.length; i += 2) out.push(`${flat[i]},${flat[i + 1]}`)
  return out.join(' ')
}
