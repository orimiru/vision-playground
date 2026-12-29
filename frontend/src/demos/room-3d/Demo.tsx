import { lazy, Suspense, useMemo, useRef, useState } from 'react'
import { ResetButton, Segmented } from '@/components/Controls'
import { ErrorState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import type { DemoProps } from '@/types/demo'
import { formatCount, formatMetres, nearestPhoto, pathMap, type PathCamera } from './splat-logic'
import type { ViewerHandle, ViewerState, ViewMode } from './SplatViewer'
import { sampleDataSchema } from './types'

// three.js is only downloaded when this demo is opened.
const SplatViewer = lazy(() => import('./SplatViewer'))

const MAP = 132

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('room-3d')
  const viewer = useRef<ViewerHandle>(null)
  const [mode, setMode] = useState<ViewMode>('walk')
  const [state, setState] = useState<ViewerState | null>(null)
  const [showPhoto, setShowPhoto] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  const parsed = useMemo(() => sampleDataSchema.safeParse(manifest?.data), [manifest])
  const cameras = useMemo<PathCamera[]>(() => (parsed.success ? parsed.data.cameras.map((c) => ({ p: c.p, q: c.q })) : []), [parsed])
  const map = useMemo(() => (cameras.length ? pathMap(cameras, MAP) : null), [cameras])

  if (!manifest) return null
  const { positions, scales, rotations, colors, depth } = manifest.assets
  if (!parsed.success || !positions || !scales || !rotations || !colors || !depth || !map) {
    return <ErrorState detail={parsed.success ? 'manifest lacks positions/scales/rotations/colors/depth' : parsed.error.message} />
  }
  if (error) {
    return (
      <ErrorState
        detail={error}
        onRetry={() => {
          setError(null)
          setState(null)
          setAttempt((n) => n + 1)
        }}
      />
    )
  }
  const data = parsed.data
  const photos = data.photos.flatMap((p) => {
    const asset = manifest.assets[p.asset]
    return asset ? [{ camera: p.camera, url: assetBase + asset.path }] : []
  })
  const start = Math.min(data.startCamera, data.cameras.length - 1)
  const s = state?.s ?? start
  const last = data.cameras.length - 1
  const near = nearestPhoto(
    photos.map((p) => p.camera),
    s,
  )
  const atPhoto = !!state?.aligned && near.exact && mode === 'walk'
  const overlay = atPhoto && showPhoto
  const here = map.at(s)
  const lang = ui.lang

  const goToPhoto = (camera: number) => {
    setMode('walk')
    viewer.current?.goTo(camera)
  }
  const reset = () => {
    setMode('walk')
    setShowPhoto(false)
    viewer.current?.reset()
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Segmented
            label={ui('viewMode')}
            value={mode}
            onChange={(m) => {
              setMode(m)
              setShowPhoto(false)
            }}
            options={[
              { value: 'walk', label: ui('mode.walk') },
              { value: 'overview', label: ui('mode.overview') },
            ]}
          />
          <span className="text-xs text-faint" data-testid="splat-count">
            {ui('splatCount', { count: formatCount(data.splats.count, lang), photos: formatCount(data.capture.photosUsed, lang) })}
          </span>
        </div>

        {/* 4:3 like the photos, and height-capped so there is always page left to scroll with one finger. */}
        <div className="stage mx-auto aspect-[4/3] max-h-[60dvh] w-full max-w-[80dvh]" data-testid="viewer-stage">
          <Suspense fallback={<p className="absolute inset-0 flex animate-pulse items-center justify-center text-sm text-faint">{ui('loading3d')}</p>}>
            <SplatViewer
              key={attempt}
              handle={viewer}
              urls={{ positions: assetBase + positions.path, scales: assetBase + scales.path, rotations: assetBase + rotations.path, colors: assetBase + colors.path }}
              meta={data.splats}
              cameras={cameras}
              fovYDeg={data.camera.fovYDeg}
              extent={data.extentM}
              mode={mode}
              startCamera={start}
              label={ui('viewerLabel')}
              text={{
                loading: ui('loading3d'),
                noWebgl: ui('noWebgl'),
                contextLost: ui('contextLost'),
                reload: ui('reload3d'),
                zoomIn: ui('zoomIn'),
                zoomOut: ui('zoomOut'),
                hintWalk: ui('hintWalk'),
                hintOverview: ui('hintOverview'),
              }}
              onState={setState}
              onError={setError}
            />
          </Suspense>
          {overlay && (
            <>
              <img src={photos[near.slot]!.url} alt={ui('photoAlt')} draggable={false} className="pointer-events-none absolute inset-0 h-full w-full object-fill" data-testid="photo-overlay" />
              <span className="pointer-events-none absolute left-2 top-2 rounded bg-black/70 px-2 py-1 text-[11px] text-white">{ui('overlayBadge')}</span>
            </>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            className={`btn shrink-0 ${state?.playing ? '' : 'btn-primary'}`}
            aria-pressed={!!state?.playing}
            disabled={!state || mode !== 'walk'}
            onClick={() => {
              setShowPhoto(false)
              viewer.current?.setPlaying(!state?.playing)
            }}
            data-testid="tour"
          >
            {state?.playing ? ui('pause') : ui('play')}
          </button>
          <label className="order-last flex min-h-11 min-w-0 basis-full items-center gap-2 text-xs text-muted sm:order-none sm:flex-1 sm:basis-0">
            <span className="sr-only">{ui('position')}</span>
            <input
              type="range"
              min={0}
              max={last}
              step={1}
              value={Math.round(s)}
              disabled={!state}
              onChange={(e) => {
                setShowPhoto(false)
                viewer.current?.setS(Number(e.target.value))
              }}
              className="w-full"
              aria-label={ui('position')}
              data-testid="path-slider"
            />
            <span className="shrink-0 font-mono tabular-nums" data-testid="path-readout">
              {Math.round(s) + 1}/{last + 1}
            </span>
          </label>
          <span className="ml-auto sm:ml-0">
            <ResetButton onClick={reset} />
          </span>
        </div>
      </div>

      <section className="card flex flex-col gap-3 p-4" aria-label={ui('photosTitle')}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-sm text-muted">{ui('photosTitle')}</span>
          <button type="button" className="btn" aria-pressed={overlay} disabled={!atPhoto} onClick={() => setShowPhoto((v) => !v)} data-testid="compare">
            {ui('compare')}
          </button>
        </div>
        <div className="-mx-1 flex gap-2 overflow-x-auto px-1 pb-1" data-testid="photo-strip">
          {photos.map((p, i) => (
            <button
              key={p.camera}
              type="button"
              onClick={() => goToPhoto(p.camera)}
              aria-label={ui('photoButton', { n: i + 1 })}
              aria-current={atPhoto && near.slot === i}
              className="relative h-[66px] w-[88px] shrink-0 overflow-hidden rounded-lg border border-line-strong aria-[current=true]:border-accent aria-[current=true]:outline aria-[current=true]:outline-2 aria-[current=true]:outline-accent"
              data-testid={`photo-${i}`}
            >
              <img src={p.url} alt="" loading="lazy" draggable={false} className="h-full w-full object-cover" />
            </button>
          ))}
        </div>
        <p className="text-xs leading-relaxed text-faint">{ui('photosHint', { shown: photos.length, used: data.capture.photosUsed })}</p>
      </section>

      <section className="flex flex-col gap-2" aria-label={ui('madeTitle')} data-testid="made-strip">
        <span className="eyebrow">{ui('madeTitle')}</span>
        <ol className="grid gap-3 md:grid-cols-3">
          <li className="card flex flex-col gap-2 p-4">
            <span className="text-sm font-medium">{ui('made.photos.title', { count: data.capture.photosUsed })}</span>
            <div className="flex gap-1.5">
              {[0, Math.floor(photos.length / 2), photos.length - 1].map((i) => (
                <img key={i} src={photos[i]!.url} alt="" loading="lazy" className="aspect-[4/3] w-1/3 rounded object-cover" />
              ))}
            </div>
            <p className="text-xs leading-relaxed text-muted">{ui('made.photos.body', { sec: Math.round(data.capture.durationSec), frames: formatCount(data.capture.sequenceFrames, lang), used: data.capture.photosUsed })}</p>
          </li>
          <li className="card flex flex-col gap-2 p-4">
            <span className="text-sm font-medium">{ui('made.measure.title')}</span>
            <div className="flex items-center gap-2">
              <img src={assetBase + depth.path} alt={ui('depthAlt')} loading="lazy" className="aspect-[4/3] w-1/2 rounded object-cover" />
              <svg viewBox={`0 0 ${MAP} ${MAP}`} className="aspect-square w-1/2 rounded bg-black/40" role="img" aria-label={ui('mapAlt')} data-testid="path-map">
                <polyline points={map.points} fill="none" stroke="#7dd3fc" strokeWidth="1.5" strokeLinejoin="round" />
                <circle cx={here[0]} cy={here[1]} r="4.5" fill="#fbbf24" />
              </svg>
            </div>
            <p className="text-xs leading-relaxed text-muted">{ui('made.measure.body', { metres: formatMetres(data.capture.pathLengthM, lang) })}</p>
          </li>
          <li className="card flex flex-col gap-2 p-4">
            <span className="text-sm font-medium">{ui('made.model.title', { count: formatCount(data.splats.count, lang) })}</span>
            <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs">
              <dt className="text-muted">{ui('stat.area')}</dt>
              <dd className="text-right font-mono tabular-nums" data-testid="stat-area">
                {formatMetres(data.extentM.width, lang)} × {formatMetres(data.extentM.depth, lang)} m
              </dd>
              <dt className="text-muted">{ui('stat.fit')}</dt>
              <dd className="text-right font-mono tabular-nums">{ui('stat.fitValue', { min: (data.fitting.timingSec.train / 60).toFixed(1) })}</dd>
              <dt className="text-muted">{ui('stat.depthError')}</dt>
              <dd className="text-right font-mono tabular-nums" data-testid="stat-depth">
                {data.quality.heldOutDepthErrorCm.toFixed(1)} cm
              </dd>
              <dt className="text-muted">{ui('stat.size')}</dt>
              <dd className="text-right font-mono tabular-nums">{(((positions.bytes ?? 0) + (scales.bytes ?? 0) + (rotations.bytes ?? 0) + (colors.bytes ?? 0)) / 1e6).toFixed(1)} MB</dd>
            </dl>
            <p className="text-xs leading-relaxed text-muted">{ui('made.model.body', { held: data.capture.photosHeldOut })}</p>
          </li>
        </ol>
      </section>

      <p className="rounded-lg border border-warn/30 bg-warn/5 px-3 py-2 text-xs leading-relaxed text-muted" data-testid="limits-note">
        {ui('limitsNote')}
      </p>
    </div>
  )
}
