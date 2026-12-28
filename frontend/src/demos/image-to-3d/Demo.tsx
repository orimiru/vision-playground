import { lazy, Suspense, useRef, useState } from 'react'
import { FullscreenButton, ParameterSlider, ResetButton, Segmented } from '@/components/Controls'
import { ErrorState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import type { DemoProps } from '@/types/demo'
import { sampleDataSchema } from './types'
import { formatCount, reductionPercent, VIEW_MODES, viewModeConfig, type ViewMode } from './viewer-logic'

// three.js is only downloaded when this demo is opened.
const Viewer3D = lazy(() => import('./Viewer3D'))

const DEFAULT_LIGHT = 40

function CountRow({ label, before, after, lang, testid }: { label: string; before: number; after: number; lang: string; testid: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <span className="text-sm text-muted">{label}</span>
      <span className="font-mono text-sm tabular-nums">
        <span className="text-faint">{formatCount(before, lang)}</span>
        <span aria-hidden="true" className="mx-1.5 text-faint">
          →
        </span>
        <span className="text-base font-semibold text-text" data-testid={testid}>
          {formatCount(after, lang)}
        </span>
      </span>
    </div>
  )
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('image-to-3d')
  const stage = useRef<HTMLDivElement>(null)
  const [mode, setMode] = useState<ViewMode>('textured')
  const [autoRotate, setAutoRotate] = useState(false)
  const [light, setLight] = useState(DEFAULT_LIGHT)
  const [resetSignal, setResetSignal] = useState(0)
  const [photo, setPhoto] = useState<'input' | 'cutout'>('input')
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  if (!manifest) return null
  const parsed = sampleDataSchema.safeParse(manifest.data)
  const { model, points, colors, input, cutout } = manifest.assets
  if (!parsed.success || !model || !points || !colors || !input || !cutout) {
    return <ErrorState detail={parsed.success ? 'manifest lacks model/points/colors/input/cutout' : parsed.error.message} />
  }
  if (error) {
    return (
      <ErrorState
        detail={error}
        onRetry={() => {
          setError(null)
          setAttempt((n) => n + 1)
        }}
      />
    )
  }
  const data = parsed.data
  const width = manifest.conventions.imageWidth ?? 1
  const height = manifest.conventions.imageHeight ?? 1
  const lit = viewModeConfig(mode).lit

  const reset = () => {
    setMode('textured')
    setAutoRotate(false)
    setLight(DEFAULT_LIGHT)
    setResetSignal((n) => n + 1)
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="grid items-start gap-3 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <figure className="flex flex-col gap-2">
          <figcaption className="flex items-center justify-between gap-2">
            <span className="eyebrow">{ui('inputLabel')}</span>
            <Segmented
              label={ui('photoToggle')}
              value={photo}
              onChange={setPhoto}
              options={[
                { value: 'input', label: ui('photoOriginal') },
                { value: 'cutout', label: ui('photoCutout') },
              ]}
            />
          </figcaption>
          <div
            className="stage mx-auto w-full"
            style={{
              aspectRatio: `${width} / ${height}`,
              maxHeight: '34dvh',
              maxWidth: `calc(34dvh * ${width / height})`,
              // checkerboard behind the cut-out so transparency is visible
              ...(photo === 'cutout' ? { background: 'repeating-conic-gradient(#1b1e23 0% 25%, #101215 0% 50%) 0 0 / 20px 20px' } : {}),
            }}
          >
            <img
              src={assetBase + (photo === 'input' ? input.path : cutout.path)}
              alt={ui(photo === 'input' ? 'photoAlt' : 'cutoutAlt')}
              width={width}
              height={height}
              draggable={false}
              className="absolute inset-0 h-full w-full object-contain"
              data-testid="input-photo"
              data-kind={photo}
            />
          </div>
        </figure>

        <div className="flex flex-col gap-2">
          <div className="flex min-h-12 items-center justify-between gap-2">
            <span className="eyebrow">{ui('resultLabel')}</span>
            <span className="text-xs text-faint">{ui('generatedIn', { sec: data.generation.timingSec.totalSec.toFixed(0) })}</span>
          </div>
          {/* Height-capped so there is always page left to scroll with one finger. */}
          <div
            ref={stage}
            className="stage mx-auto aspect-square max-h-[62dvh] w-full max-w-[62dvh] lg:aspect-[4/3] lg:max-w-none [&:fullscreen]:aspect-auto [&:fullscreen]:h-screen [&:fullscreen]:max-h-none [&:fullscreen]:w-screen [&:fullscreen]:max-w-none [&:fullscreen]:rounded-none"
            data-testid="viewer-stage"
          >
            <Suspense fallback={<p className="absolute inset-0 flex animate-pulse items-center justify-center text-sm text-faint">{ui('loading3d')}</p>}>
              <Viewer3D
                key={attempt}
                glbUrl={assetBase + model.path}
                pointsUrl={assetBase + points.path}
                colorsUrl={assetBase + colors.path}
                pointCount={data.pointCount}
                pointHalfExtent={data.pointHalfExtent}
                inputView={data.inputView}
                mode={mode}
                autoRotate={autoRotate}
                lightAzimuth={light}
                resetSignal={resetSignal}
                label={ui('viewerLabel')}
                text={{
                  loading: ui('loading3d'),
                  noWebgl: ui('noWebgl'),
                  contextLost: ui('contextLost'),
                  reload: ui('reload3d'),
                  zoomIn: ui('zoomIn'),
                  zoomOut: ui('zoomOut'),
                  gestureHint: ui('gestureHint'),
                }}
                onError={setError}
              />
            </Suspense>
          </div>
          <p className="rounded-lg border border-warn/30 bg-warn/5 px-3 py-2 text-xs leading-relaxed text-muted" data-testid="guess-note">
            {ui('guessNote')}
          </p>
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="card flex flex-col gap-4 p-4">
          <div className="flex flex-col gap-1.5">
            <span className="text-sm text-muted">{ui('viewMode')}</span>
            <div className="-mx-1 overflow-x-auto px-1">
              <Segmented label={ui('viewMode')} value={mode} onChange={setMode} options={VIEW_MODES.map((m) => ({ value: m, label: ui(`mode.${m}`) }))} />
            </div>
            <span className="text-xs text-faint">{ui(`modeHint.${mode}`)}</span>
          </div>
          <div className={lit ? '' : 'opacity-40'}>
            <ParameterSlider label={ui('light')} value={light} min={0} max={360} step={5} onChange={setLight} format={(v) => `${v}°`} />
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn" aria-pressed={autoRotate} onClick={() => setAutoRotate((v) => !v)} data-testid="autorotate">
              {ui('autoRotate')}
            </button>
            <ResetButton onClick={reset} />
            <FullscreenButton target={stage} />
          </div>
        </div>

        <div className="card flex flex-col gap-2 p-4" data-testid="mesh-stats">
          <span className="text-sm text-muted">{ui('statsTitle')}</span>
          <CountRow label={ui('faces')} before={data.stats.raw.faces} after={data.exportedFaces} lang={ui.lang} testid="stat-faces" />
          <CountRow label={ui('vertices')} before={data.stats.raw.vertices} after={data.exportedVertices} lang={ui.lang} testid="stat-vertices" />
          <p className="text-xs leading-relaxed text-faint">
            {ui('statsNote', {
              percent: reductionPercent(data.stats.raw.faces, data.exportedFaces),
              mb: ((model.bytes ?? 0) / 1e6).toFixed(1),
              floaters: data.floaters.components - data.floaters.componentsKept,
            })}
          </p>
        </div>
      </div>
    </div>
  )
}
