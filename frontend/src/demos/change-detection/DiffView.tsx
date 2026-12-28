import { useEffect, useMemo, useRef, useState } from 'react'
import { ParameterSlider, ResetButton, Segmented, Stat } from '@/components/Controls'
import { ImageStage } from '@/components/ImageStage'
import { useDemoText } from '@/hooks/useDemoText'
import { DEMO_ID, KIND_COLOR, type Urls } from './constants'
import { KindBadge, ToggleButton } from './parts'
import { extractRegions, inheritKinds, renderHeat } from './regions'
import type { Method, SampleData } from './types'

type Base = 'before' | 'after'
const MAX_LISTED = 30

export function DiffView({ urls, data, maps }: { urls: Urls; data: SampleData; maps: Record<Method, Uint8Array> }) {
  const ui = useDemoText(DEMO_ID)
  const [width, height] = data.imageSize
  const [mapW, mapH] = data.mapSize
  const defaults = useMemo(() => ({ rgb: data.methods.rgb.defaultThreshold, feature: data.methods.feature.defaultThreshold }), [data])
  const [method, setMethod] = useState<Method>('feature')
  const [thresholds, setThresholds] = useState(defaults)
  const [base, setBase] = useState<Base>('after')
  const [heat, setHeat] = useState(true)
  const [selected, setSelected] = useState<number | null>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)

  // Thresholding + connected components run here, in the browser, on every slider move.
  const regions = useMemo(() => {
    const live = { rgb: [], feature: [] } as Record<Method, ReturnType<typeof inheritKinds>>
    for (const m of ['rgb', 'feature'] as const) {
      live[m] = inheritKinds(extractRegions(maps[m], mapW, mapH, thresholds[m], data.methods[m].minArea, data.mapScale), data.methods[m].regions)
    }
    return live
  }, [maps, mapW, mapH, thresholds, data])
  const current = regions[method]

  useEffect(() => {
    const ctx = canvasRef.current?.getContext('2d')
    if (!ctx) return
    if (!heat) {
      ctx.clearRect(0, 0, mapW, mapH)
      return
    }
    const img = ctx.createImageData(mapW, mapH)
    renderHeat(maps[method], thresholds[method], img.data)
    ctx.putImageData(img, 0, 0)
  }, [maps, method, thresholds, heat, mapW, mapH])

  const reset = () => {
    setThresholds(defaults)
    setMethod('feature')
    setBase('after')
    setHeat(true)
    setSelected(null)
  }
  const stroke = Math.max(2, width / 320)

  return (
    <div className="flex flex-col gap-3">
      <div ref={stageRef} className="scroll-mt-4">
        <ImageStage width={width} height={height} label={ui('diffStageLabel')}>
          <img src={base === 'before' ? urls.before : urls.afterAligned} alt="" draggable={false} />
          <canvas ref={canvasRef} width={mapW} height={mapH} className="pointer-events-none" data-testid="heat-canvas" />
          <svg viewBox={`0 0 ${width} ${height}`} className="pointer-events-none" aria-hidden="true">
            {current.map((r, i) => (
              <rect
                key={`${r.bbox.join('-')}`}
                x={r.bbox[0]}
                y={r.bbox[1]}
                width={r.bbox[2]}
                height={r.bbox[3]}
                rx={stroke * 2}
                fill={i === selected ? KIND_COLOR[r.kind] : 'none'}
                fillOpacity={0.22}
                stroke={KIND_COLOR[r.kind]}
                strokeWidth={i === selected ? stroke * 2.2 : stroke}
              />
            ))}
          </svg>
        </ImageStage>
      </div>

      <div className="card flex flex-col gap-4 p-4">
        <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
          <Stat label={ui('regionCount')} value={<span data-testid="region-count">{current.length}</span>} unit={ui('places')} />
          <div className="flex gap-6 text-sm text-muted">
            <span data-testid="count-rgb">
              {ui('methodRgb')}: <span className="font-mono text-text">{regions.rgb.length}</span>
            </span>
            <span data-testid="count-feature">
              {ui('methodFeature')}: <span className="font-mono text-text">{regions.feature.length}</span>
            </span>
          </div>
        </div>
        <div className="flex flex-wrap gap-3">
          <Segmented
            label={ui('method')}
            value={method}
            onChange={(m) => {
              setMethod(m)
              setSelected(null)
            }}
            options={[
              { value: 'feature', label: ui('methodFeature') },
              { value: 'rgb', label: ui('methodRgb') },
            ]}
          />
          <Segmented
            label={ui('baseImage')}
            value={base}
            onChange={setBase}
            options={[
              { value: 'before', label: ui('before') },
              { value: 'after', label: ui('after') },
            ]}
          />
        </div>
        <p className="text-sm text-muted">{ui(method === 'feature' ? 'methodFeatureHint' : 'methodRgbHint')}</p>
        <ParameterSlider
          label={ui('threshold')}
          value={thresholds[method]}
          min={8}
          max={250}
          step={2}
          onChange={(v) => {
            setThresholds((t) => ({ ...t, [method]: v }))
            setSelected(null)
          }}
          format={(v) => `${Math.round((v / 255) * 100)}%`}
        />
        <div className="flex flex-wrap gap-2">
          <ToggleButton pressed={heat} onChange={setHeat} testId="heat-toggle">
            {ui('heatmap')}
          </ToggleButton>
          <ResetButton onClick={reset} />
        </div>
      </div>

      <div>
        <h3 className="text-sm font-medium">{ui('regionList')}</h3>
        <p className="mt-1 text-xs text-faint">{ui('kindNote')}</p>
        {current.length === 0 ? (
          <p className="mt-3 text-sm text-muted" data-testid="no-regions">
            {ui('noRegions')}
          </p>
        ) : (
          <ul className="mt-2 grid gap-2 sm:grid-cols-2" data-testid="region-list">
            {current.slice(0, MAX_LISTED).map((r, i) => (
              <li key={`${r.bbox.join('-')}`}>
                <button
                  type="button"
                  aria-pressed={i === selected}
                  onClick={() => {
                    setSelected(i === selected ? null : i)
                    stageRef.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
                  }}
                  className="flex min-h-11 w-full items-center gap-3 rounded-xl border border-line px-3 text-left text-sm aria-pressed:border-accent"
                >
                  <span className="font-mono text-faint">{String(i + 1).padStart(2, '0')}</span>
                  <KindBadge kind={r.kind} />
                  <span className="ml-auto font-mono text-xs text-muted">
                    {ui('areaShare', { pct: ((r.area / (width * height)) * 100).toFixed(1) })} · {ui('strength', { pct: Math.round(r.score * 100) })}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  )
}
