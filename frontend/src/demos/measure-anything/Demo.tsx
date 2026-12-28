import { lazy, Suspense, useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { ResetButton, Segmented } from '@/components/Controls'
import { clientToImage, ImageStage } from '@/components/ImageStage'
import { ErrorState, LoadingState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import { fetchBinary } from '@/lib/assets'
import { ManifestError, typedArrayFor, type Manifest } from '@/lib/manifest'
import type { DemoProps } from '@/types/demo'
import type { Vec2, Vec3 } from './geometry'
import { FloatingLoupe, LOUPE_SIZE, LoupeCanvas } from './Loupe'
import {
  canFinish,
  canUndo,
  evaluate,
  initialState,
  lastPoint,
  matchReference,
  reducer,
  referenceTolerancePx,
  resolveTap,
  TOOLS,
  valueInReferenceUnits,
  type MeasuredPoint,
  type MeasureResult,
  type Rejection,
  type Scene,
  type Tool,
} from './measure'
import { MeasureOverlay, type Shape } from './MeasureOverlay'
import type { Shape3d } from './PointCloudView'
import { sampleDataSchema, type Reference, type SampleData } from './types'
import { formatArea, formatErrorPct, formatLength, formatted, UNITS, type Formatted, type Unit } from './units'

const PointCloudView = lazy(() => import('./PointCloudView'))

type View = 'photo' | 'top' | '3d'

interface Loaded {
  data: SampleData
  scene: Scene
}

interface Item {
  key: string
  id?: number
  tool: Tool
  points: MeasuredPoint[]
  result: MeasureResult | null
  active: boolean
  reference?: Reference
}

interface Hover {
  left: number
  top: number
  x: number
  y: number
  span: number
  touch: boolean
  boundsWidth: number
}

function resultValue(result: MeasureResult, unit: Unit): Formatted | null {
  if (result.kind === 'length') return formatLength(result.metres, unit)
  if (result.kind === 'area') return formatArea(result.squareMetres, unit)
  return null
}

function referenceValue(ref: Reference, value: number, unit: Unit): string {
  return formatted(ref.kind === 'area' ? formatArea(value / 1e6, unit) : formatLength(value / 1000, unit))
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (!manifest) return
    const ac = new AbortController()
    ;(async () => {
      const parsed = sampleDataSchema.safeParse(manifest.data)
      if (!parsed.success) throw new ManifestError(`manifest.data: ${parsed.error.issues[0]?.path.join('.')} ${parsed.error.issues[0]?.message}`)
      const data = parsed.data
      const width = manifest.conventions.imageWidth
      const height = manifest.conventions.imageHeight
      if (!width || !height || !manifest.assets.image) throw new ManifestError('manifest lacks the image or its size')
      if (data.mode === 'planar') {
        if (!manifest.assets.topView) throw new ManifestError('manifest lacks the top view')
        setLoaded({ data, scene: { mode: 'planar', width, height, homography: data.homography, planePolygon: data.planePolygon } })
        return
      }
      const entry = manifest.assets.depth
      if (!entry || !manifest.assets.depthPreview || !manifest.assets.points || !manifest.assets.pointColors) throw new ManifestError('manifest lacks depth assets')
      const depth = typedArrayFor(entry, await fetchBinary(assetBase + entry.path, ac.signal))
      if (!(depth instanceof Uint16Array) || data.depth.width !== width || data.depth.height !== height || depth.length !== width * height)
        throw new ManifestError('depth map does not match the image')
      setLoaded({
        data,
        scene: {
          mode: 'rgbd',
          width,
          height,
          intrinsics: data.intrinsics,
          depth,
          unitsPerMetre: data.depth.unitsPerMetre,
          windowRadius: data.depth.windowRadius,
          minValidFraction: data.depth.minValidFraction,
        },
      })
    })().catch((e: unknown) => {
      if (!ac.signal.aborted) setError(e instanceof Error ? e.message : String(e))
    })
    return () => ac.abort()
  }, [manifest, assetBase, attempt])

  if (!manifest) return null
  const retry = () => {
    setError(null)
    setLoaded(null)
    setAttempt((n) => n + 1)
  }
  if (error) return <ErrorState detail={error} onRetry={retry} />
  if (!loaded) return <LoadingState />
  return <Workspace manifest={manifest} assetBase={assetBase} data={loaded.data} scene={loaded.scene} onAssetError={(what) => setError(what)} />
}

function Workspace({
  manifest,
  assetBase,
  data,
  scene,
  onAssetError,
}: {
  manifest: Manifest
  assetBase: string
  data: SampleData
  scene: Scene
  onAssetError: (detail: string) => void
}) {
  const ui = useDemoText('measure-anything')
  const lang = ui.lang === 'ja' ? 'ja' : 'en'
  const [state, dispatch] = useReducer(reducer, initialState)
  const [unit, setUnit] = useState<Unit>('cm')
  const [view, setView] = useState<View>('photo')
  const [showDepth, setShowDepth] = useState(false)
  const [notice, setNotice] = useState<{ reason: Rejection; at: Vec2 } | null>(null)
  const [hover, setHover] = useState<Hover | null>(null)
  const wrapRef = useRef<HTMLDivElement>(null)
  const svgRef = useRef<SVGSVGElement>(null)
  // Image elements live in state (not refs) because the loupe canvases draw from them.
  const [photoEl, setPhotoEl] = useState<HTMLImageElement | null>(null)
  const [depthEl, setDepthEl] = useState<HTMLImageElement | null>(null)
  const pointers = useRef(new Set<number>())

  const { width, height } = scene
  const url = (key: string) => assetBase + manifest.assets[key]!.path
  const tol = referenceTolerancePx(width)

  const { history, current: placing, tool: activeTool } = state
  const items = useMemo<Item[]>(() => {
    const list: Item[] = history.map((m) => ({
      key: `m${m.id}`,
      id: m.id,
      tool: m.tool,
      points: m.points,
      result: m.result,
      active: false,
      reference: matchReference(m.tool, m.points, data.references, tol),
    }))
    if (placing.length > 0) list.push({ key: 'current', tool: activeTool, points: placing, result: evaluate(activeTool, placing), active: true })
    return list
  }, [history, placing, activeTool, data.references, tol])

  const label = (it: Item): string | undefined => {
    if (!it.result) return undefined
    const v = resultValue(it.result, unit)
    return v ? formatted(v) : ui('notPlanarShort')
  }

  const photoShapes: Shape[] = items.map((it) => ({ key: it.key, points: it.points.map((p) => p.image), closed: it.tool === 'area', active: it.active, verified: !!it.reference, label: label(it) }))

  // Known references, measured in the browser at their exact corner positions.
  const references = useMemo(
    () =>
      data.references.map((ref) => {
        const taps = ref.points.map(([x, y]) => resolveTap(scene, x, y))
        const points = taps.flatMap((t) => (t.ok ? [t.point] : []))
        const tool: Tool = ref.kind === 'area' ? 'area' : 'distance'
        const result = points.length === ref.points.length ? evaluate(tool, points) : null
        const measured = result ? valueInReferenceUnits(result, ref) : null
        return { ref, tool, points, measured }
      }),
    [data.references, scene],
  )

  const onTap = (x: number, y: number) => {
    const r = resolveTap(scene, x, y)
    if (!r.ok) {
      setNotice({ reason: r.reason, at: [x, y] })
      return
    }
    setNotice(null)
    dispatch({ type: 'tap', point: r.point })
  }

  const nudge = (dx: number, dy: number) => {
    const p = lastPoint(state)
    if (!p) return
    const [x, y] = [p.image[0] + dx, p.image[1] + dy]
    const r = resolveTap(scene, x, y)
    if (!r.ok) {
      setNotice({ reason: r.reason, at: [x, y] })
      return
    }
    setNotice(null)
    dispatch({ type: 'replace-last', point: r.point })
  }

  const reset = () => {
    dispatch({ type: 'reset' })
    setNotice(null)
    setShowDepth(false)
    setView('photo')
  }

  // Loupe: follows the finger while it is down, or the mouse cursor while it hovers.
  const track = (e: React.PointerEvent) => {
    const svg = svgRef.current
    const wrap = wrapRef.current
    if (!svg || !wrap || (e.target as Element).closest('button')) return setHover(null)
    const rect = svg.getBoundingClientRect()
    const box = wrap.getBoundingClientRect()
    const p = clientToImage(e.clientX, e.clientY, rect, width, height)
    if (!(p.x >= 0 && p.y >= 0 && p.x < width && p.y < height)) return setHover(null)
    setHover({
      left: e.clientX - box.left,
      top: e.clientY - box.top,
      x: p.x,
      y: p.y,
      span: (LOUPE_SIZE / 3.2) * (width / rect.width), // 3.2x what is on screen
      touch: e.pointerType !== 'mouse',
      boundsWidth: box.width,
    })
  }
  const loupeHandlers = {
    onPointerDownCapture: (e: React.PointerEvent) => {
      pointers.current.add(e.pointerId)
      if (pointers.current.size === 1) track(e)
      else setHover(null)
    },
    onPointerMoveCapture: (e: React.PointerEvent) => {
      if (e.pointerType === 'mouse' ? pointers.current.size <= 1 : pointers.current.size === 1 && pointers.current.has(e.pointerId)) track(e)
    },
    onPointerUpCapture: (e: React.PointerEvent) => {
      pointers.current.delete(e.pointerId)
      if (e.pointerType !== 'mouse') setHover(null)
    },
    onPointerCancelCapture: (e: React.PointerEvent) => {
      pointers.current.delete(e.pointerId)
      setHover(null)
    },
    onPointerLeave: () => setHover(null),
  }
  const hoverTap = hover ? resolveTap(scene, hover.x, hover.y) : null
  const hoverCaption = !hoverTap
    ? ''
    : !hoverTap.ok
      ? ui(`rejectShort.${hoverTap.reason}`)
      : scene.mode === 'rgbd'
        ? ui('loupeDepth', { value: formatted(formatLength(hoverTap.point.world[2]!, 'm')) })
        : ui('loupeOk')

  const focus = items.findLast((it) => it.result) // what the big number shows
  const focusValue = focus?.result ? resultValue(focus.result, unit) : null
  const focusTruth = focus?.reference && focus.result ? valueInReferenceUnits(focus.result, focus.reference) : null
  const last = lastPoint(state)
  const modeText = data.mode === 'planar' ? ui('modePlanar') : ui('modeRgbd')
  const secondView: View = data.mode === 'planar' ? 'top' : '3d'

  let secondary = null
  if (view === 'top' && data.mode === 'planar') {
    const tv = data.topView
    const toTop = (p: MeasuredPoint): Vec2 => [(p.world[0]! * 1000 - tv.originMm[0]) * tv.pxPerMm, (p.world[1]! * 1000 - tv.originMm[1]) * tv.pxPerMm]
    const shapes: Shape[] = items.map((it) => ({ key: it.key, points: it.points.map(toTop), closed: it.tool === 'area', active: it.active, verified: !!it.reference, label: label(it) }))
    secondary = (
      <ImageStage width={tv.width} height={tv.height} label={ui('topLabel')}>
        <img src={url('topView')} alt="" draggable={false} onError={() => onAssetError('image')} />
        <MeasureOverlay width={tv.width} height={tv.height} shapes={shapes} />
      </ImageStage>
    )
  } else if (view === '3d' && data.mode === 'rgbd') {
    const shapes: Shape3d[] = items.map((it) => ({ key: it.key, points: it.points.map((p) => p.world as unknown as Vec3), closed: it.tool === 'area', active: it.active, verified: !!it.reference }))
    secondary = (
      <Suspense fallback={<LoadingState />}>
        <PointCloudView
          pointsUrl={url('points')}
          colorsUrl={url('pointColors')}
          count={data.pointCloud.count}
          shapes={shapes}
          label={ui('cloudLabel')}
          text={{ loading: ui('cloudLoading'), noWebgl: ui('cloudNoWebgl'), error: ui('cloudError') }}
        />
      </Suspense>
    )
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_21rem]">
      <div className="flex min-w-0 scroll-mt-20 flex-col gap-3" data-testid="view-anchor">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Segmented
            label={ui('view')}
            value={view}
            onChange={setView}
            options={[
              { value: 'photo', label: ui('viewPhoto') },
              { value: secondView, label: ui(secondView === 'top' ? 'viewTop' : 'view3d') },
            ]}
          />
          <span className="rounded-full border border-line-strong px-3 py-1 text-xs text-muted" data-testid="mode-chip" data-mode={data.mode}>
            {modeText}
          </span>
        </div>

        {/* The photo stays mounted (hidden) while another view is shown, so zoom and loupe sources survive. */}
        <div ref={wrapRef} className={`relative ${view === 'photo' ? '' : 'hidden'}`} {...loupeHandlers}>
          <ImageStage width={width} height={height} onTap={onTap} label={ui('stageLabel')}>
            <img ref={setPhotoEl} src={url('image')} alt="" draggable={false} onError={() => onAssetError('image')} />
            {data.mode === 'rgbd' && (
              <img
                ref={setDepthEl}
                src={url('depthPreview')}
                alt=""
                draggable={false}
                data-testid="depth-overlay"
                className={`transition-opacity ${showDepth ? 'opacity-70' : 'opacity-0'}`}
                onError={() => onAssetError('image')}
              />
            )}
            <MeasureOverlay
              svgRef={svgRef}
              width={width}
              height={height}
              shapes={photoShapes}
              outline={scene.mode === 'planar' ? scene.planePolygon : undefined}
              rejected={notice?.at}
            />
          </ImageStage>
          {hover && hoverTap && (
            <FloatingLoupe left={hover.left} top={hover.top} touch={hover.touch} boundsWidth={hover.boundsWidth} caption={hoverCaption} ok={hoverTap.ok}>
              <LoupeCanvas image={photoEl} overlay={showDepth ? depthEl : null} x={hover.x} y={hover.y} span={hover.span} size={LOUPE_SIZE} ok={hoverTap.ok} />
            </FloatingLoupe>
          )}
          {items.length === 0 && !notice && (
            <p className="pointer-events-none absolute left-1/2 top-3 max-w-[90%] -translate-x-1/2 rounded-full bg-ink/85 px-4 py-2 text-center text-sm backdrop-blur" data-testid="hint">
              {ui(`hint.${state.tool}`)}
            </p>
          )}
        </div>
        {view !== 'photo' && (
          <>
            {secondary}
            <p className="text-xs text-faint">{ui(view === 'top' ? 'topHint' : 'cloudHint')}</p>
          </>
        )}

        {notice && (
          <p role="status" className="rounded-xl border border-danger/50 bg-danger/10 px-4 py-3 text-sm text-text" data-testid="reject-message" data-reason={notice.reason}>
            <span className="font-medium text-danger">{ui('rejectTitle')}</span> {ui(`reject.${notice.reason}`)}
          </p>
        )}

        {data.mode === 'rgbd' && view === 'photo' && (
          <div className="flex flex-wrap items-center gap-3">
            <button type="button" className="btn" aria-pressed={showDepth} onClick={() => setShowDepth((v) => !v)} data-testid="depth-toggle">
              {ui('depthToggle')}
            </button>
            {showDepth && (
              <div className="flex min-w-48 flex-1 flex-col gap-1 text-xs text-muted" data-testid="depth-legend">
                <div className="h-2.5 rounded-full" style={{ background: `linear-gradient(to right, ${data.depth.colorStops.join(',')})` }} />
                <div className="flex justify-between font-mono">
                  <span>{formatted(formatLength(data.depth.nearMm / 1000, 'm'))}</span>
                  <span className="font-sans">{ui('depthNoData')}</span>
                  <span>{formatted(formatLength(data.depth.farMm / 1000, 'm'))}</span>
                </div>
              </div>
            )}
          </div>
        )}

        {last && view === 'photo' && (
          <div className="card flex items-center gap-3 p-3" data-testid="nudge">
            <div className="shrink-0 overflow-hidden rounded-lg border border-line-strong">
              <LoupeCanvas image={photoEl} overlay={showDepth ? depthEl : null} x={last.image[0]} y={last.image[1]} span={width / 18} size={76} ok />
            </div>
            <div className="flex min-w-0 flex-1 flex-col gap-2">
              <span className="text-xs text-muted">{ui('nudge')}</span>
              <div className="flex gap-1.5">
                {(
                  [
                    ['left', '←', -1, 0],
                    ['up', '↑', 0, -1],
                    ['down', '↓', 0, 1],
                    ['right', '→', 1, 0],
                  ] as const
                ).map(([dir, glyph, dx, dy]) => (
                  <button key={dir} type="button" className="btn !w-11 !px-0 font-mono" aria-label={ui(`nudgeDir.${dir}`)} onClick={() => nudge(dx, dy)} data-testid={`nudge-${dir}`}>
                    {glyph}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="flex min-w-0 flex-col gap-4">
        <div className="card flex flex-col gap-3 p-4" aria-live="polite">
          <div className="flex flex-col">
            <span className="text-xs text-faint">{focus ? ui(`resultLabel.${focus.tool}`) : ui('resultLabel.none')}</span>
            <span className="font-mono text-3xl font-semibold tabular-nums leading-tight" data-testid="result">
              {focusValue ? (
                <>
                  <span data-testid="result-value">{focusValue.value}</span>
                  <span className="ml-1.5 text-base font-normal text-muted" data-testid="result-unit">
                    {focusValue.unit}
                  </span>
                </>
              ) : (
                <span className="text-faint">–</span>
              )}
            </span>
            {focus?.result?.kind === 'length' && focus.tool === 'path' && <span className="text-xs text-muted">{ui('segments', { n: focus.result.segments })}</span>}
            {focus?.result?.kind === 'area' && <span className="text-xs text-muted">{ui('perimeter', { value: formatted(formatLength(focus.result.perimeter, unit)) })}</span>}
            {focus?.result?.kind === 'not-planar' && (
              <span className="text-sm text-warn" data-testid="not-planar">
                {ui('notPlanar')}
              </span>
            )}
            {!focus && state.current.length === 1 && <span className="text-xs text-muted">{ui('needMore')}</span>}
          </div>
          {focus?.reference && focusTruth !== null && (
            <p className="rounded-lg bg-positive/10 px-3 py-2 text-sm" data-testid="result-accuracy">
              <span className="text-positive">{focus.reference.label[lang]}</span>
              <br />
              {ui('truth')}: <span className="font-mono">{referenceValue(focus.reference, focus.reference.trueValue, unit)}</span> · {ui('error')}:{' '}
              <span className="font-mono" data-testid="result-error">
                {formatErrorPct(focusTruth, focus.reference.trueValue)}
              </span>
            </p>
          )}
          <p className="text-xs text-faint" data-testid="basis">
            {data.mode === 'planar' ? ui('basisPlanar') : ui('basisRgbd')}
          </p>
        </div>

        <div className="card flex flex-col gap-4 p-4">
          <div className="flex flex-col gap-1.5">
            <span className="text-sm text-muted">{ui('toolLabel')}</span>
            <Segmented label={ui('toolLabel')} value={state.tool} onChange={(tool) => dispatch({ type: 'tool', tool })} options={TOOLS.map((t) => ({ value: t, label: ui(`tool.${t}`) }))} />
          </div>
          <div className="flex flex-col gap-1.5">
            <span className="text-sm text-muted">{ui('unitLabel')}</span>
            <Segmented label={ui('unitLabel')} value={unit} onChange={setUnit} options={UNITS.map((u) => ({ value: u, label: u }))} />
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn" onClick={() => dispatch({ type: 'undo' })} disabled={!canUndo(state)} data-testid="undo">
              {ui('undo')}
            </button>
            {state.tool !== 'distance' && (
              <button type="button" className="btn btn-primary" onClick={() => dispatch({ type: 'finish' })} disabled={!canFinish(state)} data-testid="finish">
                {ui('finish')}
              </button>
            )}
            <ResetButton onClick={reset} disabled={!canUndo(state) && !notice && !showDepth && view === 'photo'} />
          </div>
        </div>

        <div className="card flex flex-col gap-2 p-4">
          <span className="text-sm text-muted">{ui('history')}</span>
          {state.history.length === 0 ? (
            <p className="text-sm text-faint">{ui('historyEmpty')}</p>
          ) : (
            <ol className="flex flex-col" data-testid="history">
              {items
                .filter((it) => it.id !== undefined)
                .map((it, i) => (
                  <li key={it.key} className="flex items-center justify-between gap-2 border-t border-line first:border-t-0" data-testid="history-item">
                    <span className="min-w-0 text-sm">
                      <span className="mr-2 font-mono text-faint">{i + 1}</span>
                      <span className="text-muted">{ui(`tool.${it.tool}`)}</span>{' '}
                      <span className="font-mono">{label(it)}</span>
                      {it.reference && it.result && (
                        <span className="ml-2 font-mono text-xs text-positive">{formatErrorPct(valueInReferenceUnits(it.result, it.reference) ?? NaN, it.reference.trueValue)}</span>
                      )}
                    </span>
                    <button type="button" className="btn !min-h-11 !w-11 shrink-0 !border-transparent !bg-transparent !px-0 text-muted" aria-label={ui('remove')} onClick={() => dispatch({ type: 'remove', id: it.id! })}>
                      ×
                    </button>
                  </li>
                ))}
            </ol>
          )}
        </div>

        <div className="card flex flex-col gap-2 p-4" data-testid="accuracy">
          <span className="text-sm text-muted">{ui('accuracy')}</span>
          {references.length === 0 ? (
            <p className="text-sm text-faint" data-testid="no-ground-truth">
              {ui('noGroundTruth')}
            </p>
          ) : (
            <>
              <p className="text-xs text-faint">{ui('accuracyNote')}</p>
              <ul className="flex flex-col">
                {references.map(({ ref, tool, points, measured }) => (
                  <li key={ref.id} className="border-t border-line first:border-t-0">
                    <button
                      type="button"
                      className="flex min-h-12 w-full items-center justify-between gap-3 py-2 text-left text-sm disabled:opacity-50"
                      disabled={measured === null}
                      onClick={() => {
                        setNotice(null)
                        setView('photo')
                        dispatch({ type: 'add', tool, points })
                      }}
                      data-testid={`ref-${ref.id}`}
                    >
                      <span className="min-w-0">
                        <span className="block">{ref.label[lang]}</span>
                        <span className="block font-mono text-xs text-muted">
                          {ui('truth')} {referenceValue(ref, ref.trueValue, unit)} → {measured === null ? ui('refUnavailable') : referenceValue(ref, measured, unit)}
                        </span>
                      </span>
                      {measured !== null && <span className="shrink-0 font-mono text-positive">{formatErrorPct(measured, ref.trueValue)}</span>}
                    </button>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
