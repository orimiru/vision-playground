import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Segmented, Stat } from '@/components/Controls'
import { ErrorState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import type { DemoProps } from '@/types/demo'
import { advance, formatTime, graspEndpoints, placedCount, projectPoint, sizeLabel, STEP_ORDER, stepIndexAt, stepStart } from './replay-logic'
import type { SceneRig } from './Scene3D'
import { sampleDataSchema, type SampleData, type StepName } from './types'

// three.js is only downloaded when this demo is opened.
const Scene3D = lazy(() => import('./Scene3D'))

type EyesView = 'camera' | 'depth' | 'objects' | 'grasp'
const EYES_VIEWS: EyesView[] = ['camera', 'depth', 'objects', 'grasp']
const SPEEDS = ['1', '2', '4'] as const
const BIN_LETTER: Record<string, string> = { left: 'A', right: 'B' }

/** Camera or depth picture with the detections drawn on top (all positions come from the manifest). */
function EyesImage({ data, src, alt, view, selected }: { data: SampleData; src: string; alt: string; view: EyesView; selected: number | null }) {
  const { k, camToWorld, width, height } = data.camera
  const shapes = useMemo(
    () =>
      data.detections.map((d, i) => {
        const outline = d.corners.map((c) => projectPoint(k, camToWorld, c).join(',')).join(' ')
        const grasp = data.grasps[i]
        const tips = grasp ? graspEndpoints(grasp, d).map((p) => projectPoint(k, camToWorld, p)) : null
        const label = projectPoint(k, camToWorld, [d.center[0], d.center[1], d.center[2] + d.size[2] / 2])
        return { id: d.id, outline, tips, label, bin: d.bin ? (BIN_LETTER[d.bin] ?? d.bin) : '' }
      }),
    [data, k, camToWorld],
  )
  const overlay = view === 'objects' || view === 'grasp'
  return (
    <div className="stage w-full" style={{ aspectRatio: `${width} / ${height}` }}>
      <img src={src} alt={alt} width={width} height={height} draggable={false} className="absolute inset-0 h-full w-full object-contain" data-testid="eyes-image" data-view={view} />
      {overlay && (
        <svg viewBox={`0 0 ${width} ${height}`} className="absolute inset-0 h-full w-full" aria-hidden="true" data-testid="eyes-overlay">
          {shapes.map((s) => {
            const on = selected === null || selected === s.id
            return (
              <g key={s.id} opacity={on ? 1 : 0.45} data-testid="eyes-detection">
                <polygon points={s.outline} fill="none" stroke={selected === s.id ? '#34d399' : '#ffffff'} strokeWidth={selected === s.id ? 3 : 2} />
                {view === 'objects' && (
                  <text x={s.label[0]} y={s.label[1] + 5} textAnchor="middle" fontSize="15" fontWeight="700" fill="#ffffff" stroke="#000000" strokeWidth="3" paintOrder="stroke">
                    {s.bin}
                  </text>
                )}
                {view === 'grasp' && s.tips && (
                  <g stroke="#34d399" fill="#34d399">
                    <line x1={s.tips[0]![0]} y1={s.tips[0]![1]} x2={s.tips[1]![0]} y2={s.tips[1]![1]} strokeWidth="3" />
                    <circle cx={s.tips[0]![0]} cy={s.tips[0]![1]} r="4.5" />
                    <circle cx={s.tips[1]![0]} cy={s.tips[1]![1]} r="4.5" />
                  </g>
                )}
              </g>
            )
          })}
        </svg>
      )}
    </div>
  )
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('pick-and-place')
  const parsed = useMemo(() => sampleDataSchema.safeParse(manifest?.data), [manifest])
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number]>('2') // the recordings are about a minute long
  const [eyes, setEyes] = useState<EyesView>('camera')
  const [showCloud, setShowCloud] = useState(false)
  const [showDetections, setShowDetections] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const rig = useRef<SceneRig | null>(null)
  const [sceneReady, setSceneReady] = useState(false)
  const onRig = useCallback((r: SceneRig | null) => {
    rig.current = r
    setSceneReady(r !== null)
  }, [])
  const duration = parsed.success ? parsed.data.duration : 0

  useEffect(() => {
    if (!playing || duration <= 0) return
    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = (now - last) / 1000
      last = now
      setTime((t) => {
        const next = advance(t, dt, Number(speed), duration)
        if (next.ended) queueMicrotask(() => setPlaying(false))
        return next.t
      })
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, speed, duration])

  if (!manifest) return null
  const a = manifest.assets
  if (!parsed.success || !a.robot || !a.poses || !a.times || !a.points || !a.pointColors || !a.pointLabels || !a.camera || !a.depth) {
    return <ErrorState detail={parsed.success ? 'manifest lacks robot/poses/times/points/camera/depth' : parsed.error.message} />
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
  const stepIndex = stepIndexAt(data.steps, time)
  const step = data.steps[stepIndex]!
  const current = step.object === null ? null : (data.detections.find((d) => d.id === step.object) ?? null)
  const placed = placedCount(data.steps, time)
  const classLabel = (c: string) => ui(`class.${c}`)
  const binLabel = (b: string | null) => (b ? ui('bin', { letter: BIN_LETTER[b] ?? b }) : '—')

  const atEnd = time >= duration - 0.02 // the slider moves in 0.01 s steps
  const toggle = () => {
    if (!playing && atEnd) setTime(0)
    setPlaying((p) => !p)
  }
  const jump = (name: StepName) => {
    setTime(stepStart(data.steps, name, time))
    if (name === 'see') {
      setEyes('camera')
      setShowCloud(true)
    } else if (name === 'locate') {
      setEyes('objects')
      setShowDetections(true)
    } else if (name === 'grasp') {
      setEyes('grasp')
      setShowDetections(true)
    }
  }
  const small = 'btn !min-h-11 !min-w-11 !px-3'

  return (
    <div className="flex flex-col gap-4">
      <p className="rounded-lg border border-line-strong bg-raised/60 px-3 py-2 text-xs leading-relaxed text-muted" data-testid="sim-note">
        {ui('simNote')}
      </p>

      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex flex-col gap-3">
          {/* Height-capped so there is always page left to scroll with one finger. */}
          <div className="stage mx-auto aspect-square max-h-[58dvh] w-full max-w-[58dvh] lg:aspect-[4/3] lg:max-w-none" data-testid="scene-stage">
            <Suspense fallback={<p className="absolute inset-0 flex animate-pulse items-center justify-center text-sm text-faint">{ui('loading3d')}</p>}>
              <Scene3D
                key={attempt}
                data={data}
                robotUrl={assetBase + a.robot.path}
                posesUrl={assetBase + a.poses.path}
                timesUrl={assetBase + a.times.path}
                pointsUrl={assetBase + a.points.path}
                pointColorsUrl={assetBase + a.pointColors.path}
                pointLabelsUrl={assetBase + a.pointLabels.path}
                time={time}
                showCloud={showCloud}
                showDetections={showDetections}
                selectedDetection={current?.id ?? null}
                label={ui('sceneLabel')}
                text={{ loading: ui('loading3d'), noWebgl: ui('noWebgl'), contextLost: ui('contextLost'), reload: ui('reload3d') }}
                onRig={onRig}
                onError={setError}
              />
            </Suspense>
          </div>
          <p className="text-xs text-faint">{ui('gestureHint')}</p>

          <div className="flex items-center gap-3">
            <button type="button" className="btn btn-primary !min-h-11 !min-w-24" onClick={toggle} aria-pressed={playing} data-testid="play">
              {playing ? ui('pause') : atEnd ? ui('replay') : ui('play')}
            </button>
            <input
              type="range"
              min={0}
              max={duration}
              step={0.01}
              value={time}
              onChange={(e) => {
                setPlaying(false)
                setTime(Number(e.target.value))
              }}
              aria-label={ui('timeline')}
              aria-valuetext={`${formatTime(time)} / ${formatTime(duration)}`}
              className="min-h-11 w-full min-w-0 flex-1"
              data-testid="timeline"
            />
            <span className="w-[5.5rem] shrink-0 text-right font-mono text-xs tabular-nums text-muted" data-testid="clock">
              {formatTime(time)}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Segmented label={ui('speed')} value={speed} onChange={setSpeed} options={SPEEDS.map((s) => ({ value: s, label: `${s}×` }))} />
            <span className="grow" />
            <button type="button" className={small} aria-label={ui('zoomOut')} disabled={!sceneReady} onClick={() => rig.current?.zoom(1.25)}>
              −
            </button>
            <button type="button" className={small} aria-label={ui('zoomIn')} disabled={!sceneReady} onClick={() => rig.current?.zoom(0.8)}>
              +
            </button>
            <button type="button" className={small} disabled={!sceneReady} onClick={() => rig.current?.resetView()} data-testid="reset-view">
              {ui('resetView')}
            </button>
          </div>

          <div className="card flex flex-col gap-3 p-3">
            <div className="flex items-baseline justify-between gap-2">
              <span className="eyebrow">{ui('stepsTitle')}</span>
              <span className="font-mono text-xs tabular-nums text-muted" data-testid="progress">
                {ui('progress', { done: placed, total: data.results.objects })}
              </span>
            </div>
            <ol className="grid grid-cols-5 gap-1" aria-label={ui('stepsTitle')}>
              {STEP_ORDER.map((name, i) => {
                const active = step.step === name
                return (
                  <li key={name}>
                    <button
                      type="button"
                      onClick={() => jump(name)}
                      aria-current={active ? 'step' : undefined}
                      className="flex min-h-12 w-full flex-col items-center justify-center rounded-lg border border-line-strong px-1 text-xs text-muted aria-[current=step]:border-accent aria-[current=step]:bg-raised aria-[current=step]:text-text"
                      data-testid={`step-${name}`}
                    >
                      <span className="font-mono text-[0.65rem] text-faint">{i + 1}</span>
                      <span className="font-medium">{ui(`step.${name}`)}</span>
                    </button>
                  </li>
                )
              })}
            </ol>
            <p className="min-h-10 text-sm leading-relaxed text-muted" data-testid="step-text" data-step={step.step}>
              {ui(`stepText.${step.step}`)}
              {current && (
                <span className="mt-0.5 block text-xs text-faint" data-testid="current-object">
                  {ui('currentObject', {
                    id: current.id + 1,
                    what: `${classLabel(current.color)} ${classLabel(current.shape)}`,
                    size: sizeLabel(current.size),
                    bin: binLabel(current.bin),
                  })}
                </span>
              )}
            </p>
          </div>
        </div>

        <div className="flex flex-col gap-3">
          <div className="card flex flex-col gap-3 p-3">
            <span className="eyebrow">{ui('eyesTitle')}</span>
            <div className="-mx-1 overflow-x-auto px-1">
              <Segmented label={ui('eyesTitle')} value={eyes} onChange={setEyes} options={EYES_VIEWS.map((v) => ({ value: v, label: ui(`eyes.${v}`) }))} />
            </div>
            <EyesImage
              data={data}
              src={assetBase + (eyes === 'depth' ? a.depth.path : a.camera.path)}
              alt={ui(eyes === 'depth' ? 'depthAlt' : 'cameraAlt')}
              view={eyes}
              selected={current?.id ?? null}
            />
            <p className="text-xs leading-relaxed text-faint">{ui(`eyesHint.${eyes}`)}</p>
            <div className="flex flex-wrap gap-2">
              <button type="button" className="btn" aria-pressed={showCloud} onClick={() => setShowCloud((v) => !v)} data-testid="toggle-cloud">
                {ui('showCloud')}
              </button>
              <button type="button" className="btn" aria-pressed={showDetections} onClick={() => setShowDetections((v) => !v)} data-testid="toggle-detections">
                {ui('showDetections')}
              </button>
            </div>
            <p className="text-xs text-faint">{ui('rule', { rule: Object.entries(data.rule.bins).map(([c, b]) => `${classLabel(c)} → ${binLabel(b)}`).join(' ／ ') })}</p>
          </div>

          <div className="card flex flex-col gap-3 p-3" data-testid="results">
            <span className="eyebrow">{ui('resultsTitle')}</span>
            <div className="grid grid-cols-2 gap-3">
              <Stat label={ui('statPlaced')} value={<span data-testid="stat-placed">{`${data.results.placedCorrectly} / ${data.results.objects}`}</span>} />
              <Stat label={ui('statPosition')} value={<span data-testid="stat-position">{data.results.positionErrorMm.mean.toFixed(1)}</span>} unit="mm" />
              <Stat label={ui('statPerception')} value={Math.round(data.ownCodeTimingMs.perception)} unit="ms" />
              <Stat label={ui('statPlanning')} value={(data.ownCodeTimingMs.planning / 1000).toFixed(1)} unit={ui('seconds')} />
            </div>
            <p className="text-xs leading-relaxed text-faint">{ui('resultsNote')}</p>
          </div>

          <p className="rounded-lg border border-warn/30 bg-warn/5 px-3 py-2 text-xs leading-relaxed text-muted" data-testid="no-ai-note">
            {ui('noAiNote')}
          </p>
          <p className="text-[0.7rem] leading-relaxed text-faint" data-testid="robot-credit">
            {ui('robotCredit', { name: data.robot.name, license: data.robot.license })}
          </p>
        </div>
      </div>
    </div>
  )
}
