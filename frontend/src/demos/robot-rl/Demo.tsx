import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Segmented, Stat } from '@/components/Controls'
import { ErrorState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import type { DemoProps } from '@/types/demo'
import { advanceLoop, compactCount, type CurveBox, curvePath, curvePoint, curveXAt, nearestStage } from './replay-logic'
import type { SceneRig } from './Scene3D'
import { sampleDataSchema, type SampleData } from './types'

// three.js is only downloaded when this demo is opened.
const Scene3D = lazy(() => import('./Scene3D'))

type View = 'many' | 'one' | 'failure'
const SPEEDS = ['0.5', '1', '2'] as const
const HOLD = 1.5 // seconds the last frame stays before the loop restarts
const BOX: CurveBox = { width: 340, height: 180, left: 34, right: 12, top: 12, bottom: 26 }

/** Success rate of the test episodes against training iterations; tap to jump to the nearest replayable stage. */
function LearningCurve({ data, stage, onPick, label, axis }: { data: SampleData; stage: number; onPick: (stage: number) => void; label: string; axis: { x: string; y: string } }) {
  const { iteration, successRate } = data.curve
  const xMax = iteration[iteration.length - 1] ?? 1
  const stageIterations = data.stages.map((s) => s.iteration)
  const path = useMemo(() => curvePath(BOX, iteration, successRate), [iteration, successRate])
  const pick = (clientX: number, svg: SVGSVGElement) => {
    const r = svg.getBoundingClientRect()
    onPick(nearestStage(stageIterations, curveXAt(BOX, ((clientX - r.left) / r.width) * BOX.width, xMax)))
  }
  const [sx, sy] = curvePoint(BOX, data.stages[stage]!.iteration, xMax, data.stages[stage]!.successes / data.stages[stage]!.episodes)
  return (
    <svg
      viewBox={`0 0 ${BOX.width} ${BOX.height}`}
      className="w-full cursor-pointer touch-manipulation select-none"
      role="img"
      aria-label={label}
      onClick={(e) => pick(e.clientX, e.currentTarget)}
      data-testid="curve"
    >
      {[0, 0.5, 1].map((y) => {
        const [, py] = curvePoint(BOX, 0, xMax, y)
        return (
          <g key={y}>
            <line x1={BOX.left} x2={BOX.width - BOX.right} y1={py} y2={py} stroke="currentColor" className="text-line-strong" strokeWidth="1" />
            <text x={BOX.left - 5} y={py + 3.5} textAnchor="end" fontSize="10" fill="currentColor" className="text-faint">
              {Math.round(y * 100)}%
            </text>
          </g>
        )
      })}
      <text x={BOX.left} y={BOX.height - 6} fontSize="10" fill="currentColor" className="text-faint">
        0
      </text>
      <text x={BOX.width - BOX.right} y={BOX.height - 6} textAnchor="end" fontSize="10" fill="currentColor" className="text-faint">
        {xMax.toLocaleString()}
      </text>
      <text x={(BOX.left + BOX.width - BOX.right) / 2} y={BOX.height - 6} textAnchor="middle" fontSize="10" fill="currentColor" className="text-muted">
        {axis.x}
      </text>
      <line x1={sx} x2={sx} y1={BOX.top} y2={BOX.height - BOX.bottom} stroke="#7dd3fc" strokeWidth="1" strokeDasharray="3 3" />
      <path d={path} fill="none" stroke="#4ade80" strokeWidth="2.5" strokeLinejoin="round" strokeLinecap="round" />
      {data.stages.map((s, i) => {
        const [x, y] = curvePoint(BOX, s.iteration, xMax, s.successes / s.episodes)
        return <circle key={s.iteration} cx={x} cy={y} r={i === stage ? 7 : 4.5} fill={i === stage ? '#7dd3fc' : '#0b0d10'} stroke={i === stage ? '#ffffff' : '#4ade80'} strokeWidth="2" />
      })}
      <text x={Math.min(Math.max(sx, BOX.left + 18), BOX.width - BOX.right - 18)} y={sy - 12 < BOX.top + 9 ? sy + 20 : sy - 12} textAnchor="middle" fontSize="11" fontWeight="700" fill="#ffffff" stroke="#0b0d10" strokeWidth="3" paintOrder="stroke">
        {Math.round((data.stages[stage]!.successes / data.stages[stage]!.episodes) * 100)}%
      </text>
    </svg>
  )
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('robot-rl')
  const lang = ui.lang.startsWith('ja') ? 'ja' : 'en'
  const parsed = useMemo(() => sampleDataSchema.safeParse(manifest?.data), [manifest])
  const lastStage = parsed.success ? parsed.data.stages.length - 1 : 0
  const [stage, setStage] = useState(lastStage)
  const [view, setView] = useState<View>('many')
  const [episode, setEpisode] = useState(0)
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number]>('1')
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const rig = useRef<SceneRig | null>(null)
  const [sceneReady, setSceneReady] = useState(false)
  const started = useRef(false)
  const stageBox = useRef<HTMLDivElement>(null)
  const onRig = useCallback((r: SceneRig | null) => {
    rig.current = r
    setSceneReady(r !== null)
    // start moving as soon as there is something to see, unless the visitor asked for less motion
    if (r && !started.current) {
      started.current = true
      if (!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) setPlaying(true)
    }
  }, [])
  const duration = parsed.success ? (parsed.data.recording.frameCount - 1) / parsed.data.recording.fps : 0

  useEffect(() => {
    if (!playing || duration <= 0) return
    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.25)
      last = now
      setTime((t) => advanceLoop(t, dt, Number(speed), duration, HOLD))
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, speed, duration])

  const shown = useMemo(() => {
    if (!parsed.success) return [0]
    return view !== 'one' ? Array.from({ length: Math.min(parsed.data.grid, parsed.data.episodes.length) }, (_, i) => i) : [episode]
  }, [parsed, view, episode])

  if (!manifest) return null
  const a = manifest.assets
  if (!parsed.success || !a.robot || !a.robotLite || !a.recording || (parsed.data.failure && !a.failure)) {
    return <ErrorState detail={parsed.success ? 'manifest lacks robot/robotLite/recording/failure' : parsed.error.message} />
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
  const s = data.stages[stage]!
  const grid = Math.min(data.grid, data.episodes.length)
  const gridSuccesses = s.shownSuccess.slice(0, grid).filter(Boolean).length
  const stageName = (i: number) => (i === 0 ? ui('stageFirst') : i === lastStage ? ui('stageLast') : ui('stageMid', { n: data.stages[i]!.iteration.toLocaleString() }))
  const restart = () => {
    setTime(0)
    setPlaying(true)
  }
  const pickStage = (i: number) => {
    setStage(i)
    if (view === 'failure') setView('one')
    restart()
  }
  const pickFromCurve = (i: number) => {
    pickStage(i)
    // on a phone the curve sits below the 3D view: bring the robots back into sight
    const el = stageBox.current
    if (el && el.getBoundingClientRect().top < 0) el.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }
  const pickEpisode = (e: number) => {
    setEpisode(((e % grid) + grid) % grid)
    restart()
  }
  const showFailure = () => {
    setStage(lastStage)
    setView('failure')
    restart()
    const el = stageBox.current
    if (el && el.getBoundingClientRect().top < 0) el.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }
  const clock = Math.min(time, duration)
  const small = 'btn !min-h-11 !min-w-11 !px-3'

  return (
    <div className="flex flex-col gap-4">
      <p className="rounded-lg border border-line-strong bg-raised/60 px-3 py-2 text-xs leading-relaxed text-muted" data-testid="sim-note">
        {ui('simNote')}
      </p>

      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex flex-col gap-3">
          <div ref={stageBox} className="flex scroll-mt-20 flex-wrap items-center justify-between gap-2">
            <Segmented
              label={ui('viewLabel')}
              value={view === 'failure' ? 'one' : view}
              onChange={(v) => {
                setView(v)
                restart()
              }}
              options={[
                { value: 'many', label: ui('viewMany', { n: grid }) },
                { value: 'one', label: ui('viewOne') },
              ]}
            />
            <span className="text-sm font-medium" data-testid="stage-name" data-stage={stage}>
              {stageName(stage)}
            </span>
          </div>
          {/* Height-capped so there is always page left to scroll with one finger. */}
          <div className="stage mx-auto aspect-square max-h-[58dvh] w-full max-w-[58dvh] lg:aspect-[4/3] lg:max-w-none" data-testid="scene-stage">
            <Suspense fallback={<p className="absolute inset-0 flex animate-pulse items-center justify-center text-sm text-faint">{ui('loading3d')}</p>}>
              <Scene3D
                key={`${attempt}-${view}`}
                data={data}
                robotUrl={assetBase + (view === 'many' ? a.robotLite.path : a.robot.path)}
                recordingUrl={assetBase + a.recording.path}
                failureUrl={view === 'failure' && a.failure ? assetBase + a.failure.path : undefined}
                episodes={shown}
                stage={stage}
                time={clock}
                label={ui('sceneLabel')}
                text={{ loading: ui('loading3d'), noWebgl: ui('noWebgl'), contextLost: ui('contextLost'), reload: ui('reload3d') }}
                onRig={onRig}
                onError={setError}
              />
            </Suspense>
          </div>
          <div role="radiogroup" aria-label={ui('stagesLabel')} className="grid gap-1" style={{ gridTemplateColumns: `repeat(${data.stages.length}, minmax(0, 1fr))` }}>
            {data.stages.map((st, i) => (
              <button
                key={st.iteration}
                type="button"
                role="radio"
                aria-checked={i === stage}
                aria-label={`${stageName(i)} — ${ui('statSuccess')} ${st.successes} / ${st.episodes}`}
                onClick={() => pickStage(i)}
                className="flex min-h-12 flex-col items-center justify-center rounded-lg border border-line-strong px-0.5 text-xs text-muted aria-checked:border-accent aria-checked:bg-raised aria-checked:text-text"
                data-testid={`stage-${i}`}
              >
                <span className="font-mono text-[0.65rem] text-faint">{i === 0 ? ui('chipFirst') : i === lastStage ? ui('chipLast') : st.iteration.toLocaleString()}</span>
                <span className="font-mono font-semibold tabular-nums">{Math.round((st.successes / st.episodes) * 100)}%</span>
              </button>
            ))}
          </div>
          <p className="text-xs leading-relaxed text-faint" data-testid="legend">
            {ui('legend')}
          </p>

          <div className="flex items-center gap-3">
            <button
              type="button"
              className="btn btn-primary !min-h-11 !min-w-24"
              onClick={() => {
                if (!playing && time >= duration) setTime(0)
                setPlaying((p) => !p)
              }}
              aria-pressed={playing}
              data-testid="play"
            >
              {playing ? ui('pause') : ui('play')}
            </button>
            <input
              type="range"
              min={0}
              max={duration}
              step={0.01}
              value={clock}
              onChange={(e) => {
                setPlaying(false)
                setTime(Number(e.target.value))
              }}
              aria-label={ui('timeline')}
              aria-valuetext={ui('seconds', { t: clock.toFixed(1) })}
              className="min-h-11 w-full min-w-0 flex-1"
              data-testid="timeline"
            />
            <span className="w-14 shrink-0 text-right font-mono text-xs tabular-nums text-muted" data-testid="clock">
              {ui('seconds', { t: clock.toFixed(1) })}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Segmented label={ui('speed')} value={speed} onChange={setSpeed} options={SPEEDS.map((v) => ({ value: v, label: `${v}×` }))} />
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

          {view === 'failure' && data.failure && (
            <div className="card flex flex-wrap items-center gap-2 border-danger/40 p-3" data-testid="failure-card">
              <span className="min-w-0 flex-1 text-sm text-muted">
                <span className="font-medium text-danger">{ui('verdictFail')}</span>
                <span className="ml-2">{ui(data.failure.from === 'stress' ? 'failureFromStress' : 'failureFromTest')}</span>
                <span className="block text-xs text-faint">{ui('failureDistance', { cm: data.failure.finalDistanceCm.toFixed(1), closest: data.failure.closestDistanceCm.toFixed(1) })}</span>
              </span>
              <button type="button" className="btn" onClick={() => pickStage(lastStage)} data-testid="failure-back">
                {ui('failureBack')}
              </button>
            </div>
          )}
          {view === 'one' && (
            <div className="card flex flex-wrap items-center gap-2 p-3" data-testid="episode-card">
              <button type="button" className={small} aria-label={ui('prevEpisode')} onClick={() => pickEpisode(Math.min(episode, grid) - 1)} data-testid="episode-prev">
                ‹
              </button>
              <span className="min-w-0 flex-1 text-sm text-muted" data-testid="episode-text" data-episode={episode} data-success={String(s.shownSuccess[episode])}>
                {ui('episodeText', { n: data.episodes[episode]!.evalIndex + 1, total: s.episodes })}
                <span className={`ml-2 font-medium ${s.shownSuccess[episode] ? 'text-positive' : 'text-danger'}`}>
                  {s.shownSuccess[episode] ? ui('verdictOk') : ui('verdictFail')}
                </span>
                <span className="block text-xs text-faint">{ui('episodeDistance', { cm: s.shownFinalDistanceCm[episode]!.toFixed(1) })}</span>
              </span>
              <button type="button" className={small} aria-label={ui('nextEpisode')} onClick={() => pickEpisode(episode >= grid ? 0 : episode + 1)} data-testid="episode-next">
                ›
              </button>
            </div>
          )}
        </div>

        <div className="flex flex-col gap-3">
          <div className="card flex flex-col gap-3 p-3" data-testid="curve-card">
            <div className="flex items-baseline justify-between gap-2">
              <span className="eyebrow">{ui('curveTitle')}</span>
              <span className="text-xs text-faint">{ui('curveHint')}</span>
            </div>
            <LearningCurve data={data} stage={stage} onPick={pickFromCurve} label={ui('curveLabel')} axis={{ x: ui('axisIterations'), y: ui('axisSuccess') }} />
            <p className="text-xs leading-relaxed text-faint">{ui('curveNote', { episodes: data.evaluation.episodes })}</p>
          </div>

          <div className="card flex flex-col gap-3 p-3" data-testid="results">
            <span className="eyebrow">{ui('resultsTitle', { stage: stageName(stage) })}</span>
            <div className="grid grid-cols-2 gap-3">
              <Stat label={ui('statSuccess')} value={<span data-testid="stat-success">{`${s.successes} / ${s.episodes}`}</span>} />
              <Stat label={ui('statGrid', { n: grid })} value={<span data-testid="stat-grid">{`${gridSuccesses} / ${grid}`}</span>} />
              <Stat label={ui('statIterations')} value={<span data-testid="stat-iteration">{s.iteration.toLocaleString()}</span>} unit={ui('unitIterations')} />
              <Stat label={ui('statPractice')} value={compactCount(s.envSteps, lang)} unit={ui('unitSteps')} />
            </div>
            <p className="text-xs leading-relaxed text-faint">{ui('resultsNote', { radius: Math.round(data.task.successRadius * 100), hold: data.task.successHoldSeconds, median: s.medianFinalDistanceCm.toFixed(1) })}</p>
            <p className="text-xs leading-relaxed text-muted" data-testid="stress-note">
              {ui('stressNote', { successes: data.stress.successes.toLocaleString(), episodes: data.stress.episodes.toLocaleString() })}
            </p>
            {data.failure && (
              <button type="button" className="btn self-start" onClick={showFailure} aria-pressed={view === 'failure'} data-testid="show-failure">
                {ui('showFailure')}
              </button>
            )}
          </div>

          <p className="rounded-lg border border-warn/30 bg-warn/5 px-3 py-2 text-xs leading-relaxed text-muted" data-testid="learned-note">
            {ui('learnedNote', { envs: data.training.parallelEnvs.toLocaleString(), hours: Math.round(data.training.simulatedHours).toLocaleString() })}
          </p>
          <p className="text-[0.7rem] leading-relaxed text-faint" data-testid="robot-credit">
            {ui('robotCredit', { name: data.robot.name, license: data.robot.license })}
          </p>
        </div>
      </div>
    </div>
  )
}
