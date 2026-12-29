import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Segmented } from '@/components/Controls'
import { ErrorState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import type { DemoProps } from '@/types/demo'
import { advance, bestPolicy, chartPoints, episodeDuration, episodesOf, formatTime, nextWith, policyGroups, successPercent } from './replay-logic'
import type { SceneRig } from './Scene3D'
import { sampleDataSchema, type Episode, type ExpertGroup, type PolicyGroup } from './types'

// three.js is only downloaded when this demo is opened.
const Scene3D = lazy(() => import('./Scene3D'))

type View = 'demo' | 'policy' | 'expert'
const VIEWS: View[] = ['policy', 'demo', 'expert']
const SPEEDS = ['0.5', '1', '2'] as const
const CHART = { width: 340, height: 218, left: 52, right: 318, top: 30, bottom: 160 }

/** Success rate against the number of demonstrations. Every point is a button that selects that policy. */
function LearningCurve({
  policies,
  expert,
  selected,
  sceneOk,
  onSelect,
  ui,
}: {
  policies: PolicyGroup[]
  expert: ExpertGroup | undefined
  /** per policy id: did it succeed on the scene that is selected now? */
  sceneOk: Record<string, boolean>
  selected: string
  onSelect: (id: string) => void
  ui: ReturnType<typeof useDemoText>
}) {
  const points = useMemo(() => chartPoints(policies, CHART), [policies])
  const yOf = (rate: number) => CHART.bottom - rate * (CHART.bottom - CHART.top)
  const line = points.map((p) => `${p.x},${p.y}`).join(' ')
  return (
    <div className="relative mx-auto w-full max-w-[30rem]" style={{ aspectRatio: `${CHART.width} / ${CHART.height}` }} data-testid="chart">
      <svg viewBox={`0 0 ${CHART.width} ${CHART.height}`} className="absolute inset-0 h-full w-full" role="img" aria-label={ui('chartAlt')}>
        {[0, 0.5, 1].map((r) => (
          <g key={r}>
            <line x1={CHART.left} x2={CHART.right} y1={yOf(r)} y2={yOf(r)} stroke="var(--color-line)" strokeWidth="1" />
            <text x={CHART.left - 8} y={yOf(r) + 4} textAnchor="end" fontSize="11" fill="var(--color-faint)">
              {r * 100}%
            </text>
          </g>
        ))}
        {expert && (
          <g>
            <line x1={CHART.left} x2={CHART.right} y1={yOf(expert.success / expert.episodes)} y2={yOf(expert.success / expert.episodes)} stroke="var(--color-muted)" strokeWidth="1.5" strokeDasharray="5 4" />
            <text x={CHART.left + 4} y={yOf(expert.success / expert.episodes) + 13} fontSize="10" fill="var(--color-muted)">
              {ui('chartExpert', { percent: successPercent(expert) })}
            </text>
          </g>
        )}
        <polyline points={line} fill="none" stroke="var(--color-accent)" strokeWidth="2.5" strokeLinejoin="round" />
        {points.map((p) => (
          <g key={p.id}>
            <line x1={p.x} x2={p.x} y1={p.yLow} y2={p.yHigh} stroke="var(--color-accent)" strokeWidth="1.5" opacity="0.45" />
            <circle cx={p.x} cy={p.y} r={p.id === selected ? 8 : 5} fill={p.id === selected ? 'var(--color-accent)' : 'var(--color-ink)'} stroke="var(--color-accent)" strokeWidth="2.5" />
            <text x={p.x} y={p.y - 13} textAnchor="middle" fontSize="12" fontWeight="700" fill={p.id === selected ? 'var(--color-text)' : 'var(--color-muted)'}>
              {p.percent}%
            </text>
            <text x={p.x} y={CHART.bottom + 17} textAnchor="middle" fontSize="12" fontWeight={p.id === selected ? 700 : 400} fill={p.id === selected ? 'var(--color-text)' : 'var(--color-muted)'}>
              {p.demos}
            </text>
            {p.id in sceneOk && (
              <text x={p.x} y={CHART.bottom + 52} textAnchor="middle" fontSize="13" fontWeight="700" fill={sceneOk[p.id] ? 'var(--color-positive)' : 'var(--color-danger)'} data-testid={`scene-mark-${p.id}`} data-ok={sceneOk[p.id]}>
                {sceneOk[p.id] ? '✓' : '✕'}
              </text>
            )}
          </g>
        ))}
        <text x={(CHART.left + CHART.right) / 2} y={CHART.bottom + 32} textAnchor="middle" fontSize="11" fill="var(--color-faint)">
          {ui('chartX')}
        </text>
        <text x={0} y={CHART.bottom + 51} fontSize="10" fill="var(--color-faint)">
          {ui('chartScene')}
        </text>
      </svg>
      {/* finger-sized hit areas over the points; the column under a point selects it too */}
      {points.map((p) => (
        <button
          key={p.id}
          type="button"
          aria-pressed={p.id === selected}
          aria-label={ui('chartPoint', { demos: p.demos, percent: p.percent })}
          onClick={() => onSelect(p.id)}
          className="absolute top-0 h-full min-w-11 -translate-x-1/2 rounded-lg"
          style={{ left: `${(p.x / CHART.width) * 100}%`, width: `${(52 / CHART.width) * 100}%` }}
          data-testid={`point-${p.id}`}
        />
      ))}
    </div>
  )
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('robot-il')
  const parsed = useMemo(() => sampleDataSchema.safeParse(manifest?.data), [manifest])
  const data = parsed.success ? parsed.data : null
  const policies = useMemo(() => (data ? policyGroups(data.groups) : []), [data])
  const best = useMemo(() => (data ? bestPolicy(data.groups) : undefined), [data])
  const expert = useMemo(() => data?.groups.find((g): g is ExpertGroup => g.kind === 'expert'), [data])

  const [view, setView] = useState<View>('policy')
  const [policyId, setPolicyId] = useState<string | null>(null)
  const [sceneIndex, setSceneIndex] = useState(0) // test scene, shared by every policy and the expert
  const [demoIndex, setDemoIndex] = useState(0)
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number]>('1')
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const rig = useRef<SceneRig | null>(null)
  const [sceneReady, setSceneReady] = useState(false)
  const onRig = useCallback((r: SceneRig | null) => {
    rig.current = r
    setSceneReady(r !== null)
  }, [])

  const activePolicy = policies.find((p) => p.id === policyId) ?? best
  const groupId = view === 'demo' ? 'demo' : view === 'expert' ? 'expert' : (activePolicy?.id ?? '')
  const list = useMemo(() => (data ? episodesOf(data.episodes, groupId) : []), [data, groupId])
  const index = Math.min(view === 'demo' ? demoIndex : sceneIndex, Math.max(0, list.length - 1))
  const episode: Episode | undefined = list[index]
  const duration = episode && data ? episodeDuration(episode, data.recording.fps) : 0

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
  if (!data || !a.robot || !a.recordings || !a.cameraDemo || !a.cameraPolicy || !episode || !activePolicy) {
    return <ErrorState detail={parsed.success ? 'manifest lacks robot/recordings/camera frames or episodes' : parsed.error.message} />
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

  /** Every choice the visitor makes starts the chosen recording from the beginning. */
  const restart = () => {
    setTime(0)
    setPlaying(true)
  }
  const choose = (i: number) => {
    if (view === 'demo') setDemoIndex(i)
    else setSceneIndex(i)
    restart()
  }
  const atEnd = time >= duration - 0.02
  const toggle = () => {
    if (!playing && atEnd) setTime(0)
    setPlaying((p) => !p)
  }
  const small = 'btn !min-h-11 !min-w-11 !px-3'
  const ok = episode.outcome === 'success'
  const stats = view === 'expert' ? expert : view === 'policy' ? activePolicy : undefined
  const nextFail = nextWith(list, index, false)
  const nextOk = nextWith(list, index, true)
  const sceneOk: Record<string, boolean> = {}
  for (const p of policies) {
    const e = episodesOf(data.episodes, p.id)[sceneIndex]
    if (e) sceneOk[p.id] = e.outcome === 'success'
  }
  const who = view === 'demo' ? ui('who.demo') : view === 'expert' ? ui('who.expert') : ui('who.policy', { demos: activePolicy.demos })

  return (
    <div className="flex flex-col gap-4">
      <p className="rounded-lg border border-line-strong bg-raised/60 px-3 py-2 text-xs leading-relaxed text-muted" data-testid="sim-note">
        {ui('simNote')}
      </p>

      <div className="-mx-1 overflow-x-auto px-1">
        <Segmented
          label={ui('viewLabel')}
          value={view}
          onChange={(v) => {
            setView(v)
            setTime(0)
            setPlaying(false)
          }}
          options={VIEWS.map((v) => ({ value: v, label: ui(`view.${v}`) }))}
        />
      </div>
      <p className="-mt-2 text-sm leading-relaxed text-muted" data-testid="view-text" data-view={view}>
        {ui(`viewText.${view}`, { shown: list.length, total: data.policy.demonstrationsSuccessful })}
      </p>

      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        {view === 'policy' && (
          <div className="card flex flex-col gap-2 p-3 lg:col-start-2 lg:row-start-1" data-testid="chart-card">
            <span className="eyebrow">{ui('chartTitle')}</span>
            <LearningCurve policies={policies} expert={expert} selected={activePolicy.id} sceneOk={sceneOk} onSelect={(id) => (setPolicyId(id), restart())} ui={ui} />
            <p className="text-xs leading-relaxed text-faint">{ui('chartHint')}</p>
          </div>
        )}

        <div className="flex min-w-0 flex-col gap-3 lg:col-start-1 lg:row-span-2 lg:row-start-1">
          <div className="flex items-center justify-between gap-2" data-testid="now-showing">
            <span className="min-w-0 truncate text-sm font-medium" data-testid="who">
              {who}
              <span className="ml-2 font-normal text-faint">{ui(view === 'demo' ? 'demoNo' : 'sceneNo', { n: index + 1, total: list.length })}</span>
            </span>
            <span
              className={`shrink-0 rounded-full border px-2.5 py-1 text-xs font-semibold ${ok ? 'border-positive/50 text-positive' : 'border-danger/50 text-danger'}`}
              data-testid="outcome"
              data-outcome={episode.outcome}
            >
              {ok ? '✓ ' : '✕ '}
              {ui(`outcome.${episode.outcome}`)}
            </span>
          </div>

          {/* Height-capped so there is always page left to scroll with one finger. */}
          <div className="stage mx-auto aspect-square max-h-[52dvh] w-full max-w-[52dvh] lg:aspect-[4/3] lg:max-h-[58dvh] lg:max-w-none" data-testid="scene-stage">
            <Suspense fallback={<p className="absolute inset-0 flex animate-pulse items-center justify-center text-sm text-faint">{ui('loading3d')}</p>}>
              <Scene3D
                key={attempt}
                data={data}
                robotUrl={assetBase + a.robot.path}
                recordingsUrl={assetBase + a.recordings.path}
                episode={episode}
                time={Math.min(time, duration)}
                label={ui('sceneLabel')}
                text={{ loading: ui('loading3d'), noWebgl: ui('noWebgl'), contextLost: ui('contextLost'), reload: ui('reload3d') }}
                onRig={onRig}
                onError={setError}
              />
            </Suspense>
          </div>

          <div className="flex items-center gap-3">
            <button type="button" className="btn btn-primary !min-h-11 !min-w-24" onClick={toggle} aria-pressed={playing} data-testid="play">
              {playing ? ui('pause') : atEnd ? ui('replay') : ui('play')}
            </button>
            <input
              type="range"
              min={0}
              max={duration}
              step={0.01}
              value={Math.min(time, duration)}
              onChange={(e) => {
                setPlaying(false)
                setTime(Number(e.target.value))
              }}
              aria-label={ui('timeline')}
              aria-valuetext={`${formatTime(time)} / ${formatTime(duration)}`}
              className="min-h-11 w-full min-w-0 flex-1"
              data-testid="timeline"
            />
            <span className="w-[3.5rem] shrink-0 text-right font-mono text-xs tabular-nums text-muted" data-testid="clock">
              {formatTime(Math.min(time, duration))}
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
          <p className="text-xs text-faint">{ui('gestureHint')}</p>
        </div>

        <div className="flex min-w-0 flex-col gap-3 lg:col-start-2 lg:row-start-2">
          <div className="card flex flex-col gap-3 p-3" data-testid="episodes">
            <div className="flex items-baseline justify-between gap-2">
              <span className="eyebrow">{ui(view === 'demo' ? 'demosTitle' : 'scenesTitle')}</span>
              {stats && (
                <span className="font-mono text-sm tabular-nums" data-testid="score">
                  {ui('score', { success: stats.success, episodes: stats.episodes, percent: successPercent(stats) })}
                </span>
              )}
            </div>
            <div className="grid grid-cols-[repeat(auto-fill,minmax(2.75rem,1fr))] gap-1" role="group" aria-label={ui(view === 'demo' ? 'demosTitle' : 'scenesTitle')}>
              {list.map((e, i) => {
                const good = e.outcome === 'success'
                return (
                  <button
                    key={e.seed}
                    type="button"
                    onClick={() => choose(i)}
                    aria-pressed={i === index}
                    aria-label={ui('episodeLabel', { n: i + 1, color: ui(`color.${e.color}`), outcome: ui(`outcome.${e.outcome}`) })}
                    className={`flex min-h-11 flex-col items-center justify-center rounded-lg border text-sm font-bold leading-none aria-pressed:outline aria-pressed:outline-2 aria-pressed:outline-offset-1 aria-pressed:outline-text ${
                      good ? 'border-positive/40 bg-positive/15 text-positive' : 'border-danger/50 bg-danger/20 text-danger'
                    }`}
                    data-testid={`episode-${i}`}
                    data-outcome={e.outcome}
                  >
                    <span aria-hidden="true">{good ? '✓' : '✕'}</span>
                    <span aria-hidden="true" className="mt-1 h-1.5 w-1.5 rounded-full" style={{ background: e.color === 'red' ? '#e2504a' : '#4f86e8' }} />
                  </button>
                )
              })}
            </div>
            {view !== 'demo' && (
              <div className="flex flex-wrap gap-2">
                <button type="button" className="btn" disabled={nextFail < 0} onClick={() => choose(nextFail)} data-testid="next-failure">
                  {ui('nextFailure')}
                </button>
                <button type="button" className="btn" disabled={nextOk < 0} onClick={() => choose(nextOk)} data-testid="next-success">
                  {ui('nextSuccess')}
                </button>
              </div>
            )}
            <p className="text-xs leading-relaxed text-faint">{ui(view === 'demo' ? 'demosHint' : 'scenesHint')}</p>
            {stats && Object.keys(stats.outcomes).some((k) => k !== 'success') && (
              <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted" data-testid="failure-breakdown">
                {Object.entries(stats.outcomes)
                  .filter(([k]) => k !== 'success')
                  .map(([k, n]) => (
                    <li key={k}>
                      {ui(`outcome.${k}`)}: {n}
                    </li>
                  ))}
              </ul>
            )}
          </div>

          <div className="card flex flex-col gap-2 p-3">
            <span className="eyebrow">{ui('eyesTitle')}</span>
            <img
              src={assetBase + (view === 'demo' ? a.cameraDemo.path : a.cameraPolicy.path)}
              alt={ui('eyesAlt')}
              width={960}
              height={480}
              loading="lazy"
              className="w-full rounded-md"
              data-testid="camera-frames"
            />
            <p className="text-xs leading-relaxed text-faint">{ui(view === 'demo' ? 'eyesHintDemo' : 'eyesHintPolicy', { w: data.policy.imageSize[0], h: data.policy.imageSize[1] })}</p>
          </div>

          <p className="rounded-lg border border-warn/30 bg-warn/5 px-3 py-2 text-xs leading-relaxed text-muted" data-testid="learned-note">
            {ui('learnedNote', { best: best ? best.demos : 0, success: best ? best.success : 0, episodes: best ? best.episodes : 0 })}
          </p>
          <p className="text-[0.7rem] leading-relaxed text-faint" data-testid="robot-credit">
            {ui('robotCredit', { name: data.robot.name, license: data.robot.license })}
          </p>
        </div>
      </div>
    </div>
  )
}
