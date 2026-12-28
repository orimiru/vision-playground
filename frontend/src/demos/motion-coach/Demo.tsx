import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { publicUrl } from '@/lib/assets'
import type { DemoProps } from '@/types/demo'
import { CameraError, openCamera, stopStream, type CameraErrorKind, type Facing } from './camera'
import { COLOR, drawSeries, drawSkeleton } from './draw'
import { acquireLandmarker, LandmarkerError, markGpuBroken, releaseLandmarker, type Delegate, type LandmarkerErrorKind, type Loaded, type ModelVariant } from './landmarker'
import { JOINTS, sideDifference, type Joint } from './logic/angles'
import { ARM_RAISE, SQUAT, type RepState } from './logic/reps'
import { REFERENCE_POSE_IDS, type ReferencePoseId } from './logic/similarity'
import { FpsMeter } from './logic/smoothing'
import { EMPTY_SNAPSHOT, PoseTracker, SERIES_WINDOW_MS, type Snapshot } from './logic/tracker'
import { sampleDataSchema } from './types'

type Mode = 'sample' | 'camera'
type RunState = 'idle' | 'starting' | 'running' | 'error'
type ErrorKind = CameraErrorKind | LandmarkerErrorKind | 'video'
type LoadingStage = 'camera' | 'model'

const UI = 'demos.motion-coach.ui'
const GUIDES: Record<Joint, readonly number[]> = { elbow: [], shoulder: [ARM_RAISE.exit, ARM_RAISE.enter], hip: [], knee: [SQUAT.enter, SQUAT.exit] }
const SNAPSHOT_INTERVAL_MS = 100
const OVERLAY_MAX_SIDE = 960
const SLOW_INFERENCE_MS = 40

class VideoError extends Error {}

function errorKind(e: unknown): ErrorKind {
  if (e instanceof CameraError || e instanceof LandmarkerError) return e.kind
  if (e instanceof VideoError) return 'video'
  return 'runtime'
}

// Switching sample re-mounts this component. If the visitor was watching a sample, carry
// on with the next one instead of making them press start again. Never used for the camera.
let resumeSampleUntil = 0

function Choice<T extends string>({ label, options, value, onChange, testId }: { label: string; options: Array<{ value: T; label: string }>; value: T; onChange: (v: T) => void; testId?: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex max-w-full flex-wrap gap-1 rounded-xl border border-line-strong p-1">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          data-testid={testId ? `${testId}-${o.value}` : undefined}
          onClick={() => onChange(o.value)}
          className="min-h-11 rounded-lg px-3 text-sm text-muted aria-checked:bg-raised aria-checked:text-text"
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

function Bar({ value, tone = 'accent' }: { value: number; tone?: 'accent' | 'positive' }) {
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-raised" aria-hidden="true">
      <div className={`h-full rounded-full ${tone === 'positive' ? 'bg-positive' : 'bg-accent'}`} style={{ width: `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%` }} />
    </div>
  )
}

function RepCard({ label, unit, state, testId }: { label: string; unit: string; state: RepState; testId: string }) {
  return (
    <div className="card flex flex-col gap-2 p-4">
      <span className="text-xs text-faint">{label}</span>
      <span className="font-mono text-4xl font-semibold tabular-nums leading-none">
        <span data-testid={testId}>{state.count}</span>
        <span className="ml-1 text-sm font-normal text-muted">{unit}</span>
      </span>
      <Bar value={state.progress} tone={state.phase === 'active' ? 'positive' : 'accent'} />
    </div>
  )
}

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="card flex flex-col gap-3 p-4">
      <h2 className="text-sm font-medium">{title}</h2>
      {children}
    </section>
  )
}

const deg = (v: number | null) => (v === null ? '—' : `${Math.round(v)}°`)

export default function Demo({ manifest, assetBase }: DemoProps) {
  const { t } = useTranslation()
  const videoAsset = manifest?.assets.video
  const sampleUrl = videoAsset ? assetBase + videoAsset.path : undefined
  const posterUrl = manifest?.assets.poster ? assetBase + manifest.assets.poster.path : undefined
  const sampleData = sampleDataSchema.safeParse(manifest?.data)
  const suggestedJoint: Joint = sampleData.success && sampleData.data.suggest === 'armRaise' ? 'shoulder' : 'knee'
  const sampleAspect = manifest?.conventions.imageWidth && manifest.conventions.imageHeight ? manifest.conventions.imageWidth / manifest.conventions.imageHeight : 4 / 3

  const [mode, setMode] = useState<Mode>(sampleUrl ? 'sample' : 'camera')
  const [run, setRun] = useState<RunState>('idle')
  const [stage, setStage] = useState<LoadingStage>('model')
  const [error, setError] = useState<{ kind: ErrorKind; detail: string; mode: Mode } | null>(null)
  const [paused, setPaused] = useState(false)
  const [plain, setPlain] = useState(false)
  const [started, setStarted] = useState(false)
  const [facing, setFacing] = useState<Facing>('user')
  const [mirror, setMirror] = useState(true)
  const [variant, setVariant] = useState<ModelVariant>('lite')
  const [joint, setJoint] = useState<Joint>(suggestedJoint)
  const [poseId, setPoseId] = useState<ReferencePoseId>('tPose')
  const [snap, setSnap] = useState<Snapshot>(EMPTY_SNAPSHOT)
  const [fps, setFps] = useState(0)
  const [delegate, setDelegate] = useState<Delegate | null>(null)
  const [videoAspect, setVideoAspect] = useState<number | null>(null)

  const videoRef = useRef<HTMLVideoElement>(null)
  const overlayRef = useRef<HTMLCanvasElement>(null)
  const graphRef = useRef<HTMLCanvasElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const loadedRef = useRef<Loaded | null>(null)
  const acquiredRef = useRef(false)
  const sessionRef = useRef(0)
  const rafRef = useRef(0)
  const [tracker] = useState(() => new PoseTracker())
  const [fpsMeter] = useState(() => new FpsMeter())
  // Values the animation loop and the listeners read without being re-created.
  const live = useRef({ joint, mode, run, facing, variant })
  useEffect(() => {
    live.current = { joint, mode, run, facing, variant }
  })

  const base = publicUrl('demos/motion-coach/')

  /** Stop everything that holds a resource. Safe to call at any time, any number of times. */
  const teardown = useCallback(() => {
    sessionRef.current++
    cancelAnimationFrame(rafRef.current)
    stopStream(streamRef.current)
    streamRef.current = null
    const video = videoRef.current
    if (video) {
      video.pause()
      video.srcObject = null
      video.removeAttribute('src')
      video.load()
    }
    if (acquiredRef.current) releaseLandmarker()
    acquiredRef.current = false
    loadedRef.current = null
    const canvas = overlayRef.current
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
    fpsMeter.reset()
  }, [fpsMeter])

  const stop = useCallback(
    (becauseHidden = false) => {
      teardown()
      setRun('idle')
      setPlain(false)
      setPaused(becauseHidden)
      setFps(0)
    },
    [teardown],
  )

  const fail = useCallback(
    (e: unknown, failedMode: Mode) => {
      teardown()
      setError({ kind: errorKind(e), detail: e instanceof Error ? e.message : String(e), mode: failedMode })
      setRun('error')
    },
    [teardown],
  )

  const startLoop = useCallback(
    (session: number) => {
      let lastVideoTime = -1
      let lastSnapshotAt = 0
      let yieldNext = false
      const frame = () => {
        if (session !== sessionRef.current) return
        rafRef.current = requestAnimationFrame(frame)
        // After a slow inference leave one frame to the page, so taps and scrolling stay
        // responsive on devices where the model cannot keep up with the display.
        if (yieldNext) {
          yieldNext = false
          return
        }
        const video = videoRef.current
        const loaded = loadedRef.current
        if (!video || video.readyState < 2 || video.paused || !video.videoWidth) return
        if (video.currentTime === lastVideoTime) return // no new frame yet
        if (video.currentTime < lastVideoTime - 0.25) tracker.resetCounts() // the sample clip looped
        lastVideoTime = video.currentTime
        if (!loaded) return

        const now = performance.now()
        let result
        try {
          result = loaded.landmarker.detectForVideo(video, now)
        } catch (e) {
          loadedRef.current = null
          if (loaded.delegate !== 'GPU') return fail(new LandmarkerError('runtime', e instanceof Error ? e.message : String(e)), live.current.mode)
          // The GPU path can fail only at the first inference (e.g. a lost WebGL context).
          markGpuBroken()
          acquireLandmarker(base, loaded.variant).then(
            (cpu) => {
              if (session !== sessionRef.current) return
              loadedRef.current = cpu
              setDelegate(cpu.delegate)
            },
            (err: unknown) => {
              if (session === sessionRef.current) fail(err, live.current.mode)
            },
          )
          return
        }
        const image = result.landmarks[0] ?? []
        const world = result.worldLandmarks[0] ?? []
        const snapshot = tracker.update(image, world, now, video.videoWidth / video.videoHeight)
        const rate = fpsMeter.tick(now)
        yieldNext = performance.now() - now > SLOW_INFERENCE_MS

        const canvas = overlayRef.current
        if (canvas) {
          const scale = Math.min(1, OVERLAY_MAX_SIDE / Math.max(video.videoWidth, video.videoHeight))
          const w = Math.round(video.videoWidth * scale)
          const h = Math.round(video.videoHeight * scale)
          if (canvas.width !== w || canvas.height !== h) {
            canvas.width = w
            canvas.height = h
          }
          const ctx = canvas.getContext('2d')
          if (ctx) drawSkeleton(ctx, image, w, h)
        }
        const j = live.current.joint
        if (graphRef.current) drawSeries(graphRef.current, tracker.series[j], now, SERIES_WINDOW_MS, GUIDES[j])
        if (now - lastSnapshotAt >= SNAPSHOT_INTERVAL_MS) {
          lastSnapshotAt = now
          setSnap(snapshot)
          setFps(rate)
        }
      }
      rafRef.current = requestAnimationFrame(frame)
    },
    [base, fail, fpsMeter, tracker],
  )

  /** Called from tap handlers only — the camera is never opened without a user gesture. */
  const start = useCallback(
    async (kind: Mode, opts: { plain?: boolean; facing?: Facing; variant?: ModelVariant } = {}) => {
      teardown()
      const session = sessionRef.current
      const alive = () => session === sessionRef.current
      const video = videoRef.current
      if (!video) return
      tracker.reset()
      setMode(kind)
      setError(null)
      setPaused(false)
      setPlain(!!opts.plain)
      setSnap(EMPTY_SNAPSHOT)
      setDelegate(null)
      setStarted(true)
      setRun('starting')
      try {
        if (kind === 'camera') {
          setStage('camera')
          const stream = await openCamera(opts.facing ?? live.current.facing)
          if (!alive()) return stopStream(stream)
          streamRef.current = stream
          video.loop = false
          video.srcObject = stream
        } else {
          if (!sampleUrl) throw new VideoError('no sample clip')
          video.loop = true
          video.src = sampleUrl
        }
        // The camera preview starts at once; the sample clip waits for the model so that
        // its first repetition is not missed.
        let playing = kind === 'camera' ? video.play() : null
        playing?.catch(() => undefined) // awaited below; this only silences an early bail-out
        setStage('model')
        if (!opts.plain) {
          acquiredRef.current = true
          const loaded = await acquireLandmarker(base, opts.variant ?? live.current.variant)
          if (!alive()) return
          loadedRef.current = loaded
          setDelegate(loaded.delegate)
        }
        try {
          playing ??= video.play()
          await playing
        } catch (e) {
          if (!alive()) return
          throw kind === 'sample' ? new VideoError(e instanceof Error ? e.message : String(e)) : new CameraError('unknown', String(e))
        }
        if (!alive()) return
        startLoop(session)
        setRun('running')
      } catch (e) {
        if (alive()) fail(e, kind)
      }
    },
    [base, fail, sampleUrl, startLoop, teardown, tracker],
  )

  // Release the camera and the model when leaving: unmount, tab hidden, page unloading.
  useEffect(() => {
    const onHidden = () => {
      if (document.visibilityState === 'hidden' && live.current.run !== 'idle' && live.current.run !== 'error') stop(true)
    }
    const onPageHide = () => teardown()
    document.addEventListener('visibilitychange', onHidden)
    window.addEventListener('pagehide', onPageHide)
    return () => {
      document.removeEventListener('visibilitychange', onHidden)
      window.removeEventListener('pagehide', onPageHide)
      if (live.current.mode === 'sample' && live.current.run === 'running') resumeSampleUntil = performance.now() + 1500
      teardown()
    }
  }, [stop, teardown])

  useEffect(() => {
    if (!sampleUrl || performance.now() >= resumeSampleUntil) return
    const id = requestAnimationFrame(() => {
      resumeSampleUntil = 0
      void start('sample')
    })
    return () => cancelAnimationFrame(id)
    // Only on mount: continues playback after a sample switch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => tracker.setReferencePose(poseId), [poseId, tracker])

  const onVideoSize = () => {
    const v = videoRef.current
    if (v?.videoWidth && v.videoHeight) setVideoAspect(v.videoWidth / v.videoHeight)
  }

  const chooseMode = (m: Mode) => {
    if (m === mode) return
    if (run !== 'idle') stop()
    setError(null)
    setVideoAspect(null)
    setMode(m)
  }
  const switchCamera = () => {
    const next: Facing = facing === 'user' ? 'environment' : 'user'
    setFacing(next)
    setMirror(next === 'user') // a selfie view reads naturally mirrored; the rear camera does not
    if (run === 'running' || run === 'starting') void start('camera', { facing: next })
  }
  const chooseVariant = (v: ModelVariant) => {
    if (v === variant) return
    setVariant(v)
    if ((run === 'running' || run === 'starting') && !plain) void start(mode, { variant: v })
  }

  const active = run === 'running' || run === 'starting'
  const aspect = (active ? videoAspect : null) ?? (mode === 'sample' ? sampleAspect : 4 / 3)
  const flip = mode === 'camera' && mirror
  const jointDiff = sideDifference(snap.angles[joint])

  return (
    <div className="flex flex-col gap-4" data-testid="mc-root" data-run={run} data-mode={mode} data-pose={snap.hasPose ? '1' : '0'} data-delegate={delegate ?? ''}>
      <div className="flex flex-wrap items-center gap-2">
        <Choice
          label={t(`${UI}.mode.label`)}
          testId="mc-mode"
          value={mode}
          onChange={chooseMode}
          options={[
            ...(sampleUrl ? [{ value: 'sample' as const, label: t(`${UI}.mode.sample`) }] : []),
            { value: 'camera' as const, label: t(`${UI}.mode.camera`) },
          ]}
        />
        <Choice
          label={t(`${UI}.controls.model`)}
          testId="mc-model"
          value={variant}
          onChange={chooseVariant}
          options={[
            { value: 'lite', label: t(`${UI}.controls.lite`) },
            { value: 'full', label: t(`${UI}.controls.full`) },
          ]}
        />
      </div>

      <div className="stage mx-auto w-full" style={{ aspectRatio: String(aspect), maxWidth: `calc(72dvh * ${aspect})`, minHeight: active ? undefined : 264 }}>
        {/* Mirroring is display-only: landmarks stay in camera coordinates. */}
        <div className="absolute inset-0" style={flip ? { transform: 'scaleX(-1)' } : undefined}>
          <video
            ref={videoRef}
            className={`absolute inset-0 h-full w-full object-contain ${active ? '' : 'opacity-0'}`}
            playsInline
            muted
            autoPlay
            disablePictureInPicture
            onLoadedMetadata={onVideoSize}
            onResize={onVideoSize}
            data-testid="mc-video"
          />
          <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full" data-testid="mc-overlay" />
        </div>

        {run === 'running' && (
          <div className="pointer-events-none absolute left-2 top-2 flex flex-wrap gap-1.5 font-mono text-xs">
            {!plain && (
              <span className="rounded-md bg-ink/75 px-2 py-1 backdrop-blur" data-testid="mc-fps">
                {Math.round(fps)} {t(`${UI}.hud.fps`)}
              </span>
            )}
            {delegate && <span className="rounded-md bg-ink/75 px-2 py-1 text-muted backdrop-blur">{t(`${UI}.hud.${delegate === 'GPU' ? 'gpu' : 'cpu'}`)}</span>}
            {snap.hasPose && (
              <span className="rounded-md bg-ink/75 px-2 py-1 text-muted backdrop-blur" data-testid="mc-visibility">
                {t(`${UI}.hud.visibility`)} {Math.round(snap.visibility * 100)}%
              </span>
            )}
          </div>
        )}
        {run === 'running' && (plain || !snap.hasPose) && (
          <p className="absolute inset-x-2 bottom-2 rounded-lg bg-ink/80 px-3 py-2 text-center text-xs text-text backdrop-blur" role="status">
            {t(plain ? `${UI}.plain` : `${UI}.noPose`)}
          </p>
        )}
        {run === 'starting' && (
          <p className="absolute inset-x-2 bottom-2 animate-pulse rounded-lg bg-ink/80 px-3 py-2 text-center text-xs backdrop-blur" role="status" data-testid="mc-loading">
            {t(`${UI}.loading.${stage}`)}
          </p>
        )}

        {run === 'idle' && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 px-4 py-4 text-center">
            {mode === 'sample' && posterUrl && <img src={posterUrl} alt="" className="absolute inset-0 h-full w-full object-cover opacity-35" />}
            {paused && <p className="relative max-w-xs text-xs text-warn">{t(`${UI}.paused`)}</p>}
            <button type="button" className="btn btn-primary relative min-h-12 px-6 text-base" onClick={() => void start(mode)} data-testid="mc-start">
              {t(`${UI}.start.${mode}`)}
            </button>
            <p className="relative max-w-xs text-xs leading-relaxed text-muted" data-testid="mc-privacy">
              {t(`${UI}.privacy.${mode}`)}
            </p>
          </div>
        )}

        {run === 'error' && error && (
          <div role="alert" className="absolute inset-0 flex flex-col items-center justify-center gap-2 overflow-y-auto px-4 py-4 text-center" data-testid="mc-error" data-kind={error.kind}>
            <p className="font-medium">{t(`${UI}.errors.${error.kind}.title`)}</p>
            <p className="max-w-sm text-sm text-muted">{t(`${UI}.errors.${error.kind}.body`)}</p>
            <div className="mt-1 flex flex-wrap justify-center gap-2">
              {sampleUrl && error.kind !== 'video' && (
                <button
                  type="button"
                  className="btn btn-primary"
                  data-testid="mc-fallback-sample"
                  // When the AI itself cannot run, the clip can still be shown, clearly labelled as un-analysed.
                  onClick={() => void start('sample', { plain: error.mode === 'sample' || error.kind === 'noWasm' })}
                >
                  {t(error.mode === 'sample' || error.kind === 'noWasm' ? `${UI}.errors.playPlain` : `${UI}.errors.useSample`)}
                </button>
              )}
              <button type="button" className="btn" onClick={() => void start(error.mode)} data-testid="mc-retry">
                {t(`${UI}.errors.retry`)}
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="flex flex-wrap gap-2">
        {active && (
          <button type="button" className="btn" onClick={() => stop()} data-testid="mc-stop">
            {t(`${UI}.start.stop`)}
          </button>
        )}
        {mode === 'camera' && (
          <>
            <button type="button" className="btn" onClick={switchCamera} data-testid="mc-switch-camera" data-facing={facing}>
              {t(`${UI}.controls.switchCamera`)}
              <span className="text-muted">({t(`${UI}.controls.${facing === 'user' ? 'front' : 'back'}`)})</span>
            </button>
            <button type="button" className="btn" aria-pressed={mirror} onClick={() => setMirror((m) => !m)} data-testid="mc-mirror">
              {t(`${UI}.controls.mirror`)}
            </button>
          </>
        )}
        {started && (
          <button type="button" className="btn" onClick={() => tracker.resetCounts()} data-testid="mc-reset-counts">
            {t(`${UI}.controls.resetCounts`)}
          </button>
        )}
      </div>

      {started && (
        <div className="grid gap-3 lg:grid-cols-2">
          <div className="grid grid-cols-2 gap-3">
            <RepCard label={t(`${UI}.reps.armRaise`)} unit={t(`${UI}.reps.unit`)} state={snap.armRaise} testId="mc-reps-arm" />
            <RepCard label={t(`${UI}.reps.squat`)} unit={t(`${UI}.reps.unit`)} state={snap.squat} testId="mc-reps-squat" />
          </div>

          <Panel title={t(`${UI}.challenge.title`)}>
            <Choice label={t(`${UI}.challenge.pose`)} testId="mc-pose" value={poseId} onChange={setPoseId} options={REFERENCE_POSE_IDS.map((id) => ({ value: id, label: t(`${UI}.challenge.${id}`) }))} />
            <div className="flex items-end justify-between gap-3">
              <div className="flex flex-col">
                <span className="text-xs text-faint">{t(`${UI}.similarity.label`)}</span>
                <span className="font-mono text-2xl font-semibold tabular-nums leading-tight" data-testid="mc-similarity">
                  {snap.similarity === null ? '—' : Math.round(snap.similarity)}
                  {snap.similarity !== null && <span className="ml-1 text-sm font-normal text-muted">{t(`${UI}.similarity.unit`)}</span>}
                </span>
              </div>
              <span className={`text-sm ${snap.hold.done ? 'font-medium text-positive' : 'text-muted'}`} data-testid="mc-hold" data-done={snap.hold.done ? '1' : '0'}>
                {snap.hold.done ? t(`${UI}.challenge.done`) : snap.hold.holding ? t(`${UI}.challenge.holding`) : snap.similarity === null ? t(`${UI}.similarity.unknown`) : t(`${UI}.challenge.waiting`)}
              </span>
            </div>
            <Bar value={snap.hold.progress} tone={snap.hold.done ? 'positive' : 'accent'} />
            <div className="flex items-center justify-between gap-3">
              <span className="text-xs text-faint">{t(`${UI}.challenge.lead`)}</span>
              {snap.hold.done && (
                <button type="button" className="btn" onClick={() => tracker.resetChallenge()}>
                  {t(`${UI}.challenge.again`)}
                </button>
              )}
            </div>
          </Panel>

          <Panel title={t(`${UI}.graph.title`)}>
            <Choice label={t(`${UI}.graph.pick`)} testId="mc-joint" value={joint} onChange={setJoint} options={JOINTS.map((j) => ({ value: j, label: t(`${UI}.angles.${j}`) }))} />
            <canvas ref={graphRef} className="h-40 w-full" role="img" aria-label={t(`${UI}.graph.alt`)} data-testid="mc-graph" />
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-4 rounded" style={{ background: COLOR.left }} />
                {t(`${UI}.angles.left`)} {deg(snap.angles[joint].left)}
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-4 rounded" style={{ background: COLOR.right }} />
                {t(`${UI}.angles.right`)} {deg(snap.angles[joint].right)}
              </span>
              <span data-testid="mc-diff">
                {t(`${UI}.angles.diff`)} {deg(jointDiff)}
              </span>
            </div>
          </Panel>

          <Panel title={t(`${UI}.angles.title`)}>
            <table className="w-full text-sm" data-testid="mc-angles">
              <thead>
                <tr className="text-xs text-faint">
                  <th scope="col" className="py-1 text-left font-normal">
                    {t(`${UI}.angles.joint`)}
                  </th>
                  <th scope="col" className="py-1 text-right font-normal" style={{ color: COLOR.left }}>
                    {t(`${UI}.angles.left`)}
                  </th>
                  <th scope="col" className="py-1 text-right font-normal" style={{ color: COLOR.right }}>
                    {t(`${UI}.angles.right`)}
                  </th>
                  <th scope="col" className="py-1 text-right font-normal">
                    {t(`${UI}.angles.diff`)}
                  </th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {JOINTS.map((j) => (
                  <tr key={j} className="border-t border-line">
                    <th scope="row" className="py-2 text-left font-sans font-normal text-muted">
                      {t(`${UI}.angles.${j}`)}
                    </th>
                    <td className="py-2 text-right">{deg(snap.angles[j].left)}</td>
                    <td className="py-2 text-right">{deg(snap.angles[j].right)}</td>
                    <td className="py-2 text-right text-muted">{deg(sideDifference(snap.angles[j]))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-xs text-faint">{t(`${UI}.angles.note`)}</p>
          </Panel>
        </div>
      )}
    </div>
  )
}
