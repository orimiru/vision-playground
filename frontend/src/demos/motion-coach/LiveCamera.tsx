/**
 * Live camera: the pose model runs in the visitor's browser (On-device AI). The camera is
 * opened only from a tap, frames never leave the device, nothing is stored, and everything
 * is released on stop, when the tab is hidden and when the page is left.
 *
 * This is the part that depends on the visitor's device, so it is written to fail
 * legibly: real download progress, a stall timeout, GPU → CPU fallback at creation and at
 * inference, a diagnostics line that can be read back to us, and a way back to the sample.
 */
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { publicUrl } from '@/lib/assets'
import { CameraError, openCamera, stopStream, type CameraErrorKind, type Facing } from './camera'
import { COLOR, drawSeries, drawSkeleton } from './draw'
import { acquireLandmarker, DOWNLOAD_BYTES, gpuIsBroken, LandmarkerError, markGpuBroken, onGpuContextLost, releaseLandmarker, type Delegate, type LandmarkerErrorKind, type Loaded, type LoadProgress } from './landmarker'
import { JOINTS, sideDifference, type Joint } from './logic/angles'
import { ARM_RAISE, SQUAT, type RepState } from './logic/reps'
import { REFERENCE_POSE_IDS, type ReferencePoseId } from './logic/similarity'
import { FpsMeter } from './logic/smoothing'
import { EMPTY_SNAPSHOT, PoseTracker, SERIES_WINDOW_MS, type Snapshot } from './logic/tracker'

type RunState = 'idle' | 'starting' | 'running' | 'error'
type ErrorKind = CameraErrorKind | LandmarkerErrorKind
type LoadingStage = 'camera' | 'download' | 'init'

const UI = 'demos.motion-coach.ui'
const GUIDES: Record<Joint, readonly number[]> = { elbow: [], shoulder: [ARM_RAISE.exit, ARM_RAISE.enter], hip: [], knee: [SQUAT.enter, SQUAT.exit] }
const SNAPSHOT_INTERVAL_MS = 100
const OVERLAY_MAX_SIDE = 960
const SLOW_INFERENCE_MS = 40
const MB = 1024 * 1024

function errorKind(e: unknown): ErrorKind {
  if (e instanceof CameraError || e instanceof LandmarkerError) return e.kind
  return 'runtime'
}
const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e))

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

export default function LiveCamera({ onBackToSample }: { onBackToSample?: () => void }) {
  const { t } = useTranslation()
  const [run, setRun] = useState<RunState>('idle')
  const [stage, setStage] = useState<LoadingStage>('camera')
  const [progress, setProgress] = useState<LoadProgress | null>(null)
  const [error, setError] = useState<{ kind: ErrorKind; detail: string } | null>(null)
  const [lastError, setLastError] = useState('')
  const [paused, setPaused] = useState(false)
  const [started, setStarted] = useState(false)
  const [facing, setFacing] = useState<Facing>('user')
  const [mirror, setMirror] = useState(true)
  const [joint, setJoint] = useState<Joint>('shoulder')
  const [poseId, setPoseId] = useState<ReferencePoseId>('tPose')
  const [snap, setSnap] = useState<Snapshot>(EMPTY_SNAPSHOT)
  const [fps, setFps] = useState(0)
  const [inferMs, setInferMs] = useState(0)
  const [delegate, setDelegate] = useState<Delegate | null>(null)
  const [forcedCpu, setForcedCpu] = useState(gpuIsBroken())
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
  const live = useRef({ joint, run, facing })
  useEffect(() => {
    live.current = { joint, run, facing }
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
    }
    onGpuContextLost(null)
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
      setPaused(becauseHidden)
      setFps(0)
      setProgress(null)
    },
    [teardown],
  )

  const fail = useCallback(
    (e: unknown) => {
      teardown()
      const detail = errorText(e)
      setError({ kind: errorKind(e), detail })
      setLastError(detail)
      setRun('error')
    },
    [teardown],
  )

  const startLoop = useCallback(
    (session: number) => {
      let lastVideoTime = -1
      let lastSnapshotAt = 0
      let yieldNext = false
      let recovering = false
      let smoothedMs = 0

      /** The GPU path failed after it was created: carry on with the CPU without stopping the camera. */
      const fallBackToCpu = (reason: string) => {
        if (recovering || session !== sessionRef.current) return
        recovering = true
        loadedRef.current = null
        setLastError(`GPU → CPU: ${reason}`)
        markGpuBroken(reason)
        setForcedCpu(true)
        setDelegate(null)
        acquireLandmarker(base).then(
          (cpu) => {
            if (session !== sessionRef.current) return
            recovering = false
            loadedRef.current = cpu
            setDelegate(cpu.delegate)
          },
          (err: unknown) => {
            if (session === sessionRef.current) fail(err)
          },
        )
      }
      onGpuContextLost(() => fallBackToCpu('WebGL context lost'))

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
        lastVideoTime = video.currentTime
        if (!loaded) return

        const now = performance.now()
        let result
        try {
          result = loaded.landmarker.detectForVideo(video, now)
        } catch (e) {
          // The GPU path can fail only at the first inference (e.g. an unsupported texture format).
          if (loaded.delegate === 'GPU') return fallBackToCpu(errorText(e))
          return fail(new LandmarkerError('runtime', errorText(e)))
        }
        const took = performance.now() - now
        smoothedMs = smoothedMs ? smoothedMs + 0.2 * (took - smoothedMs) : took
        const image = result.landmarks[0] ?? []
        const world = result.worldLandmarks[0] ?? []
        const snapshot = tracker.update(image, world, now, video.videoWidth / video.videoHeight)
        const rate = fpsMeter.tick(now)
        yieldNext = took > SLOW_INFERENCE_MS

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
          setInferMs(smoothedMs)
        }
      }
      rafRef.current = requestAnimationFrame(frame)
    },
    [base, fail, fpsMeter, tracker],
  )

  /** Called from tap handlers only — the camera is never opened without a user gesture. */
  const start = useCallback(
    async (opts: { facing?: Facing } = {}) => {
      teardown()
      const session = sessionRef.current
      const alive = () => session === sessionRef.current
      const video = videoRef.current
      if (!video) return
      tracker.reset()
      setError(null)
      setPaused(false)
      setSnap(EMPTY_SNAPSHOT)
      setDelegate(null)
      setProgress(null)
      setStarted(true)
      setRun('starting')
      try {
        setStage('camera')
        const stream = await openCamera(opts.facing ?? live.current.facing)
        if (!alive()) return stopStream(stream)
        streamRef.current = stream
        video.srcObject = stream
        // The preview starts at once, so the visitor sees themselves while the model loads.
        const playing = video.play()
        playing.catch(() => undefined) // awaited below; this only silences an early bail-out
        setStage('download')
        acquiredRef.current = true
        const loaded = await acquireLandmarker(base, (p) => {
          if (!alive()) return
          setProgress(p)
          setStage(p.stage)
        })
        if (!alive()) return
        loadedRef.current = loaded
        setDelegate(loaded.delegate)
        if (loaded.gpuError) {
          setLastError(`GPU → CPU: ${loaded.gpuError}`)
          setForcedCpu(true)
        }
        try {
          await playing
        } catch (e) {
          if (!alive()) return
          throw new CameraError('unknown', errorText(e))
        }
        if (!alive()) return
        startLoop(session)
        setRun('running')
      } catch (e) {
        if (alive()) fail(e)
      }
    },
    [base, fail, startLoop, teardown, tracker],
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
      teardown()
    }
  }, [stop, teardown])

  useEffect(() => tracker.setReferencePose(poseId), [poseId, tracker])

  const onVideoSize = () => {
    const v = videoRef.current
    if (v?.videoWidth && v.videoHeight) setVideoAspect(v.videoWidth / v.videoHeight)
  }

  const switchCamera = () => {
    const next: Facing = facing === 'user' ? 'environment' : 'user'
    setFacing(next)
    setMirror(next === 'user') // a selfie view reads naturally mirrored; the rear camera does not
    if (run === 'running' || run === 'starting') void start({ facing: next })
  }
  /** Lets a visitor whose GPU path misbehaves (no skeleton, very slow) try the CPU path. */
  const useCpu = () => {
    markGpuBroken('switched to CPU by the visitor')
    setForcedCpu(true)
    setLastError('switched to CPU by the visitor')
    if (run === 'running' || run === 'starting') void start()
  }

  const active = run === 'running' || run === 'starting'
  const aspect = (active ? videoAspect : null) ?? 4 / 3
  const jointDiff = sideDifference(snap.angles[joint])
  const fraction = progress ? Math.min(1, progress.loaded / Math.max(1, progress.total)) : 0
  const diag = [
    `${t(`${UI}.diag.state`)}: ${run}${run === 'starting' ? `/${stage}` : ''}`,
    `${t(`${UI}.diag.delegate`)}: ${delegate ?? (forcedCpu ? 'CPU*' : '—')}`,
    `fps: ${run === 'running' ? Math.round(fps) : '—'}`,
    `${t(`${UI}.diag.infer`)}: ${run === 'running' && inferMs ? `${Math.round(inferMs)} ms` : '—'}`,
    `${t(`${UI}.diag.lastError`)}: ${lastError || '—'}`,
  ].join(' · ')

  return (
    <div className="flex flex-col gap-4" data-testid="mc-live" data-run={run} data-pose={snap.hasPose ? '1' : '0'} data-delegate={delegate ?? ''}>
      <div className="stage mx-auto w-full" style={{ aspectRatio: String(aspect), maxWidth: `calc(72dvh * ${aspect})`, minHeight: active ? undefined : 300 }}>
        {/* Mirroring is display-only: landmarks stay in camera coordinates. */}
        <div className="absolute inset-0" style={mirror ? { transform: 'scaleX(-1)' } : undefined}>
          <video
            ref={videoRef}
            className={`absolute inset-0 h-full w-full object-contain ${active ? '' : 'opacity-0'}`}
            playsInline
            muted
            autoPlay
            disablePictureInPicture
            onLoadedMetadata={onVideoSize}
            onResize={onVideoSize}
            data-testid="mc-camera-video"
          />
          <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full" data-testid="mc-camera-overlay" />
        </div>

        {run === 'running' && (
          <div className="pointer-events-none absolute left-2 top-2 flex flex-wrap gap-1.5 font-mono text-xs">
            <span className="rounded-md bg-ink/75 px-2 py-1 backdrop-blur" data-testid="mc-fps">
              {Math.round(fps)} {t(`${UI}.hud.fps`)}
            </span>
            {delegate && <span className="rounded-md bg-ink/75 px-2 py-1 text-muted backdrop-blur">{t(`${UI}.hud.${delegate === 'GPU' ? 'gpu' : 'cpu'}`)}</span>}
            {snap.hasPose && (
              <span className="rounded-md bg-ink/75 px-2 py-1 text-muted backdrop-blur" data-testid="mc-visibility">
                {t(`${UI}.hud.visibility`)} {Math.round(snap.visibility * 100)}%
              </span>
            )}
          </div>
        )}
        {run === 'running' && !delegate && (
          <p className="absolute inset-x-2 bottom-2 animate-pulse rounded-lg bg-ink/80 px-3 py-2 text-center text-xs backdrop-blur" role="status">
            {t(`${UI}.loading.switching`)}
          </p>
        )}
        {run === 'running' && delegate && !snap.hasPose && (
          <p className="absolute inset-x-2 bottom-2 rounded-lg bg-ink/80 px-3 py-2 text-center text-xs text-text backdrop-blur" role="status">
            {t(`${UI}.noPose`)}
          </p>
        )}
        {run === 'starting' && (
          <div className="absolute inset-x-2 bottom-2 flex flex-col gap-2 rounded-lg bg-ink/85 px-3 py-2.5 text-xs backdrop-blur" role="status" data-testid="mc-loading" data-stage={stage}>
            <span className="flex items-baseline justify-between gap-3">
              <span>{t(`${UI}.loading.${stage}`)}</span>
              {stage === 'download' && (
                <span className="font-mono tabular-nums text-muted" data-testid="mc-progress">
                  {((progress?.loaded ?? 0) / MB).toFixed(1)} / {(DOWNLOAD_BYTES / MB).toFixed(1)} MB
                </span>
              )}
            </span>
            {stage !== 'camera' && (
              <span className="h-1.5 w-full overflow-hidden rounded-full bg-raised" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(fraction * 100)}>
                <span className={`block h-full rounded-full bg-accent ${stage === 'init' ? 'animate-pulse' : ''}`} style={{ width: `${Math.round(fraction * 100)}%` }} />
              </span>
            )}
          </div>
        )}

        {run === 'idle' && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 px-4 py-4 text-center">
            {paused && <p className="max-w-xs text-xs text-warn">{t(`${UI}.paused`)}</p>}
            <button type="button" className="btn btn-primary min-h-12 px-6 text-base" onClick={() => void start()} data-testid="mc-start">
              {t(`${UI}.start.camera`)}
            </button>
            <p className="max-w-xs text-xs leading-relaxed text-muted" data-testid="mc-privacy">
              {t(`${UI}.privacy.camera`)}
            </p>
            <p className="max-w-xs text-xs leading-relaxed text-faint">{t(`${UI}.privacy.download`)}</p>
          </div>
        )}

        {run === 'error' && error && (
          <div role="alert" className="absolute inset-0 flex flex-col items-center justify-center gap-2 overflow-y-auto px-4 py-4 text-center" data-testid="mc-error" data-kind={error.kind}>
            <p className="font-medium">{t(`${UI}.errors.${error.kind}.title`)}</p>
            <p className="max-w-sm text-sm text-muted">{t(`${UI}.errors.${error.kind}.body`)}</p>
            <div className="mt-1 flex flex-wrap justify-center gap-2">
              {onBackToSample && (
                <button type="button" className="btn btn-primary" data-testid="mc-fallback-sample" onClick={onBackToSample}>
                  {t(`${UI}.errors.useSample`)}
                </button>
              )}
              <button type="button" className="btn" onClick={() => void start()} data-testid="mc-retry">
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
        <button type="button" className="btn" onClick={switchCamera} data-testid="mc-switch-camera" data-facing={facing}>
          {t(`${UI}.controls.switchCamera`)}
          <span className="text-muted">({t(`${UI}.controls.${facing === 'user' ? 'front' : 'back'}`)})</span>
        </button>
        <button type="button" className="btn" aria-pressed={mirror} onClick={() => setMirror((m) => !m)} data-testid="mc-mirror">
          {t(`${UI}.controls.mirror`)}
        </button>
        {started && (
          <button type="button" className="btn" onClick={() => tracker.resetCounts()} data-testid="mc-reset-counts">
            {t(`${UI}.controls.resetCounts`)}
          </button>
        )}
      </div>

      {started && (
        <div className="flex flex-col gap-2 rounded-xl border border-line px-3 py-2.5" data-testid="mc-diag-box">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs text-faint">{t(`${UI}.diag.title`)}</span>
            {!forcedCpu && (
              <button type="button" className="btn min-h-11 text-xs" onClick={useCpu} data-testid="mc-use-cpu">
                {t(`${UI}.diag.useCpu`)}
              </button>
            )}
          </div>
          <p className="select-all break-words font-mono text-[0.7rem] leading-relaxed text-muted" data-testid="mc-diag">
            {diag}
          </p>
          <p className="text-xs leading-relaxed text-faint">{t(`${UI}.diag.hint`)}</p>
        </div>
      )}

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
