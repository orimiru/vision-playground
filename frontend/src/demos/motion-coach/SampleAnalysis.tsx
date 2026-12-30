/**
 * Sample analysis: replays keypoints that a pose model computed in advance, in sync with
 * the clip, and derives everything else (angles, repetitions, tempo, range of motion,
 * posture shares) from them in the browser. No model is downloaded or run here.
 */
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { ParameterSlider } from '@/components/Controls'
import { ErrorState, LoadingState } from '@/components/States'
import { fetchBinary } from '@/lib/assets'
import { typedArrayFor, type Manifest } from '@/lib/manifest'
import { COLOR, drawBadge, drawLeanGuide, drawSkeleton, drawTimeline, timelineFraction } from './draw'
import { analyze, computeSeries, repAt, repsDoneAt, runsAtOrAbove, SPECS, type Analysis, type Series } from './logic/analysis'
import { LM } from './logic/angles'
import { frameAt, makeTrack, poseAt, TRACK_MIN_SCORE, type PoseTrack } from './logic/track'
import type { SampleData } from './types'

const UI = 'demos.motion-coach.ui'
const SPEEDS = [1, 0.5, 0.25] as const
const OVERLAY_MAX_SIDE = 1280

type VideoWithFrameCallback = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number
  cancelVideoFrameCallback?: (handle: number) => void
}

const deg = (v: number | null | undefined) => (v === null || v === undefined ? '—' : `${Math.round(v)}°`)
const sec = (v: number | null | undefined) => (v === null || v === undefined ? '—' : v.toFixed(1))
const pct = (v: number) => `${Math.round(v * 100)}%`

function TempoBar({ go, hold, back }: { go: number; hold: number; back: number }) {
  const total = Math.max(1e-6, go + hold + back)
  return (
    <span className="flex h-1.5 w-full overflow-hidden rounded-full bg-raised" aria-hidden="true">
      <span className="bg-accent" style={{ width: `${(go / total) * 100}%` }} />
      <span className="bg-positive" style={{ width: `${(hold / total) * 100}%` }} />
      <span className="bg-accent-soft" style={{ width: `${(back / total) * 100}%` }} />
    </span>
  )
}

export default function SampleAnalysis({ manifest, assetBase, data }: { manifest: Manifest; assetBase: string; data: SampleData }) {
  const { t } = useTranslation()
  const spec = SPECS[data.exercise]
  const X = `${UI}.exercise.${data.exercise}`
  const videoUrl = manifest.assets.video ? assetBase + manifest.assets.video.path : undefined
  const posterUrl = manifest.assets.poster ? assetBase + manifest.assets.poster.path : undefined
  const poseAsset = manifest.assets.pose
  const width = manifest.conventions.imageWidth ?? 4
  const height = manifest.conventions.imageHeight ?? 3
  const aspect = width / height

  const [track, setTrack] = useState<PoseTrack | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [target, setTarget] = useState(spec.target.initial)
  const [playing, setPlaying] = useState(false)
  const [videoFailed, setVideoFailed] = useState(false)
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number]>(1)
  const [frame, setFrame] = useState(data.posterFrame)
  const [everPlayed, setEverPlayed] = useState(false)

  const videoRef = useRef<VideoWithFrameCallback>(null)
  const overlayRef = useRef<HTMLCanvasElement>(null)
  const timelineRef = useRef<HTMLCanvasElement>(null)
  /** Until the video has shown a frame of its own, the poster is what is on screen. */
  const startedRef = useRef(false)
  const mediaTimeRef = useRef<number | null>(null)
  const scrubbing = useRef(false)

  // The pose track: one small binary file.
  useEffect(() => {
    if (!poseAsset) return
    const abort = new AbortController()
    fetchBinary(assetBase + poseAsset.path, abort.signal)
      .then((buf) => {
        const arr = typedArrayFor(poseAsset, buf)
        if (!(arr instanceof Int16Array)) throw new Error('pose asset is not int16')
        setTrack(makeTrack(arr, { fps: data.fps, frameCount: data.frameCount, width, height, coordScale: data.coordScale, scoreScale: data.scoreScale }))
      })
      .catch((e: unknown) => {
        if (!(e instanceof DOMException && e.name === 'AbortError')) setLoadError(e instanceof Error ? e.message : String(e))
      })
    return () => abort.abort()
  }, [assetBase, poseAsset, data, width, height, attempt])

  const series: Series | null = useMemo(() => (track ? computeSeries(track, data.exercise) : null), [track, data.exercise])
  const analysis: Analysis | null = useMemo(() => (series ? analyze(series, data.exercise, target) : null), [series, data.exercise, target])
  const live = useRef({ track, series, analysis, target })
  useEffect(() => {
    live.current = { track, series, analysis, target }
  })

  // Draw loop: skeleton on the frame that is on screen, playhead on the timeline.
  useEffect(() => {
    if (!track) return
    const video = videoRef.current
    let raf = 0
    let vfc = 0
    let lastFrame = -1
    let lastTarget = NaN
    const onVideoFrame = (_now: number, meta: { mediaTime: number }) => {
      mediaTimeRef.current = meta.mediaTime
      startedRef.current = true
      if (video?.requestVideoFrameCallback) vfc = video.requestVideoFrameCallback(onVideoFrame)
    }
    if (video?.requestVideoFrameCallback) vfc = video.requestVideoFrameCallback(onVideoFrame)

    const tick = () => {
      raf = requestAnimationFrame(tick)
      const { track: tr, series: se, analysis: an, target: tg } = live.current
      if (!tr || !se || !an) return
      let f = data.posterFrame
      if (video && startedRef.current) {
        // The frame callback names the exact frame on screen; currentTime is the fallback
        // (and the truth while paused or seeking).
        const t0 = !video.paused && !video.seeking && mediaTimeRef.current !== null ? mediaTimeRef.current : video.currentTime
        f = frameAt(tr, t0)
      }
      if (f === lastFrame && tg === lastTarget) return
      lastFrame = f
      lastTarget = tg

      const canvas = overlayRef.current
      if (canvas) {
        const scale = Math.min(1, OVERLAY_MAX_SIDE / Math.max(tr.width, tr.height)) * Math.min(window.devicePixelRatio || 1, 2)
        const w = Math.round(tr.width * Math.min(scale, 2))
        const h = Math.round(tr.height * Math.min(scale, 2))
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w
          canvas.height = h
        }
        const ctx = canvas.getContext('2d')
        if (ctx) {
          const { image } = poseAt(tr, f)
          drawSkeleton(ctx, image, w, h, TRACK_MIN_SCORE, false) // the face is blurred: no dot on it
          const at = (i: number) => ({ x: image[i]!.x * w, y: image[i]!.y * h, seen: (image[i]!.visibility ?? 0) >= TRACK_MIN_SCORE })
          if (spec.metric === 'lean') {
            const shoulder = drawLeanGuide(ctx, image, w, h, TRACK_MIN_SCORE)
            if (shoulder) drawBadge(ctx, shoulder.x + w * 0.03, shoulder.y - h * 0.04, deg(se.lean[f]), w, h, COLOR.positive)
          } else {
            const [l, r] = spec.metric === 'knee' ? [LM.leftKnee, LM.rightKnee] : [LM.leftShoulder, LM.rightShoulder]
            const pl = at(l)
            const pr = at(r)
            // Labels go outward from the body so they do not sit on top of each other.
            const leftIsRightmost = pl.x >= pr.x
            const off = w * 0.03
            if (pl.seen && se.left[f] !== null) drawBadge(ctx, leftIsRightmost ? pl.x + off : pl.x - off - w * 0.12, pl.y, deg(se.left[f]), w, h, COLOR.left)
            if (pr.seen && se.right[f] !== null) drawBadge(ctx, leftIsRightmost ? pr.x - off - w * 0.12 : pr.x + off, pr.y, deg(se.right[f]), w, h, COLOR.right)
          }
        }
      }
      if (timelineRef.current) {
        drawTimeline(timelineRef.current, {
          values: se.primary,
          left: spec.metric === 'lean' ? undefined : se.left,
          right: spec.metric === 'lean' ? undefined : se.right,
          range: spec.range,
          // Lift: shade the time spent beyond the caution line. Others: shade each repetition.
          spans: spec.metric === 'lean' ? runsAtOrAbove(se.lean, tg).map((r) => ({ ...r, ok: false })) : an.reps.map((r) => ({ start: r.start, end: r.end, ok: r.ok })),
          target: tg,
          frame: f,
        })
      }
      setFrame(f)
    }
    raf = requestAnimationFrame(tick)
    const onResize = () => {
      lastFrame = -1
    }
    window.addEventListener('resize', onResize)
    return () => {
      cancelAnimationFrame(raf)
      if (video?.cancelVideoFrameCallback) video.cancelVideoFrameCallback(vfc)
      window.removeEventListener('resize', onResize)
    }
  }, [track, data.posterFrame, spec])

  // Start by itself when the browser allows a muted inline video to (it is the whole point
  // of the page); where it does not — Low Power Mode, reduced motion — the play button stays.
  useEffect(() => {
    const video = videoRef.current
    if (!track || !video || !videoUrl) return
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return
    video.play().catch(() => undefined)
  }, [track, videoUrl])

  useEffect(() => {
    const video = videoRef.current
    if (video) video.playbackRate = speed
  }, [speed, track])

  // A clip that keeps playing in a hidden tab only burns battery.
  useEffect(() => {
    const onHidden = () => {
      if (document.visibilityState === 'hidden') videoRef.current?.pause()
    }
    document.addEventListener('visibilitychange', onHidden)
    return () => document.removeEventListener('visibilitychange', onHidden)
  }, [])

  const toggle = useCallback(() => {
    const video = videoRef.current
    if (!video) return
    if (video.paused) video.play().catch(() => setVideoFailed(true))
    else video.pause()
  }, [])

  const seekToFrame = useCallback(
    (f: number) => {
      const video = videoRef.current
      if (!video || !track || videoFailed) return
      startedRef.current = true
      mediaTimeRef.current = null
      // Aim at the middle of the frame so rounding never lands on its neighbour.
      video.currentTime = Math.min(Math.max(0, (f + 0.5) / track.fps), Math.max(0, (track.frameCount - 0.5) / track.fps))
    },
    [track, videoFailed],
  )

  const scrub = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!track || !timelineRef.current) return
    seekToFrame(Math.round(timelineFraction(timelineRef.current, e.clientX) * (track.frameCount - 1)))
  }

  if (!poseAsset) return <ErrorState detail="manifest has no pose asset" />
  if (loadError) {
    return (
      <ErrorState
        detail={loadError}
        onRetry={() => {
          setLoadError(null)
          setAttempt((n) => n + 1)
        }}
      />
    )
  }
  if (!track || !series || !analysis) return <LoadingState label={t(`${UI}.sample.loading`)} />

  const done = repsDoneAt(analysis.reps, frame)
  const activeRep = repAt(analysis.reps, frame)
  const total = analysis.reps.length
  const okCount = analysis.reps.filter((r) => r.ok).length
  const current = series.primary[frame]
  const rom = analysis.min !== null && analysis.max !== null ? analysis.max - analysis.min : null

  return (
    <div className="flex flex-col gap-4" data-testid="mc-sample" data-exercise={data.exercise} data-frame={frame} data-playing={playing ? '1' : '0'} data-reps={total} data-done={done}>
      <div className="stage mx-auto w-full" style={{ aspectRatio: String(aspect), maxWidth: `calc(70dvh * ${aspect})` }}>
        {posterUrl && <img src={posterUrl} alt="" className="absolute inset-0 h-full w-full object-contain" />}
        {videoUrl && !videoFailed && (
          <video
            ref={videoRef}
            className="absolute inset-0 h-full w-full object-contain"
            src={videoUrl}
            poster={posterUrl}
            playsInline
            muted
            loop
            preload="auto"
            disablePictureInPicture
            onPlay={() => {
              setPlaying(true)
              setEverPlayed(true)
            }}
            onPlaying={() => {
              startedRef.current = true
            }}
            onPause={() => setPlaying(false)}
            onSeeked={() => {
              mediaTimeRef.current = null
            }}
            onError={() => setVideoFailed(true)}
            onClick={toggle}
            data-testid="mc-video"
          />
        )}
        <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full" data-testid="mc-overlay" />
        <span className="pointer-events-none absolute left-2 top-2 rounded-md bg-ink/75 px-2 py-1 font-mono text-[0.7rem] text-muted backdrop-blur" data-testid="mc-replay-label">
          {t(`${UI}.sample.replayLabel`)}
        </span>
        {!playing && !everPlayed && !videoFailed && (
          <button type="button" onClick={toggle} className="absolute inset-0 m-auto flex h-16 w-16 items-center justify-center rounded-full bg-ink/70 text-text backdrop-blur" aria-label={t(`${UI}.sample.play`)} data-testid="mc-play-big">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M8 5v14l11-7z" />
            </svg>
          </button>
        )}
        {videoFailed && (
          <p className="absolute inset-x-2 bottom-2 rounded-lg bg-ink/80 px-3 py-2 text-center text-xs text-text backdrop-blur" role="status" data-testid="mc-video-failed">
            {t(`${UI}.sample.videoFailed`)}
          </p>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className="btn min-w-24" onClick={toggle} disabled={videoFailed} data-testid="mc-play">
          {t(playing ? `${UI}.sample.pause` : `${UI}.sample.play`)}
        </button>
        <div role="radiogroup" aria-label={t(`${UI}.sample.speed`)} className="inline-flex rounded-xl border border-line-strong p-1">
          {SPEEDS.map((s) => (
            <button key={s} type="button" role="radio" aria-checked={s === speed} onClick={() => setSpeed(s)} className="min-h-11 min-w-12 rounded-lg px-2 font-mono text-sm text-muted aria-checked:bg-raised aria-checked:text-text" data-testid={`mc-speed-${s}`}>
              {s === 1 ? '1×' : s === 0.5 ? '½×' : '¼×'}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="card flex flex-col gap-1 p-4">
          <span className="text-xs text-faint">{t(`${X}.count`)}</span>
          <span className="font-mono text-4xl font-semibold tabular-nums leading-none">
            <span data-testid="mc-count">{done}</span>
            <span className="ml-1 text-base font-normal text-muted">/ {total}</span>
          </span>
          <span className="text-xs text-muted">{activeRep >= 0 ? t(`${UI}.sample.inProgress`, { n: activeRep + 1 }) : ' '}</span>
        </div>
        <div className="card flex flex-col gap-1 p-4">
          <span className="text-xs text-faint">{t(`${X}.metric`)}</span>
          <span className="font-mono text-4xl font-semibold tabular-nums leading-none" data-testid="mc-current">
            {deg(current)}
          </span>
          <span className="text-xs text-muted">{t(`${X}.metricHint`)}</span>
        </div>
      </div>

      <section className="card flex flex-col gap-3 p-4">
        <div className="flex items-baseline justify-between gap-3">
          <h2 className="text-sm font-medium">{t(`${X}.timeline`)}</h2>
          <span className="text-xs text-faint">{t(`${UI}.sample.scrubHint`)}</span>
        </div>
        <canvas
          ref={timelineRef}
          className="h-36 w-full cursor-pointer touch-none"
          role="img"
          aria-label={t(`${UI}.sample.timelineAlt`)}
          onPointerDown={(e) => {
            scrubbing.current = true
            e.currentTarget.setPointerCapture(e.pointerId)
            videoRef.current?.pause()
            scrub(e)
          }}
          onPointerMove={(e) => {
            if (scrubbing.current) scrub(e)
          }}
          onPointerUp={() => {
            scrubbing.current = false
          }}
          onPointerCancel={() => {
            scrubbing.current = false
          }}
          data-testid="mc-timeline"
        />
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded" style={{ background: COLOR.center }} />
            {t(`${X}.metric`)}
          </span>
          {spec.metric !== 'lean' && (
            <>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-4 rounded" style={{ background: COLOR.left }} />
                {t(`${UI}.angles.left`)}
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-4 rounded" style={{ background: COLOR.right }} />
                {t(`${UI}.angles.right`)}
              </span>
            </>
          )}
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0 w-4 border-t border-dashed border-text" />
            {t(`${X}.target`)}
          </span>
        </div>
        <ParameterSlider label={t(`${X}.target`)} value={target} min={spec.target.min} max={spec.target.max} step={spec.target.step} onChange={setTarget} format={(v) => `${v}°`} />
        <p className="text-xs leading-relaxed text-faint">{t(`${X}.targetHint`)}</p>
      </section>

      <section className="card flex flex-col gap-3 p-4" data-testid="mc-summary">
        <h2 className="text-sm font-medium">{t(`${UI}.sample.summary`)}</h2>
        <dl className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-4">
          <div className="flex flex-col">
            <dt className="text-xs text-faint">{t(`${X}.count`)}</dt>
            <dd className="font-mono text-2xl font-semibold tabular-nums" data-testid="mc-total">
              {total}
            </dd>
          </div>
          <div className="flex flex-col">
            <dt className="text-xs text-faint">{t(`${UI}.sample.tempo`)}</dt>
            <dd className="font-mono text-2xl font-semibold tabular-nums">
              {sec(analysis.meanDurationSec)}
              <span className="ml-1 text-sm font-normal text-muted">{t(`${UI}.sample.secPerRep`)}</span>
            </dd>
          </div>
          <div className="flex flex-col">
            <dt className="text-xs text-faint">{t(`${UI}.sample.rom`)}</dt>
            <dd className="font-mono text-2xl font-semibold tabular-nums" data-testid="mc-rom">
              {deg(rom)}
            </dd>
          </div>
          <div className="flex flex-col">
            <dt className="text-xs text-faint">{t(`${X}.extra`)}</dt>
            <dd className="font-mono text-2xl font-semibold tabular-nums" data-testid="mc-extra">
              {data.exercise === 'press' ? deg(analysis.meanSideDiff) : data.exercise === 'lift' ? (analysis.posture ? pct(analysis.posture.deep) : '—') : deg(analysis.reps.length ? Math.min(...analysis.reps.map((r) => r.value)) : null)}
            </dd>
          </div>
        </dl>

        {data.exercise === 'lift' && analysis.posture && (
          <div className="flex flex-col gap-1.5" data-testid="mc-posture">
            <span className="text-xs text-faint">{t(`${UI}.sample.postureTitle`)}</span>
            <span className="flex h-3 w-full overflow-hidden rounded-full bg-raised" role="img" aria-label={t(`${UI}.sample.postureAlt`, { upright: pct(analysis.posture.upright), leaning: pct(analysis.posture.leaning), deep: pct(analysis.posture.deep) })}>
              <span className="bg-positive" style={{ width: pct(analysis.posture.upright) }} />
              <span className="bg-accent" style={{ width: pct(analysis.posture.leaning) }} />
              <span className="bg-warn" style={{ width: pct(analysis.posture.deep) }} />
            </span>
            <span className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-positive" />
                {t(`${UI}.sample.postureUpright`)} {pct(analysis.posture.upright)}
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-accent" />
                {t(`${UI}.sample.postureLeaning`)} {pct(analysis.posture.leaning)}
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-warn" />
                {t(`${UI}.sample.postureDeep`, { line: target })} {pct(analysis.posture.deep)}
              </span>
            </span>
          </div>
        )}

        <p className="text-sm leading-relaxed text-text" data-testid="mc-cue">
          {total === 0
            ? t(`${UI}.sample.cueNone`)
            : t(`${X}.cue${okCount === total ? 'All' : okCount === 0 ? 'None' : 'Some'}`, {
                total,
                ok: okCount,
                target,
                elbow: Math.round(analysis.meanElbowAtPeak ?? 0),
                knee: Math.round(analysis.reps[0]?.secondary ?? 0),
                value: Math.round(analysis.reps[0]?.value ?? 0),
                longest: sec(analysis.longestDeepSec),
              })}
        </p>
      </section>

      <section className="card flex flex-col gap-2 p-4">
        <div className="flex items-baseline justify-between gap-3">
          <h2 className="text-sm font-medium">{t(`${UI}.sample.repTable`)}</h2>
          <span className="text-xs text-faint">{t(`${UI}.sample.repHint`)}</span>
        </div>
        <ul className="flex flex-col gap-2" data-testid="mc-reps">
          {analysis.reps.map((r, i) => (
            <li key={r.start}>
              <button
                type="button"
                onClick={() => {
                  videoRef.current?.pause()
                  seekToFrame(r.valueFrame)
                }}
                className={`flex min-h-14 w-full flex-col gap-1.5 rounded-xl border px-3 py-2 text-left ${i === activeRep ? 'border-accent' : 'border-line'} ${r.end <= frame || i === activeRep ? '' : 'opacity-60'}`}
                data-testid={`mc-rep-${i}`}
                data-ok={r.ok ? '1' : '0'}
              >
                <span className="flex items-baseline justify-between gap-3">
                  <span className="font-mono text-sm tabular-nums">
                    #{i + 1}
                    <span className="ml-3 text-lg font-semibold">{deg(r.value)}</span>
                    <span className={`ml-2 text-xs ${r.ok ? 'text-positive' : 'text-warn'}`}>{t(`${X}.${r.ok ? 'ok' : 'notOk'}`)}</span>
                  </span>
                  <span className="font-mono text-xs tabular-nums text-muted">
                    {sec(r.durationSec)} {t(`${UI}.sample.sec`)}
                    {r.secondary !== null && (
                      <span className="ml-3">
                        {t(`${X}.secondary`)} {deg(r.secondary)}
                      </span>
                    )}
                  </span>
                </span>
                <TempoBar go={r.goSec} hold={r.holdSec} back={r.backSec} />
              </button>
            </li>
          ))}
          {total === 0 && <li className="text-sm text-muted">{t(`${UI}.sample.cueNone`)}</li>}
        </ul>
        <p className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-faint">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-1.5 w-3 rounded-full bg-accent" />
            {t(`${X}.phaseGo`)}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-1.5 w-3 rounded-full bg-positive" />
            {t(`${X}.phaseHold`)}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-1.5 w-3 rounded-full bg-accent-soft" />
            {t(`${X}.phaseBack`)}
          </span>
        </p>
      </section>

      <p className="text-xs leading-relaxed text-faint" data-testid="mc-sample-note">
        {t(`${UI}.sample.note`)}
      </p>
    </div>
  )
}
