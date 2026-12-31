/** Canvas drawing: skeleton overlay and the angle time series. No chart library. */
import { LM, MIN_VISIBILITY, type Landmark } from './logic/angles'
import type { SeriesPoint } from './logic/smoothing'

// Design tokens (src/styles/index.css) — canvas cannot read Tailwind classes.
export const COLOR = { left: '#22d3ee', right: '#fbbf24', center: '#f4f4f2', grid: '#343a42', faint: '#6b727c', positive: '#4ade80' } as const

type Tone = 'left' | 'right' | 'center'

const BONES: ReadonlyArray<readonly [number, number, Tone]> = [
  [LM.leftShoulder, LM.rightShoulder, 'center'],
  [LM.leftHip, LM.rightHip, 'center'],
  [LM.leftShoulder, LM.leftHip, 'center'],
  [LM.rightShoulder, LM.rightHip, 'center'],
  [LM.leftShoulder, LM.leftElbow, 'left'],
  [LM.leftElbow, LM.leftWrist, 'left'],
  [LM.leftHip, LM.leftKnee, 'left'],
  [LM.leftKnee, LM.leftAnkle, 'left'],
  [LM.rightShoulder, LM.rightElbow, 'right'],
  [LM.rightElbow, LM.rightWrist, 'right'],
  [LM.rightHip, LM.rightKnee, 'right'],
  [LM.rightKnee, LM.rightAnkle, 'right'],
]

const JOINT_TONE: ReadonlyArray<readonly [number, Tone]> = [
  [LM.nose, 'center'],
  [LM.leftShoulder, 'left'],
  [LM.leftElbow, 'left'],
  [LM.leftWrist, 'left'],
  [LM.leftHip, 'left'],
  [LM.leftKnee, 'left'],
  [LM.leftAnkle, 'left'],
  [LM.rightShoulder, 'right'],
  [LM.rightElbow, 'right'],
  [LM.rightWrist, 'right'],
  [LM.rightHip, 'right'],
  [LM.rightKnee, 'right'],
  [LM.rightAnkle, 'right'],
]

/** Draw the pose over a canvas that has the same aspect ratio as the video frame. */
export function drawSkeleton(ctx: CanvasRenderingContext2D, landmarks: readonly Landmark[], width: number, height: number, minVisibility: number = MIN_VISIBILITY, withNose = true): void {
  ctx.clearRect(0, 0, width, height)
  if (!landmarks.length) return
  const unit = Math.max(2, Math.min(width, height) / 110)
  const seen = (i: number) => (landmarks[i]?.visibility ?? 1) >= minVisibility
  ctx.lineCap = 'round'
  ctx.lineWidth = unit
  for (const [a, b, tone] of BONES) {
    const p = landmarks[a]
    const q = landmarks[b]
    if (!p || !q) continue
    // Uncertain limbs are drawn faintly rather than hidden, so the visitor sees *why*
    // an angle is missing.
    ctx.globalAlpha = seen(a) && seen(b) ? 0.95 : 0.25
    ctx.strokeStyle = COLOR[tone]
    ctx.beginPath()
    ctx.moveTo(p.x * width, p.y * height)
    ctx.lineTo(q.x * width, q.y * height)
    ctx.stroke()
  }
  for (const [i, tone] of JOINT_TONE) {
    const p = landmarks[i]
    if (!p || (i === LM.nose && !withNose)) continue
    ctx.globalAlpha = seen(i) ? 1 : 0.3
    ctx.fillStyle = '#050607'
    ctx.beginPath()
    ctx.arc(p.x * width, p.y * height, unit * 1.25, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillStyle = COLOR[tone]
    ctx.beginPath()
    ctx.arc(p.x * width, p.y * height, unit * 0.8, 0, Math.PI * 2)
    ctx.fill()
  }
  ctx.globalAlpha = 1
}

/** Size a canvas for the device pixel ratio; returns its CSS size. */
export function fitCanvas(canvas: HTMLCanvasElement): { width: number; height: number; ctx: CanvasRenderingContext2D | null } {
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const width = canvas.clientWidth
  const height = canvas.clientHeight
  const w = Math.round(width * dpr)
  const h = Math.round(height * dpr)
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w
    canvas.height = h
  }
  const ctx = canvas.getContext('2d')
  ctx?.setTransform(dpr, 0, 0, dpr, 0, 0)
  return { width, height, ctx }
}

/** Left/right angle (0–180°) over the last `windowMs`, newest at the right edge. */
export function drawSeries(canvas: HTMLCanvasElement, series: readonly SeriesPoint[], nowMs: number, windowMs: number, guides: readonly number[] = []): void {
  const { width, height, ctx } = fitCanvas(canvas)
  if (!ctx || !width || !height) return
  ctx.clearRect(0, 0, width, height)
  const padL = 30
  const padR = 6
  const padY = 8
  const plotW = width - padL - padR
  const plotH = height - padY * 2
  const y = (deg: number) => padY + plotH * (1 - deg / 180)
  const x = (t: number) => padL + plotW * (1 - (nowMs - t) / windowMs)

  ctx.font = '10px ui-monospace, Menlo, Consolas, monospace'
  ctx.textAlign = 'right'
  ctx.textBaseline = 'middle'
  ctx.lineWidth = 1
  for (const deg of [0, 90, 180]) {
    ctx.strokeStyle = COLOR.grid
    ctx.beginPath()
    ctx.moveTo(padL, Math.round(y(deg)) + 0.5)
    ctx.lineTo(width - padR, Math.round(y(deg)) + 0.5)
    ctx.stroke()
    ctx.fillStyle = COLOR.faint
    ctx.fillText(`${deg}°`, padL - 5, y(deg))
  }
  ctx.setLineDash([3, 4])
  ctx.strokeStyle = COLOR.faint
  for (const deg of guides) {
    ctx.beginPath()
    ctx.moveTo(padL, Math.round(y(deg)) + 0.5)
    ctx.lineTo(width - padR, Math.round(y(deg)) + 0.5)
    ctx.stroke()
  }
  ctx.setLineDash([])

  ctx.lineWidth = 2
  ctx.lineJoin = 'round'
  for (const side of ['right', 'left'] as const) {
    ctx.strokeStyle = COLOR[side]
    ctx.beginPath()
    let pen = false
    for (const p of series) {
      const v = p[side]
      if (v === null || nowMs - p.t > windowMs) {
        pen = false // a gap where the joint was not visible
        continue
      }
      if (pen) ctx.lineTo(x(p.t), y(v))
      else ctx.moveTo(x(p.t), y(v))
      pen = true
    }
    ctx.stroke()
  }
}

/** A small number label on the video overlay (e.g. the knee angle next to the knee). */
export function drawBadge(ctx: CanvasRenderingContext2D, x: number, y: number, text: string, width: number, height: number, color: string = COLOR.center): void {
  const size = Math.max(11, Math.round(Math.min(width, height) / 26))
  ctx.font = `600 ${size}px ui-monospace, Menlo, Consolas, monospace`
  const w = ctx.measureText(text).width + size * 0.8
  const h = size * 1.5
  // keep the label inside the frame
  const bx = Math.min(width - w - 2, Math.max(2, x))
  const by = Math.min(height - h - 2, Math.max(2, y - h / 2))
  ctx.fillStyle = 'rgba(5, 6, 7, 0.78)'
  ctx.beginPath()
  ctx.roundRect?.(bx, by, w, h, size * 0.35)
  if (!ctx.roundRect) ctx.rect(bx, by, w, h)
  ctx.fill()
  ctx.fillStyle = color
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, bx + size * 0.4, by + h / 2 + 0.5)
}

/** Trunk line from the hips to the shoulders, with a dashed vertical to read the lean against. */
export function drawLeanGuide(ctx: CanvasRenderingContext2D, landmarks: readonly Landmark[], width: number, height: number, minVisibility: number): { x: number; y: number } | null {
  const mid = (a: number, b: number) => {
    const pts = [landmarks[a], landmarks[b]].filter((p): p is Landmark => !!p && (p.visibility ?? 1) >= minVisibility)
    if (!pts.length) return null
    return { x: (pts.reduce((s, p) => s + p.x, 0) / pts.length) * width, y: (pts.reduce((s, p) => s + p.y, 0) / pts.length) * height }
  }
  const hip = mid(LM.leftHip, LM.rightHip)
  const shoulder = mid(LM.leftShoulder, LM.rightShoulder)
  if (!hip || !shoulder) return null
  const len = Math.hypot(shoulder.x - hip.x, shoulder.y - hip.y)
  ctx.lineWidth = Math.max(2, Math.min(width, height) / 160)
  ctx.setLineDash([6, 6])
  ctx.strokeStyle = COLOR.center
  ctx.globalAlpha = 0.7
  ctx.beginPath()
  ctx.moveTo(hip.x, hip.y)
  ctx.lineTo(hip.x, hip.y - len)
  ctx.stroke()
  ctx.setLineDash([])
  ctx.globalAlpha = 1
  ctx.strokeStyle = COLOR.positive
  ctx.lineWidth = Math.max(3, Math.min(width, height) / 100)
  ctx.beginPath()
  ctx.moveTo(hip.x, hip.y)
  ctx.lineTo(shoulder.x, shoulder.y)
  ctx.stroke()
  return shoulder
}

export interface TimelineOptions {
  /** One value per video frame; null = not measured. */
  values: ReadonlyArray<number | null>
  /** Optional per-side traces drawn thinner behind the main line. */
  left?: ReadonlyArray<number | null>
  right?: ReadonlyArray<number | null>
  range: readonly [number, number]
  /** Shaded spans (repetitions), in frames. */
  spans: ReadonlyArray<{ start: number; end: number; ok: boolean }>
  /** The adjustable target / caution line, in degrees. */
  target: number
  /** Current frame (playhead). */
  frame: number
}

/** The whole clip as one curve, with repetitions shaded, the target line and a playhead. */
export function drawTimeline(canvas: HTMLCanvasElement, o: TimelineOptions): void {
  const { width, height, ctx } = fitCanvas(canvas)
  if (!ctx || !width || !height) return
  ctx.clearRect(0, 0, width, height)
  const n = o.values.length
  if (n < 2) return
  const padL = 30
  const padR = 6
  const padY = 8
  const plotW = width - padL - padR
  const plotH = height - padY * 2
  const [lo, hi] = o.range
  const y = (deg: number) => padY + plotH * (1 - (Math.min(hi, Math.max(lo, deg)) - lo) / (hi - lo))
  const x = (f: number) => padL + (plotW * f) / (n - 1)

  for (const s of o.spans) {
    ctx.fillStyle = s.ok ? 'rgba(74, 222, 128, 0.14)' : 'rgba(251, 191, 36, 0.14)'
    ctx.fillRect(x(s.start), padY, Math.max(1, x(s.end) - x(s.start)), plotH)
  }
  ctx.font = '10px ui-monospace, Menlo, Consolas, monospace'
  ctx.textAlign = 'right'
  ctx.textBaseline = 'middle'
  ctx.lineWidth = 1
  for (const deg of [lo, (lo + hi) / 2, hi]) {
    ctx.strokeStyle = COLOR.grid
    ctx.beginPath()
    ctx.moveTo(padL, Math.round(y(deg)) + 0.5)
    ctx.lineTo(width - padR, Math.round(y(deg)) + 0.5)
    ctx.stroke()
    ctx.fillStyle = COLOR.faint
    ctx.fillText(`${Math.round(deg)}°`, padL - 5, y(deg))
  }
  ctx.setLineDash([4, 4])
  ctx.strokeStyle = COLOR.center
  ctx.globalAlpha = 0.8
  ctx.beginPath()
  ctx.moveTo(padL, Math.round(y(o.target)) + 0.5)
  ctx.lineTo(width - padR, Math.round(y(o.target)) + 0.5)
  ctx.stroke()
  ctx.setLineDash([])
  ctx.globalAlpha = 1

  const trace = (values: ReadonlyArray<number | null>, color: string, lineWidth: number, alpha: number) => {
    ctx.strokeStyle = color
    ctx.lineWidth = lineWidth
    ctx.globalAlpha = alpha
    ctx.lineJoin = 'round'
    ctx.beginPath()
    let pen = false
    for (let f = 0; f < values.length; f++) {
      const v = values[f]
      if (v === null || v === undefined) {
        pen = false
        continue
      }
      if (pen) ctx.lineTo(x(f), y(v))
      else ctx.moveTo(x(f), y(v))
      pen = true
    }
    ctx.stroke()
    ctx.globalAlpha = 1
  }
  if (o.left) trace(o.left, COLOR.left, 1.25, 0.7)
  if (o.right) trace(o.right, COLOR.right, 1.25, 0.7)
  trace(o.values, COLOR.center, 2.25, 1)

  const f = Math.min(n - 1, Math.max(0, o.frame))
  ctx.strokeStyle = COLOR.positive
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.moveTo(x(f), padY - 4)
  ctx.lineTo(x(f), height - padY + 4)
  ctx.stroke()
  const v = o.values[f]
  if (v !== null && v !== undefined) {
    ctx.fillStyle = COLOR.positive
    ctx.beginPath()
    ctx.arc(x(f), y(v), 4, 0, Math.PI * 2)
    ctx.fill()
  }
}

/** Fraction (0–1) of the timeline's plot area at a pointer x, for seeking. */
export function timelineFraction(canvas: HTMLCanvasElement, clientX: number): number {
  const r = canvas.getBoundingClientRect()
  const padL = 30
  const padR = 6
  return Math.min(1, Math.max(0, (clientX - r.left - padL) / Math.max(1, r.width - padL - padR)))
}
