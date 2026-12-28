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
export function drawSkeleton(ctx: CanvasRenderingContext2D, landmarks: readonly Landmark[], width: number, height: number): void {
  ctx.clearRect(0, 0, width, height)
  if (!landmarks.length) return
  const unit = Math.max(2, Math.min(width, height) / 110)
  const seen = (i: number) => (landmarks[i]?.visibility ?? 1) >= MIN_VISIBILITY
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
    if (!p) continue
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
