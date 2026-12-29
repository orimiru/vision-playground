/** Pure logic of the Robot RL replay: frame lookup, forward kinematics, curve geometry. */
import type { Link } from './types'

export type Vec3 = [number, number, number]
export const POSE_STRIDE = 7 // x y z qx qy qz qw

export interface RecordingLayout {
  stages: number
  episodes: number
  frames: number
  channels: number
}

/** Advance a looping clock: plays to the end, rests there for `hold` seconds, then starts over. */
export function advanceLoop(t: number, dt: number, speed: number, duration: number, hold: number): number {
  const next = t + dt * speed
  return next >= duration + hold ? 0 : next
}

/**
 * One recorded frame at time t (seconds), linearly interpolated and scaled to physical units.
 * `out` receives `channels` values: joint positions, then the cube (x y z, quaternion x y z w —
 * normalised; neighbouring frames are 1/25 s apart, so nlerp is as good as slerp).
 */
export function sampleFrame(
  rec: Int16Array,
  layout: RecordingLayout,
  scales: ArrayLike<number>,
  cubeChannel: number,
  fps: number,
  stage: number,
  episode: number,
  t: number,
  out: Float32Array,
): void {
  const pos = Math.min(Math.max(t * fps, 0), layout.frames - 1)
  const i0 = Math.floor(pos)
  const i1 = Math.min(i0 + 1, layout.frames - 1)
  const f = pos - i0
  const base = (stage * layout.episodes + episode) * layout.frames
  const a = (base + i0) * layout.channels
  const b = (base + i1) * layout.channels
  const q = cubeChannel + 3
  let dot = 0
  for (let k = q; k < q + 4; k++) dot += rec[a + k]! * rec[b + k]!
  const sign = dot < 0 ? -1 : 1
  for (let k = 0; k < layout.channels; k++) {
    const s = k >= q && k < q + 4 ? sign : 1
    out[k] = (rec[a + k]! * (1 - f) + s * rec[b + k]! * f) * scales[k]!
  }
  let norm = 0
  for (let k = q; k < q + 4; k++) norm += out[k]! * out[k]!
  norm = Math.sqrt(norm) || 1
  for (let k = q; k < q + 4; k++) out[k] = out[k]! / norm
}

/** Hamilton product a ⊗ b of quaternions stored x y z w, written to out[o..o+3]. */
function mulQuat(ax: number, ay: number, az: number, aw: number, bx: number, by: number, bz: number, bw: number, out: Float32Array, o: number): void {
  out[o] = aw * bx + ax * bw + ay * bz - az * by
  out[o + 1] = aw * by - ax * bz + ay * bw + az * bx
  out[o + 2] = aw * bz + ax * by - ay * bx + az * bw
  out[o + 3] = aw * bw - ax * bx - ay * by - az * bz
}

/** Rotate v by the quaternion at q[o..o+3] (x y z w); returns a new vector. */
function rotate(q: Float32Array, o: number, vx: number, vy: number, vz: number): Vec3 {
  const x = q[o]!
  const y = q[o + 1]!
  const z = q[o + 2]!
  const w = q[o + 3]!
  const tx = 2 * (y * vz - z * vy)
  const ty = 2 * (z * vx - x * vz)
  const tz = 2 * (x * vy - y * vx)
  return [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)]
}

/**
 * Forward kinematics: where every link is for one set of joint values. Plain geometry — each
 * link's frame is its parent's frame, moved by the fixed offset and then turned (or slid) by its
 * joint. `links` must list parents before children. Writes x y z qx qy qz qw per link to `out`.
 */
export function linkPoses(links: Link[], parentIndex: Int32Array, joints: ArrayLike<number>, out: Float32Array): void {
  const tmp = new Float32Array(4)
  for (let i = 0; i < links.length; i++) {
    const l = links[i]!
    const o = i * POSE_STRIDE
    const p = parentIndex[i]!
    const [qx, qy, qz, qw] = l.quaternion
    if (p < 0) {
      out[o] = l.position[0]
      out[o + 1] = l.position[1]
      out[o + 2] = l.position[2]
      out[o + 3] = qx
      out[o + 4] = qy
      out[o + 5] = qz
      out[o + 6] = qw
    } else {
      const po = p * POSE_STRIDE
      const r = rotate(out, po + 3, l.position[0], l.position[1], l.position[2])
      out[o] = out[po]! + r[0]
      out[o + 1] = out[po + 1]! + r[1]
      out[o + 2] = out[po + 2]! + r[2]
      mulQuat(out[po + 3]!, out[po + 4]!, out[po + 5]!, out[po + 6]!, qx, qy, qz, qw, out, o + 3)
    }
    if (l.channel === null) continue
    const v = joints[l.channel]!
    if (l.type === 'revolute') {
      const s = Math.sin(v / 2)
      mulQuat(out[o + 3]!, out[o + 4]!, out[o + 5]!, out[o + 6]!, l.axis[0] * s, l.axis[1] * s, l.axis[2] * s, Math.cos(v / 2), tmp, 0)
      out.set(tmp, o + 3)
    } else if (l.type === 'prismatic') {
      const r = rotate(out, o + 3, l.axis[0] * v, l.axis[1] * v, l.axis[2] * v)
      out[o] = out[o]! + r[0]
      out[o + 1] = out[o + 1]! + r[1]
      out[o + 2] = out[o + 2]! + r[2]
    }
  }
}

/** For each link, the index of its parent in the same list (−1 for the root). Throws if a parent comes later. */
export function parentIndices(links: Link[]): Int32Array {
  const out = new Int32Array(links.length)
  links.forEach((l, i) => {
    const p = l.parent === null ? -1 : links.findIndex((x) => x.name === l.parent)
    if (l.parent !== null && (p < 0 || p >= i)) throw new Error(`link ${l.name}: parent ${l.parent} must come first`)
    out[i] = p
  })
  return out
}

export function distance(a: ArrayLike<number>, ao: number, b: ArrayLike<number>): number {
  return Math.hypot(a[ao]! - b[0]!, a[ao + 1]! - b[1]!, a[ao + 2]! - b[2]!)
}

/** Where arm i of a grid stands (centred on the origin), row by row; x = columns, y = rows. */
export function gridOffset(i: number, count: number, spacing: number): [number, number] {
  const cols = Math.ceil(Math.sqrt(count))
  const rows = Math.ceil(count / cols)
  return [((i % cols) - (cols - 1) / 2) * spacing, (Math.floor(i / cols) - (rows - 1) / 2) * spacing]
}

/** Index of the stage whose training iteration is closest to `iteration`. */
export function nearestStage(stageIterations: number[], iteration: number): number {
  let best = 0
  stageIterations.forEach((it, i) => {
    if (Math.abs(it - iteration) < Math.abs(stageIterations[best]! - iteration)) best = i
  })
  return best
}

export interface CurveBox {
  width: number
  height: number
  left: number
  right: number
  top: number
  bottom: number
}

/** Chart coordinates of (x, y) with x in [0, xMax] and y in [0, 1]. */
export function curvePoint(box: CurveBox, x: number, xMax: number, y: number): [number, number] {
  const w = box.width - box.left - box.right
  const h = box.height - box.top - box.bottom
  return [box.left + (xMax > 0 ? x / xMax : 0) * w, box.top + (1 - y) * h]
}

export function curvePath(box: CurveBox, xs: number[], ys: number[]): string {
  const xMax = xs[xs.length - 1] ?? 0
  return xs.map((x, i) => `${i === 0 ? 'M' : 'L'}${curvePoint(box, x, xMax, ys[i]!).map((v) => v.toFixed(1)).join(' ')}`).join('')
}

/** The x value (iteration) under a horizontal chart position, clamped to the data range. */
export function curveXAt(box: CurveBox, px: number, xMax: number): number {
  const w = box.width - box.left - box.right
  return Math.min(xMax, Math.max(0, ((px - box.left) / w) * xMax))
}

/** 1 234 567 → "1.2M" (en) / "123万" (ja): short counts for labels. */
export function compactCount(n: number, lang: 'ja' | 'en'): string {
  if (lang === 'ja') {
    if (n >= 1e8) return `${(n / 1e8).toFixed(n >= 1e9 ? 0 : 1)}億`
    if (n >= 1e4) return `${Math.round(n / 1e4).toLocaleString('ja-JP')}万`
    return String(Math.round(n))
  }
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M`
  if (n >= 1e3) return `${Math.round(n / 1e3)}k`
  return String(Math.round(n))
}
