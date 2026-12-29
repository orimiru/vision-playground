/** Pure logic of the robot-il replay: decoding recorded frames, forward kinematics, chart geometry. */
import type { Episode, Group, Link, PolicyGroup, Recording } from './types'

export type Vec3 = [number, number, number]
export const STRIDE = 16 // 7 arm joints, 2 fingers, cube x y z, cube quaternion x y z w
export const POSE = 7 // x y z qx qy qz qw
export const JOINTS = 9

/** Length of an episode in simulated seconds. */
export function episodeDuration(ep: Episode, fps: number): number {
  return (ep.frames - 1) / fps
}

/** Frames of an episode around time t: local indices i0 ≤ i1 and the blend factor f in [0, 1). */
export function frameAt(frames: number, fps: number, t: number): { i0: number; i1: number; f: number } {
  const last = frames - 1
  const x = Math.min(Math.max(t * fps, 0), last)
  const i0 = Math.min(Math.floor(x), last)
  const i1 = Math.min(i0 + 1, last)
  return { i0, i1, f: i1 === i0 ? 0 : x - i0 }
}

/**
 * Joint values (rad, m) and cube pose at a blend of two recorded frames. `frame0`/`frame1` are
 * absolute frame numbers in recordings.i16. Writes 9 joints into `q` and x y z qx qy qz qw into `cube`.
 */
export function sampleFrame(rec: Int16Array, scale: Recording, frame0: number, frame1: number, f: number, q: Float32Array | number[], cube: Float32Array | number[]): void {
  const a = frame0 * STRIDE
  const b = frame1 * STRIDE
  for (let k = 0; k < JOINTS; k++) {
    const s = k < 7 ? scale.armScale : scale.fingerScale
    q[k] = (rec[a + k]! * (1 - f) + rec[b + k]! * f) * s
  }
  for (let k = 0; k < 3; k++) cube[k] = (rec[a + 9 + k]! * (1 - f) + rec[b + 9 + k]! * f) * scale.positionScale
  let dot = 0
  for (let k = 12; k < 16; k++) dot += rec[a + k]! * rec[b + k]!
  const sign = dot < 0 ? -1 : 1 // take the short way round
  let norm = 0
  for (let k = 0; k < 4; k++) {
    const v = rec[a + 12 + k]! * (1 - f) + sign * rec[b + 12 + k]! * f
    cube[3 + k] = v
    norm += v * v
  }
  norm = Math.sqrt(norm) || 1
  for (let k = 0; k < 4; k++) cube[3 + k] = cube[3 + k]! / norm
}

/** out = a · b for unit quaternions x y z w (offsets into flat arrays). */
function quatMul(a: ArrayLike<number>, ao: number, b: ArrayLike<number>, bo: number, out: Float32Array | number[], oo: number): void {
  const ax = a[ao]!, ay = a[ao + 1]!, az = a[ao + 2]!, aw = a[ao + 3]!
  const bx = b[bo]!, by = b[bo + 1]!, bz = b[bo + 2]!, bw = b[bo + 3]!
  out[oo] = aw * bx + ax * bw + ay * bz - az * by
  out[oo + 1] = aw * by - ax * bz + ay * bw + az * bx
  out[oo + 2] = aw * bz + ax * by - ay * bx + az * bw
  out[oo + 3] = aw * bw - ax * bx - ay * by - az * bz
}

/** out = q · v (rotate a vector by a unit quaternion x y z w). */
function rotate(q: ArrayLike<number>, qo: number, x: number, y: number, z: number, out: number[]): void {
  const qx = q[qo]!, qy = q[qo + 1]!, qz = q[qo + 2]!, qw = q[qo + 3]!
  const tx = 2 * (qy * z - qz * y)
  const ty = 2 * (qz * x - qx * z)
  const tz = 2 * (qx * y - qy * x)
  out[0] = x + qw * tx + (qy * tz - qz * ty)
  out[1] = y + qw * ty + (qz * tx - qx * tz)
  out[2] = z + qw * tz + (qx * ty - qy * tx)
}

/**
 * Forward kinematics over the link tree (parents come before children): the pose of every link
 * in the world, written as x y z qx qy qz qw per link into `out` (length links × 7).
 * pose(link) = pose(parent) · origin · joint motion.
 */
export function linkPoses(links: Link[], q: ArrayLike<number>, out: Float32Array | number[]): void {
  const v = [0, 0, 0]
  const local = [0, 0, 0, 0, 0, 0, 1]
  const joint = [0, 0, 0, 1]
  for (let i = 0; i < links.length; i++) {
    const l = links[i]!
    // origin · joint motion, in the parent link frame
    for (let k = 0; k < 7; k++) local[k] = l.origin[k]!
    if (l.type === 'revolute') {
      const half = q[l.dof]! / 2
      const s = Math.sin(half)
      joint[0] = l.axis[0] * s
      joint[1] = l.axis[1] * s
      joint[2] = l.axis[2] * s
      joint[3] = Math.cos(half)
      quatMul(l.origin, 3, joint, 0, local, 3)
    } else if (l.type === 'prismatic') {
      const d = q[l.dof]!
      rotate(l.origin, 3, l.axis[0] * d, l.axis[1] * d, l.axis[2] * d, v)
      local[0] = l.origin[0]! + v[0]!
      local[1] = l.origin[1]! + v[1]!
      local[2] = l.origin[2]! + v[2]!
    }
    const o = i * POSE
    if (l.parent < 0) {
      for (let k = 0; k < 7; k++) out[o + k] = local[k]!
    } else {
      const p = l.parent * POSE
      rotate(out, p + 3, local[0]!, local[1]!, local[2]!, v)
      out[o] = out[p]! + v[0]!
      out[o + 1] = out[p + 1]! + v[1]!
      out[o + 2] = out[p + 2]! + v[2]!
      quatMul(out, p + 3, local, 3, out, o + 3)
    }
  }
}

/** Episodes of one group, in recorded order (for test groups: the same scene at the same index). */
export function episodesOf(episodes: Episode[], group: string): Episode[] {
  return episodes.filter((e) => e.group === group)
}

export function policyGroups(groups: Group[]): PolicyGroup[] {
  return groups.filter((g): g is PolicyGroup => g.kind === 'policy').sort((a, b) => a.demos - b.demos)
}

/** The policy with the highest success rate (the one with more demonstrations on a tie). */
export function bestPolicy(groups: Group[]): PolicyGroup | undefined {
  return policyGroups(groups).reduce<PolicyGroup | undefined>((best, g) => (!best || g.success / g.episodes >= best.success / best.episodes ? g : best), undefined)
}

export function successPercent(g: { success: number; episodes: number }): number {
  return Math.round((100 * g.success) / g.episodes)
}

export interface ChartPoint {
  id: string
  demos: number
  x: number
  y: number
  yLow: number
  yHigh: number
  percent: number
}

export interface ChartBox {
  left: number
  right: number
  top: number
  bottom: number
}

/** Success rate against the number of demonstrations; x is logarithmic, y runs 0–100 %. */
export function chartPoints(policies: PolicyGroup[], box: ChartBox): ChartPoint[] {
  if (policies.length === 0) return []
  const lo = Math.log(policies[0]!.demos)
  const hi = Math.log(policies[policies.length - 1]!.demos)
  const yOf = (rate: number) => box.bottom - rate * (box.bottom - box.top)
  return policies.map((g) => ({
    id: g.id,
    demos: g.demos,
    x: hi > lo ? box.left + ((Math.log(g.demos) - lo) / (hi - lo)) * (box.right - box.left) : (box.left + box.right) / 2,
    y: yOf(g.success / g.episodes),
    yLow: yOf(g.interval95[0]),
    yHigh: yOf(g.interval95[1]),
    percent: successPercent(g),
  }))
}

/** Index of the next episode (after `from`, wrapping) whose outcome is / is not a success; −1 if none. */
export function nextWith(episodes: Episode[], from: number, success: boolean): number {
  for (let k = 1; k <= episodes.length; k++) {
    const i = (from + k) % episodes.length
    if ((episodes[i]!.outcome === 'success') === success) return i
  }
  return -1
}

/** m:ss.s */
export function formatTime(t: number): string {
  const s = Math.max(0, t)
  const m = Math.floor(s / 60)
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, '0')}`
}

/** Advance the clock by a real-time delta; stops (does not wrap) at the end. */
export function advance(t: number, dtSec: number, speed: number, duration: number): { t: number; ended: boolean } {
  const next = t + Math.min(dtSec, 0.25) * speed // a background tab must not jump far ahead
  return next >= duration ? { t: duration, ended: true } : { t: next, ended: false }
}
