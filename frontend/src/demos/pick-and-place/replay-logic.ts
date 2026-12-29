/** Pure logic of the Pick and Place replay: timeline, pose interpolation, camera projection. */
import type { Detection, Grasp, Step, StepName } from './types'

export type Vec3 = [number, number, number]
export const STEP_ORDER: StepName[] = ['see', 'locate', 'grasp', 'move', 'place']
export const POSE_STRIDE = 7 // x y z qx qy qz qw

/** Frames around time t: indices i0 ≤ i1 and the blend factor f in [0, 1]. Times ascend. */
export function frameAt(times: ArrayLike<number>, t: number): { i0: number; i1: number; f: number } {
  const n = times.length
  if (n === 0) return { i0: 0, i1: 0, f: 0 }
  if (t <= times[0]!) return { i0: 0, i1: 0, f: 0 }
  if (t >= times[n - 1]!) return { i0: n - 1, i1: n - 1, f: 0 }
  let lo = 0
  let hi = n - 1
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (times[mid]! <= t) lo = mid
    else hi = mid
  }
  const span = times[hi]! - times[lo]!
  return { i0: lo, i1: hi, f: span > 0 ? (t - times[lo]!) / span : 0 }
}

/**
 * Pose of one body between two frames: linear position, normalised-lerp rotation (frames are
 * 1/15 s apart, so nlerp is indistinguishable from slerp). Writes x y z qx qy qz qw into out.
 */
export function samplePose(poses: Float32Array, bodyCount: number, i0: number, i1: number, f: number, body: number, out: Float32Array | number[]): void {
  const a = (i0 * bodyCount + body) * POSE_STRIDE
  const b = (i1 * bodyCount + body) * POSE_STRIDE
  for (let k = 0; k < 3; k++) out[k] = poses[a + k]! * (1 - f) + poses[b + k]! * f
  let dot = 0
  for (let k = 3; k < 7; k++) dot += poses[a + k]! * poses[b + k]!
  const sign = dot < 0 ? -1 : 1 // take the short way round
  let norm = 0
  for (let k = 3; k < 7; k++) {
    const v = poses[a + k]! * (1 - f) + sign * poses[b + k]! * f
    out[k] = v
    norm += v * v
  }
  norm = Math.sqrt(norm) || 1
  for (let k = 3; k < 7; k++) out[k] = out[k]! / norm
}

/** Index of the step that contains time t (the last one when t is past the end). */
export function stepIndexAt(steps: Step[], t: number): number {
  for (let i = 0; i < steps.length; i++) if (t < steps[i]!.t1) return i
  return steps.length - 1
}

/**
 * Where to jump when the visitor taps a step: that step inside the cycle of the object being
 * handled now (or the next object if this cycle is already past it); see / locate are at the start.
 */
export function stepStart(steps: Step[], name: StepName, t: number): number {
  const current = stepIndexAt(steps, t)
  const object = steps[current]!.object
  const same = steps.findIndex((s) => s.step === name && s.object === object && object !== null)
  if (same >= 0) return steps[same]!.t0
  const next = steps.findIndex((s, i) => s.step === name && i >= current)
  if (next >= 0) return steps[next]!.t0
  const first = steps.find((s) => s.step === name)
  return first ? first.t0 : 0
}

/** How many objects have been released into a bin by time t. */
export function placedCount(steps: Step[], t: number): number {
  return steps.filter((s) => s.step === 'place' && s.t1 <= t + 1e-6).length
}

/** Detection ids of the objects that have left the place where the camera saw them (lifted by time t). */
export function liftedAt(steps: Step[], t: number): number[] {
  return steps.filter((s) => s.step === 'move' && s.object !== null && s.t0 <= t).map((s) => s.object as number)
}

/** Point indices grouped by label: groups[0] = background, groups[n] = detection n − 1. */
export function groupPoints(labels: Uint8Array, detectionCount: number): Uint32Array[] {
  const counts = new Uint32Array(detectionCount + 1)
  for (let i = 0; i < labels.length; i++) counts[Math.min(labels[i]!, detectionCount)]!++
  const groups = Array.from(counts, (n) => new Uint32Array(n))
  const fill = new Uint32Array(detectionCount + 1)
  for (let i = 0; i < labels.length; i++) {
    const g = Math.min(labels[i]!, detectionCount)
    groups[g]![fill[g]!++] = i
  }
  return groups
}

/** World point → pixel, for a pinhole camera with pose camToWorld (4×4 row-major, CV axes). */
export function projectPoint(k: number[][], camToWorld: number[][], p: Vec3): [number, number] {
  const d = [p[0] - camToWorld[0]![3]!, p[1] - camToWorld[1]![3]!, p[2] - camToWorld[2]![3]!]
  const c = [0, 1, 2].map((j) => camToWorld[0]![j]! * d[0]! + camToWorld[1]![j]! * d[1]! + camToWorld[2]![j]! * d[2]!) // Rᵀ·d
  return [(k[0]![0]! * c[0]!) / c[2]! + k[0]![2]!, (k[1]![1]! * c[1]!) / c[2]! + k[1]![2]!]
}

/** The two fingertip positions of a grasp, at the height of the object's top (world, metres). */
export function graspEndpoints(grasp: Grasp, det: Detection, margin = 0.012): [Vec3, Vec3] {
  const top = det.center[2] + det.size[2] / 2
  const half = grasp.opening / 2 + margin
  const c = Math.cos(grasp.yaw) * half
  const s = Math.sin(grasp.yaw) * half
  return [
    [grasp.position[0] - c, grasp.position[1] - s, top],
    [grasp.position[0] + c, grasp.position[1] + s, top],
  ]
}

/** points.i16 → metres. */
export function decodePoints(q: Int16Array, scale: number): Float32Array {
  const out = new Float32Array(q.length)
  for (let i = 0; i < q.length; i++) out[i] = q[i]! * scale
  return out
}

/** "50 × 50 × 50" in millimetres. */
export function sizeLabel(size: Vec3): string {
  return size.map((v) => Math.round(v * 1000)).join(' × ')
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
