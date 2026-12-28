/**
 * Joint angles from pose landmarks. Pure functions — no DOM, no MediaPipe types.
 *
 * Angles are computed from MediaPipe's *world* landmarks (metres, hip-centred, 3-D) so
 * that a knee bending toward the camera still reads as bent; image landmarks are only
 * used for drawing and for visibility.
 */

export interface Point3 {
  x: number
  y: number
  z: number
}

export interface Landmark extends Point3 {
  /** 0–1 likelihood that the point is in frame and not occluded. */
  visibility?: number
}

/** MediaPipe Pose (BlazePose) landmark indices used by this demo. */
export const LM = {
  nose: 0,
  leftShoulder: 11,
  rightShoulder: 12,
  leftElbow: 13,
  rightElbow: 14,
  leftWrist: 15,
  rightWrist: 16,
  leftHip: 23,
  rightHip: 24,
  leftKnee: 25,
  rightKnee: 26,
  leftAnkle: 27,
  rightAnkle: 28,
} as const

export const LANDMARK_COUNT = 33

/** Below this a landmark is treated as "not seen" and its angles are not reported. */
export const MIN_VISIBILITY = 0.5

export const JOINTS = ['elbow', 'shoulder', 'hip', 'knee'] as const
export type Joint = (typeof JOINTS)[number]
export type Side = 'left' | 'right'

/** Degrees, or null when a landmark involved is not reliably visible. */
export type JointAngles = Record<Joint, Record<Side, number | null>>

/** [a, vertex, c] landmark indices for each joint. */
const TRIPLETS: Record<Joint, Record<Side, readonly [number, number, number]>> = {
  // 180° = arm straight
  elbow: {
    left: [LM.leftShoulder, LM.leftElbow, LM.leftWrist],
    right: [LM.rightShoulder, LM.rightElbow, LM.rightWrist],
  },
  // arm elevation: 0° = arm hanging by the side, 90° = horizontal, 180° = straight up
  shoulder: {
    left: [LM.leftHip, LM.leftShoulder, LM.leftElbow],
    right: [LM.rightHip, LM.rightShoulder, LM.rightElbow],
  },
  // 180° = standing upright
  hip: {
    left: [LM.leftShoulder, LM.leftHip, LM.leftKnee],
    right: [LM.rightShoulder, LM.rightHip, LM.rightKnee],
  },
  // 180° = leg straight
  knee: {
    left: [LM.leftHip, LM.leftKnee, LM.leftAnkle],
    right: [LM.rightHip, LM.rightKnee, LM.rightAnkle],
  },
}

/**
 * Interior angle at `b` between the rays b→a and b→c, in degrees [0, 180].
 * Returns null for degenerate input (coincident points, NaN).
 */
export function angleAt(a: Point3, b: Point3, c: Point3): number | null {
  const ux = a.x - b.x
  const uy = a.y - b.y
  const uz = a.z - b.z
  const vx = c.x - b.x
  const vy = c.y - b.y
  const vz = c.z - b.z
  const nu = Math.hypot(ux, uy, uz)
  const nv = Math.hypot(vx, vy, vz)
  if (!(nu > 1e-9) || !(nv > 1e-9)) return null
  const cos = (ux * vx + uy * vy + uz * vz) / (nu * nv)
  if (Number.isNaN(cos)) return null
  return (Math.acos(Math.min(1, Math.max(-1, cos))) * 180) / Math.PI
}

export function isVisible(lm: Landmark | undefined, min = MIN_VISIBILITY): lm is Landmark {
  return !!lm && (lm.visibility ?? 1) >= min
}

/**
 * All eight joint angles.
 * @param world       3-D landmarks used for the geometry
 * @param visibility  landmarks whose `visibility` gates each joint (defaults to `world`)
 */
export function jointAngles(world: readonly Landmark[], visibility: readonly Landmark[] = world, minVisibility = MIN_VISIBILITY): JointAngles {
  const one = (t: readonly [number, number, number]): number | null => {
    const [i, j, k] = t
    const a = world[i]
    const b = world[j]
    const c = world[k]
    if (!a || !b || !c) return null
    if (!isVisible(visibility[i], minVisibility) || !isVisible(visibility[j], minVisibility) || !isVisible(visibility[k], minVisibility)) return null
    return angleAt(a, b, c)
  }
  // Upper-body shots (a phone held close, a seated person) have no visible hips. The arm
  // elevation is then measured against "straight down" in the image instead of the torso,
  // which is the same thing for someone upright. World y points down, like image y.
  const shoulderUpright = (t: readonly [number, number, number]): number | null => {
    const [, j, k] = t
    const b = world[j]
    const c = world[k]
    if (!b || !c || !isVisible(visibility[j], minVisibility) || !isVisible(visibility[k], minVisibility)) return null
    return angleAt({ x: b.x, y: b.y + 1, z: b.z }, b, c)
  }
  const out = {} as JointAngles
  for (const joint of JOINTS) out[joint] = { left: one(TRIPLETS[joint].left), right: one(TRIPLETS[joint].right) }
  out.shoulder.left ??= shoulderUpright(TRIPLETS.shoulder.left)
  out.shoulder.right ??= shoulderUpright(TRIPLETS.shoulder.right)
  return out
}

export const EMPTY_ANGLES: JointAngles = {
  elbow: { left: null, right: null },
  shoulder: { left: null, right: null },
  hip: { left: null, right: null },
  knee: { left: null, right: null },
}

/** Absolute left/right difference in degrees; null unless both sides are known. */
export function sideDifference(pair: Record<Side, number | null>): number | null {
  return pair.left === null || pair.right === null ? null : Math.abs(pair.left - pair.right)
}

/** Mean of the sides that are known; null when neither is. */
export function sideMean(pair: Record<Side, number | null>): number | null {
  if (pair.left === null) return pair.right
  if (pair.right === null) return pair.left
  return (pair.left + pair.right) / 2
}

/** Mean visibility over the body landmarks this demo uses (0–1). 0 for an empty pose. */
export function meanVisibility(landmarks: readonly Landmark[]): number {
  const ids = Object.values(LM).filter((i) => i !== LM.nose)
  let sum = 0
  let n = 0
  for (const i of ids) {
    const lm = landmarks[i]
    if (!lm) continue
    sum += lm.visibility ?? 1
    n++
  }
  return n ? sum / n : 0
}
