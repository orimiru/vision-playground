/**
 * Pose similarity against a reference pose, and the "hold the pose" challenge.
 *
 * A pose is described by the direction of each limb segment in a body-centred 2-D frame:
 * `u` runs from the right shoulder to the left shoulder and `v` from the hips up to the
 * shoulders. That makes the score independent of where the person stands in the image,
 * how large they appear, a mirrored preview, and a slight lean. Body proportions do not
 * matter because only directions are compared.
 */
import { isVisible, LM, MIN_VISIBILITY, type Landmark } from './angles'

export const SEGMENTS = ['leftUpperArm', 'leftForearm', 'rightUpperArm', 'rightForearm', 'leftThigh', 'leftShin', 'rightThigh', 'rightShin'] as const
export type Segment = (typeof SEGMENTS)[number]

const SEGMENT_ENDS: Record<Segment, readonly [number, number]> = {
  leftUpperArm: [LM.leftShoulder, LM.leftElbow],
  leftForearm: [LM.leftElbow, LM.leftWrist],
  rightUpperArm: [LM.rightShoulder, LM.rightElbow],
  rightForearm: [LM.rightElbow, LM.rightWrist],
  leftThigh: [LM.leftHip, LM.leftKnee],
  leftShin: [LM.leftKnee, LM.leftAnkle],
  rightThigh: [LM.rightHip, LM.rightKnee],
  rightShin: [LM.rightKnee, LM.rightAnkle],
}

/** Direction in the body frame: [toward the person's left, upward]. Need not be unit length. */
export type Direction = readonly [number, number]

export interface ReferencePose {
  /** Segments that must be visible for a score to be reported. */
  required: readonly Segment[]
  directions: Partial<Record<Segment, Direction>>
}

const DOWN: Direction = [0, -1]
const UP: Direction = [0, 1]
const OUT_LEFT: Direction = [1, 0]
const OUT_RIGHT: Direction = [-1, 0]
const LEGS = { leftThigh: DOWN, leftShin: DOWN, rightThigh: DOWN, rightShin: DOWN }
const ARMS: readonly Segment[] = ['leftUpperArm', 'leftForearm', 'rightUpperArm', 'rightForearm']

export const REFERENCE_POSES = {
  /** Arms straight out to the sides, standing. */
  tPose: { required: ARMS, directions: { leftUpperArm: OUT_LEFT, leftForearm: OUT_LEFT, rightUpperArm: OUT_RIGHT, rightForearm: OUT_RIGHT, ...LEGS } },
  /** Both arms straight up, standing. */
  armsUp: { required: ARMS, directions: { leftUpperArm: UP, leftForearm: UP, rightUpperArm: UP, rightForearm: UP, ...LEGS } },
} satisfies Record<string, ReferencePose>

export type ReferencePoseId = keyof typeof REFERENCE_POSES
export const REFERENCE_POSE_IDS = Object.keys(REFERENCE_POSES) as ReferencePoseId[]

/** A segment this far off (degrees) or more scores zero. */
export const ZERO_SCORE_ANGLE = 90

/**
 * Similarity 0–100, or null when the torso or a required segment is not visible.
 * @param landmarks  image-space landmarks (x right, y down)
 * @param aspect     image width / height, to undo the normalisation of x and y
 */
export function poseSimilarity(landmarks: readonly Landmark[], ref: ReferencePose, aspect = 1, minVisibility = MIN_VISIBILITY): number | null {
  const ls = landmarks[LM.leftShoulder]
  const rs = landmarks[LM.rightShoulder]
  const lh = landmarks[LM.leftHip]
  const rh = landmarks[LM.rightHip]
  if (!isVisible(ls, minVisibility) || !isVisible(rs, minVisibility)) return null

  // Body frame in image pixels-ish units (x scaled by aspect), y flipped to point up.
  let ux = (ls.x - rs.x) * aspect
  let uy = -(ls.y - rs.y)
  const un = Math.hypot(ux, uy)
  if (!(un > 1e-6)) return null
  ux /= un
  uy /= un
  // "Up" is perpendicular to the shoulder line, on the side away from the hips. Without
  // visible hips (upper-body shot) assume the person is upright in the image.
  let vx = -uy
  let vy = ux
  const hipsSeen = isVisible(lh, minVisibility) && isVisible(rh, minVisibility)
  const upX = hipsSeen ? ((ls.x + rs.x) / 2 - (lh.x + rh.x) / 2) * aspect : 0
  const upY = hipsSeen ? -((ls.y + rs.y) / 2 - (lh.y + rh.y) / 2) : 1
  if (vx * upX + vy * upY < 0) {
    vx = -vx
    vy = -vy
  }

  let sum = 0
  let n = 0
  for (const seg of SEGMENTS) {
    const target = ref.directions[seg]
    if (!target) continue
    const [i, j] = SEGMENT_ENDS[seg]
    const a = landmarks[i]
    const b = landmarks[j]
    if (!isVisible(a, minVisibility) || !isVisible(b, minVisibility)) {
      if (ref.required.includes(seg)) return null
      continue
    }
    const dx = (b.x - a.x) * aspect
    const dy = -(b.y - a.y)
    const dn = Math.hypot(dx, dy)
    const tn = Math.hypot(target[0], target[1])
    if (!(dn > 1e-6) || !(tn > 1e-6)) continue
    const cos = ((dx * ux + dy * uy) * target[0] + (dx * vx + dy * vy) * target[1]) / (dn * tn)
    const off = (Math.acos(Math.min(1, Math.max(-1, cos))) * 180) / Math.PI
    sum += Math.max(0, 1 - off / ZERO_SCORE_ANGLE)
    n++
  }
  return n ? (100 * sum) / n : null
}

export interface HoldConfig {
  /** Score needed to count as "in the pose". */
  threshold: number
  /** How long the pose must be held. */
  holdMs: number
  /** Dips below the threshold (or missing samples) shorter than this do not reset progress. */
  graceMs: number
}

export const HOLD: HoldConfig = { threshold: 80, holdMs: 3000, graceMs: 350 }

export interface HoldState {
  /** 0–1 */
  progress: number
  done: boolean
  holding: boolean
}

/** "Hold the pose for N seconds" with a short grace period for jitter. */
export class HoldChallenge {
  private heldMs = 0
  private lastT: number | null = null
  private lastGoodT: number | null = null
  private done = false
  private holding = false
  private readonly cfg: HoldConfig

  constructor(cfg: HoldConfig = HOLD) {
    this.cfg = cfg
  }

  update(score: number | null, tMs: number): HoldState {
    if (this.done) return this.state()
    const good = score !== null && score >= this.cfg.threshold
    // Only time spent between two consecutive updates counts, capped so that a stalled
    // tab or a long gap cannot complete the challenge by itself.
    const dt = this.lastT === null ? 0 : Math.min(Math.max(0, tMs - this.lastT), 250)
    this.lastT = tMs
    if (good) {
      if (this.holding) this.heldMs += dt
      this.holding = true
      this.lastGoodT = tMs
    } else if (this.lastGoodT === null || tMs - this.lastGoodT > this.cfg.graceMs) {
      this.heldMs = 0
      this.holding = false
      this.lastGoodT = null
    }
    if (this.heldMs >= this.cfg.holdMs) this.done = true
    return this.state()
  }

  reset(): void {
    this.heldMs = 0
    this.lastT = null
    this.lastGoodT = null
    this.done = false
    this.holding = false
  }

  state(): HoldState {
    return { progress: this.done ? 1 : Math.min(1, this.heldMs / this.cfg.holdMs), done: this.done, holding: this.holding }
  }
}
