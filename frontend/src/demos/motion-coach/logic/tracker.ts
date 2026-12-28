/**
 * Per-frame bookkeeping: landmarks in, everything the UI shows out.
 * Holds the smoothers, rep counters, challenge and plot history. No DOM, no MediaPipe.
 */
import { EMPTY_ANGLES, jointAngles, JOINTS, meanVisibility, sideMean, type Joint, type JointAngles, type Landmark, type Side } from './angles'
import { ARM_RAISE, RepCounter, SQUAT, type RepState } from './reps'
import { HoldChallenge, poseSimilarity, REFERENCE_POSES, type HoldState, type ReferencePoseId } from './similarity'
import { pushSeries, Smoother, type SeriesPoint } from './smoothing'

export const SERIES_WINDOW_MS = 10_000

export interface Snapshot {
  hasPose: boolean
  /** Mean landmark visibility, 0–1. */
  visibility: number
  angles: JointAngles
  armRaise: RepState
  squat: RepState
  /** 0–100 against the selected reference pose; null when it cannot be judged. */
  similarity: number | null
  hold: HoldState
}

const SIDES: readonly Side[] = ['left', 'right']

export class PoseTracker {
  readonly series: Record<Joint, SeriesPoint[]> = { elbow: [], shoulder: [], hip: [], knee: [] }
  private readonly smoothers: Record<Joint, Record<Side, Smoother>>
  private readonly similaritySmoother = new Smoother(150, 300)
  private readonly arm = new RepCounter(ARM_RAISE)
  private readonly squat = new RepCounter(SQUAT)
  private readonly hold = new HoldChallenge()
  private pose: ReferencePoseId = 'tPose'

  constructor() {
    const make = () => ({ left: new Smoother(), right: new Smoother() })
    this.smoothers = { elbow: make(), shoulder: make(), hip: make(), knee: make() }
  }

  setReferencePose(id: ReferencePoseId): void {
    if (id === this.pose) return
    this.pose = id
    this.similaritySmoother.reset()
    this.hold.reset()
  }

  /**
   * @param image   normalised image landmarks (for visibility and similarity); empty = no person
   * @param world   world landmarks in metres (for angles)
   * @param aspect  frame width / height
   */
  update(image: readonly Landmark[], world: readonly Landmark[], tMs: number, aspect: number): Snapshot {
    const hasPose = image.length > 0 && world.length > 0
    const raw = hasPose ? jointAngles(world, image) : EMPTY_ANGLES
    const angles = {} as JointAngles
    for (const joint of JOINTS) {
      const pair = { left: null as number | null, right: null as number | null }
      for (const side of SIDES) pair[side] = this.smoothers[joint][side].update(raw[joint][side], tMs)
      angles[joint] = pair
      pushSeries(this.series[joint], { t: tMs, left: pair.left, right: pair.right }, SERIES_WINDOW_MS)
    }
    const armRaise = this.arm.update(sideMean(angles.shoulder), tMs)
    const squat = this.squat.update(sideMean(angles.knee), tMs)
    const similarity = this.similaritySmoother.update(hasPose ? poseSimilarity(image, REFERENCE_POSES[this.pose], aspect) : null, tMs)
    const hold = this.hold.update(similarity, tMs)
    return { hasPose, visibility: hasPose ? meanVisibility(image) : 0, angles, armRaise, squat, similarity, hold }
  }

  resetCounts(): void {
    this.arm.reset()
    this.squat.reset()
  }

  resetChallenge(): void {
    this.hold.reset()
  }

  /** Forget everything (new video source). */
  reset(): void {
    this.resetCounts()
    this.resetChallenge()
    this.similaritySmoother.reset()
    for (const joint of JOINTS) {
      this.series[joint].length = 0
      for (const side of SIDES) this.smoothers[joint][side].reset()
    }
  }
}

export const EMPTY_SNAPSHOT: Snapshot = {
  hasPose: false,
  visibility: 0,
  angles: EMPTY_ANGLES,
  armRaise: { count: 0, phase: 'rest', progress: 0 },
  squat: { count: 0, phase: 'rest', progress: 0 },
  similarity: null,
  hold: { progress: 0, done: false, holding: false },
}
