/**
 * Whole-clip analysis of a pose track: one number per frame, then repetitions, tempo,
 * range of motion, left/right difference and posture shares. Everything here is
 * arithmetic on keypoints and runs in the browser; it is recomputed when the visitor
 * moves the target line. Pure functions.
 */
import { jointAngles, sideDifference, sideMean, type Landmark } from './angles'
import { poseAt, TRACK_MIN_SCORE, trunkLean, type PoseTrack } from './track'

export const EXERCISES = ['lunge', 'lift', 'press'] as const
export type Exercise = (typeof EXERCISES)[number]

/** What is plotted and counted for an exercise. */
export type Metric = 'knee' | 'lean' | 'armElevation'

export interface ExerciseSpec {
  metric: Metric
  /** Cross this to enter the active phase, and `exit` (the other way) to leave it. Degrees. */
  enter: number
  exit: number
  /** The adjustable line: a depth, a height or a caution level, in degrees. */
  target: { initial: number; min: number; max: number; step: number }
  /** 'below' = the movement should go under the line (knee bend); 'above' = over it. */
  targetSide: 'below' | 'above'
  /** Vertical range of the plot. */
  range: readonly [number, number]
}

/**
 * - lunge: mean knee angle; a rep is "bend below 110°, straighten above 150°".
 * - press: mean arm elevation; a rep is "raise above 135°, lower below 115°".
 * - lift:  trunk forward lean; a lift is "bent over (> 45°) → upright (< 25°) → bent over".
 *          The line is a caution level for the forward bend, not a goal.
 */
export const SPECS: Record<Exercise, ExerciseSpec> = {
  lunge: { metric: 'knee', enter: 110, exit: 150, target: { initial: 90, min: 40, max: 130, step: 5 }, targetSide: 'below', range: [30, 180] },
  press: { metric: 'armElevation', enter: 135, exit: 115, target: { initial: 160, min: 120, max: 180, step: 5 }, targetSide: 'above', range: [0, 180] },
  lift: { metric: 'lean', enter: 25, exit: 45, target: { initial: 45, min: 20, max: 80, step: 5 }, targetSide: 'above', range: [0, 90] },
}

/** Forward-lean bands in degrees: upright below the first, deeply bent from the caution line. */
export const UPRIGHT_BELOW = 20

export interface Series {
  fps: number
  /** The exercise's metric per frame; null where the joints were not seen. */
  primary: Array<number | null>
  left: Array<number | null>
  right: Array<number | null>
  knee: Array<number | null>
  lean: Array<number | null>
  elbow: Array<number | null>
  /** |left − right| of the metric, where it has two sides. */
  sideDiff: Array<number | null>
}

/** Fill runs of up to `maxGap` nulls by linear interpolation between their neighbours. */
export function fillGaps(values: ReadonlyArray<number | null>, maxGap: number): Array<number | null> {
  const out = values.slice()
  let i = 0
  while (i < out.length) {
    if (out[i] !== null) {
      i++
      continue
    }
    let j = i
    while (j < out.length && out[j] === null) j++
    const before = i > 0 ? out[i - 1]! : null
    const after = j < out.length ? out[j]! : null
    if (before !== null && after !== null && j - i <= maxGap) {
      for (let k = i; k < j; k++) out[k] = before + ((after - before) * (k - i + 1)) / (j - i + 1)
    }
    i = j
  }
  return out
}

export function computeSeries(track: PoseTrack, exercise: Exercise): Series {
  const n = track.frameCount
  const mk = () => new Array<number | null>(n).fill(null)
  const s = { primary: mk(), left: mk(), right: mk(), knee: mk(), lean: mk(), elbow: mk(), sideDiff: mk() }
  const metric = SPECS[exercise].metric
  for (let f = 0; f < n; f++) {
    const { plane }: { plane: Landmark[] } = poseAt(track, f)
    const a = jointAngles(plane, plane, TRACK_MIN_SCORE)
    s.knee[f] = sideMean(a.knee)
    s.elbow[f] = sideMean(a.elbow)
    s.lean[f] = trunkLean(plane)
    if (metric === 'lean') {
      s.primary[f] = s.lean[f]!
    } else {
      const pair = metric === 'knee' ? a.knee : a.shoulder
      s.left[f] = pair.left
      s.right[f] = pair.right
      s.primary[f] = sideMean(pair)
      s.sideDiff[f] = sideDifference(pair)
    }
  }
  const gap = Math.round(track.fps / 3)
  return {
    fps: track.fps,
    primary: fillGaps(s.primary, gap),
    left: fillGaps(s.left, gap),
    right: fillGaps(s.right, gap),
    knee: fillGaps(s.knee, gap),
    lean: fillGaps(s.lean, gap),
    elbow: fillGaps(s.elbow, gap),
    sideDiff: fillGaps(s.sideDiff, gap),
  }
}

export interface Rep {
  /** Frame where the movement leaves the rest side (or 0 when the clip starts mid-movement). */
  start: number
  /** First and last frame inside the active zone. */
  activeFrom: number
  activeTo: number
  /** Frame of the extreme value inside the active zone. */
  peak: number
  /** Frame where the movement is back on the rest side. */
  end: number
  peakValue: number
  /** True when the clip began after the movement had started. */
  startClipped: boolean
}

/**
 * Repetitions in a whole series, by hysteresis: active once the value passes `enter`,
 * finished once it has come back past `exit`. A movement still under way when the clip
 * ends is not counted, nor is one already in the active zone at the first frame; one that
 * is merely on its way there at the first frame is counted and marked `startClipped`.
 * Active phases shorter than `minActiveSec` are noise.
 */
export function findReps(values: ReadonlyArray<number | null>, fps: number, enter: number, exit: number, minActiveSec = 0.15): Rep[] {
  if (enter === exit) throw new Error('findReps needs two different thresholds')
  const dir = enter > exit ? 1 : -1
  const past = (v: number, line: number) => (v - line) * dir >= 0
  const reps: Rep[] = []
  let first = 0
  while (first < values.length && values[first] === null) first++
  if (first >= values.length) return reps
  // Already active at the start: skip until it has returned to rest.
  let i = first
  if (past(values[first]!, enter)) {
    while (i < values.length && (values[i] === null || past(values[i]!, exit))) i++
  }
  let lastRest = past(values[first]!, exit) ? -1 : first
  let sawRest = lastRest >= 0
  for (; i < values.length; i++) {
    const v = values[i]
    if (v === null || v === undefined) continue
    if (!past(v, exit)) {
      lastRest = i
      sawRest = true
      continue
    }
    if (!past(v, enter)) continue
    // Entered the active zone at i.
    const activeFrom = i
    let activeTo = i
    let peak = i
    let end = -1
    for (let j = i; j < values.length; j++) {
      const w = values[j]
      if (w === null || w === undefined) continue
      if (!past(w, exit)) {
        end = j
        break
      }
      if (past(w, enter)) {
        activeTo = j
        if ((w - values[peak]!) * dir > 0) peak = j
      }
    }
    if (end < 0) break // still under way at the end of the clip
    if ((activeTo - activeFrom + 1) / fps >= minActiveSec) {
      reps.push({ start: sawRest ? lastRest : first, activeFrom, activeTo, peak, end, peakValue: values[peak]!, startClipped: !sawRest })
    }
    lastRest = end
    sawRest = true
    i = end
  }
  return reps
}

export interface RepRow extends Rep {
  /** Seconds: whole movement, way in, time held in the active zone, way back. */
  durationSec: number
  goSec: number
  holdSec: number
  backSec: number
  /** The headline number of the row, in degrees (deepest knee bend, highest arm, largest forward bend). */
  value: number
  /** Frame at which `value` was measured (where a tap on the row seeks to). */
  valueFrame: number
  /** A second number: trunk lean at the bottom (lunge), left/right difference at the top (press), knee angle at the deepest bend (lift). */
  secondary: number | null
  /** Whether `value` is on the wanted side of the target line (lunge, press) or stayed under the caution line (lift). */
  ok: boolean
}

export interface Analysis {
  exercise: Exercise
  reps: RepRow[]
  /** Smallest and largest value of the metric over the clip. */
  min: number | null
  max: number | null
  /** Mean seconds per repetition; null without reps. */
  meanDurationSec: number | null
  /** Mean left/right difference at the peaks; null when the metric has one side only. */
  meanSideDiff: number | null
  /** Mean elbow angle at the peaks (press: how far the arms are straightened). */
  meanElbowAtPeak: number | null
  /** Share of the clip (0–1) with the trunk upright / leaning / beyond the caution line; null when the trunk was never seen. */
  posture: { upright: number; leaning: number; deep: number } | null
  /** Longest unbroken time beyond the caution line, seconds. */
  longestDeepSec: number
}

function extreme(values: ReadonlyArray<number | null>, from: number, to: number, sign: 1 | -1): number | null {
  let best: number | null = null
  for (let i = Math.max(0, from); i <= Math.min(values.length - 1, to); i++) {
    const v = values[i]
    if (v === null || v === undefined) continue
    if (best === null || (v - values[best]!) * sign > 0) best = i
  }
  return best
}

/** Posture shares of the trunk lean against the caution line. */
export function postureShares(lean: ReadonlyArray<number | null>, fps: number, line: number): { posture: Analysis['posture']; longestDeepSec: number } {
  let upright = 0
  let leaning = 0
  let deep = 0
  let run = 0
  let longest = 0
  for (const v of lean) {
    if (v === null) {
      run = 0
      continue
    }
    if (v >= line) {
      deep++
      run++
      longest = Math.max(longest, run)
    } else {
      run = 0
      if (v < Math.min(UPRIGHT_BELOW, line)) upright++
      else leaning++
    }
  }
  const n = upright + leaning + deep
  return { posture: n ? { upright: upright / n, leaning: leaning / n, deep: deep / n } : null, longestDeepSec: longest / fps }
}

export function analyze(series: Series, exercise: Exercise, target: number): Analysis {
  const spec = SPECS[exercise]
  const { fps } = series
  const reps = findReps(series.primary, fps, spec.enter, spec.exit)
  const rows: RepRow[] = reps.map((r, idx) => {
    let valueFrame = r.peak
    let value = r.peakValue
    let secondary: number | null
    let ok: boolean
    if (exercise === 'lift') {
      // The posture that matters is the forward bend the lift starts from.
      const from = idx > 0 ? reps[idx - 1]!.end : 0
      valueFrame = extreme(series.lean, from, r.activeFrom, 1) ?? r.start
      value = series.lean[valueFrame] ?? r.peakValue
      secondary = series.knee[valueFrame] ?? null
      ok = value < target
    } else if (exercise === 'lunge') {
      secondary = series.lean[r.peak] ?? null
      ok = value <= target
    } else {
      secondary = series.sideDiff[r.peak] ?? null
      ok = value >= target
    }
    return {
      ...r,
      durationSec: (r.end - r.start) / fps,
      goSec: (r.activeFrom - r.start) / fps,
      holdSec: (r.activeTo - r.activeFrom) / fps,
      backSec: (r.end - r.activeTo) / fps,
      value,
      valueFrame,
      secondary,
      ok,
    }
  })
  const known = series.primary.filter((v): v is number => v !== null)
  const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null)
  const diffs = spec.metric === 'lean' ? [] : rows.map((r) => series.sideDiff[r.peak]).filter((v): v is number => v !== null && v !== undefined)
  const elbows = rows.map((r) => series.elbow[r.peak]).filter((v): v is number => v !== null && v !== undefined)
  return {
    exercise,
    reps: rows,
    min: known.length ? Math.min(...known) : null,
    max: known.length ? Math.max(...known) : null,
    meanDurationSec: mean(rows.map((r) => r.durationSec)),
    meanSideDiff: mean(diffs),
    meanElbowAtPeak: mean(elbows),
    ...postureShares(series.lean, fps, exercise === 'lift' ? target : 45),
  }
}

/** Repetitions finished by `frame` (what the counter shows while the clip plays). */
export function repsDoneAt(reps: readonly Rep[], frame: number): number {
  let n = 0
  for (const r of reps) if (r.end <= frame) n++
  return n
}

/** Index of the repetition under way at `frame`, or −1. */
export function repAt(reps: readonly Rep[], frame: number): number {
  return reps.findIndex((r) => frame >= r.start && frame <= r.end)
}

/** Unbroken runs of frames where the value is at or above `line` (unknown frames end a run). */
export function runsAtOrAbove(values: ReadonlyArray<number | null>, line: number): Array<{ start: number; end: number }> {
  const runs: Array<{ start: number; end: number }> = []
  let start = -1
  for (let i = 0; i <= values.length; i++) {
    const v = i < values.length ? values[i] : null
    const on = v !== null && v !== undefined && v >= line
    if (on && start < 0) start = i
    if (!on && start >= 0) {
      runs.push({ start, end: i - 1 })
      start = -1
    }
  }
  return runs
}
