import { describe, expect, it } from 'vitest'
import { LANDMARK_COUNT, LM, type Landmark } from './angles'
import { PoseTracker, SERIES_WINDOW_MS } from './tracker'

const p = (x: number, y: number, z = 0, visibility = 1): Landmark => ({ x, y, z, visibility })

/**
 * Standing figure in world-like coordinates (y down). `raise` 0–1 lifts both arms from the
 * sides to overhead; `squat` 0–1 bends the knees forward (toward the camera, −z).
 */
function figure(raise: number, squat: number, visibility = 1): Landmark[] {
  const lm: Landmark[] = Array.from({ length: LANDMARK_COUNT }, () => p(0, 0, 0, visibility))
  const a = raise * Math.PI
  const set = (i: number, x: number, y: number, z = 0) => (lm[i] = p(x, y, z, visibility))
  set(LM.leftShoulder, 0.2, -0.5)
  set(LM.rightShoulder, -0.2, -0.5)
  for (const [el, wr, sign] of [[LM.leftElbow, LM.leftWrist, 1], [LM.rightElbow, LM.rightWrist, -1]] as const) {
    set(el, sign * (0.2 + 0.3 * Math.sin(a)), -0.5 + 0.3 * Math.cos(a))
    set(wr, sign * (0.2 + 0.6 * Math.sin(a)), -0.5 + 0.6 * Math.cos(a))
  }
  const k = (squat * Math.PI) / 3 // thigh swings up to 60° forward
  for (const [hip, knee, ankle, x] of [[LM.leftHip, LM.leftKnee, LM.leftAnkle, 0.1], [LM.rightHip, LM.rightKnee, LM.rightAnkle, -0.1]] as const) {
    set(hip, x, 0)
    set(knee, x, 0.4 * Math.cos(k), -0.4 * Math.sin(k))
    set(ankle, x, 0.4 * Math.cos(k) + 0.4 * Math.cos(k), 0)
  }
  return lm
}

/** Image landmarks only need plausible x/y and visibility; reuse the same figure, shifted into 0–1. */
const toImage = (lm: Landmark[]) => lm.map((l) => ({ ...l, x: 0.5 + l.x * 0.5, y: 0.5 + l.y * 0.5 }))

function play(tracker: PoseTracker, seconds: number, fn: (t: number) => Landmark[] | null, t0 = 0, fps = 30) {
  let snap = tracker.update([], [], t0, 1)
  for (let i = 0; i <= seconds * fps; i++) {
    const t = i / fps
    const lm = fn(t)
    snap = lm ? tracker.update(toImage(lm), lm, t0 + t * 1000, 1) : tracker.update([], [], t0 + t * 1000, 1)
  }
  return snap
}

const wave = (t: number, period: number) => (1 - Math.cos((2 * Math.PI * t) / period)) / 2

describe('PoseTracker', () => {
  it('counts arm raises and not squats when only the arms move', () => {
    const tr = new PoseTracker()
    const snap = play(tr, 9, (t) => figure(wave(t, 3), 0))
    expect(snap.armRaise.count).toBe(3)
    expect(snap.squat.count).toBe(0)
    expect(snap.hasPose).toBe(true)
    expect(snap.visibility).toBe(1)
  })

  it('counts squats and not arm raises when only the legs move', () => {
    const tr = new PoseTracker()
    const snap = play(tr, 8, (t) => figure(0, wave(t, 2)))
    expect(snap.squat.count).toBe(4)
    expect(snap.armRaise.count).toBe(0)
  })

  it('reports no pose, null angles and no counts for empty frames', () => {
    const tr = new PoseTracker()
    const snap = play(tr, 2, () => null)
    expect(snap.hasPose).toBe(false)
    expect(snap.visibility).toBe(0)
    expect(snap.angles.knee.left).toBeNull()
    expect(snap.similarity).toBeNull()
    expect(snap.armRaise.count + snap.squat.count).toBe(0)
  })

  it('does not count while the body is not reliably visible', () => {
    const tr = new PoseTracker()
    const snap = play(tr, 9, (t) => figure(wave(t, 3), wave(t, 3), 0.2))
    expect(snap.armRaise.count).toBe(0)
    expect(snap.squat.count).toBe(0)
    expect(snap.angles.shoulder.left).toBeNull()
  })

  it('keeps a rep that spans a brief detection drop-out', () => {
    const tr = new PoseTracker()
    // lose the person for 0.3 s at the top of each raise
    const snap = play(tr, 9, (t) => (t % 3 > 1.4 && t % 3 < 1.7 ? null : figure(wave(t, 3), 0)))
    expect(snap.armRaise.count).toBe(3)
  })

  it('scores the reference pose and completes the hold challenge', () => {
    const tr = new PoseTracker()
    tr.setReferencePose('armsUp')
    const snap = play(tr, 4, () => figure(1, 0))
    expect(snap.similarity!).toBeGreaterThan(95)
    expect(snap.hold.done).toBe(true)
    tr.setReferencePose('tPose') // switching the reference restarts the challenge
    const after = play(tr, 0.2, () => figure(1, 0), 5000)
    expect(after.hold.done).toBe(false)
    expect(after.similarity!).toBeLessThan(80)
  })

  it('records a bounded time series per joint for the graph', () => {
    const tr = new PoseTracker()
    play(tr, 15, (t) => figure(wave(t, 3), 0))
    const s = tr.series.shoulder
    expect(s.at(-1)!.t - s[0]!.t).toBeLessThanOrEqual(SERIES_WINDOW_MS)
    expect(s.length).toBeGreaterThan(250)
    const values = s.map((pt) => pt.left!).filter((v) => v !== null)
    expect(Math.max(...values)).toBeGreaterThan(150)
    expect(Math.min(...values)).toBeLessThan(30)
  })

  it('resetCounts clears the counters only; reset clears everything', () => {
    const tr = new PoseTracker()
    play(tr, 6, (t) => figure(wave(t, 3), 0))
    tr.resetCounts()
    expect(tr.update([], [], 7000, 1).armRaise.count).toBe(0)
    expect(tr.series.shoulder.length).toBeGreaterThan(0)
    tr.reset()
    expect(tr.series.shoulder).toHaveLength(0)
  })
})
