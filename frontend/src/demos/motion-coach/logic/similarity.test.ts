import { describe, expect, it } from 'vitest'
import { LANDMARK_COUNT, LM, type Landmark } from './angles'
import { HOLD, HoldChallenge, poseSimilarity, REFERENCE_POSES } from './similarity'

const p = (x: number, y: number, visibility = 1): Landmark => ({ x, y, z: 0, visibility })

type Arms = 'down' | 'tee' | 'up'

/**
 * Image-space pose (x right, y down, normalised 0–1) of a person facing the camera:
 * their left side appears on the right of the image.
 */
function pose(arms: Arms, opts: { cx?: number; cy?: number; scale?: number } = {}): Landmark[] {
  const { cx = 0.5, cy = 0.5, scale = 1 } = opts
  const at = (dx: number, dy: number) => p(cx + dx * scale, cy + dy * scale)
  const lm: Landmark[] = Array.from({ length: LANDMARK_COUNT }, () => at(0, 0))
  lm[LM.leftShoulder] = at(0.08, -0.2)
  lm[LM.rightShoulder] = at(-0.08, -0.2)
  lm[LM.leftHip] = at(0.05, 0.05)
  lm[LM.rightHip] = at(-0.05, 0.05)
  lm[LM.leftKnee] = at(0.05, 0.22)
  lm[LM.rightKnee] = at(-0.05, 0.22)
  lm[LM.leftAnkle] = at(0.05, 0.4)
  lm[LM.rightAnkle] = at(-0.05, 0.4)
  const arm = { down: [0, 0.12], tee: [0.12, 0], up: [0, -0.12] }[arms] as [number, number]
  lm[LM.leftElbow] = at(0.08 + arm[0], -0.2 + arm[1])
  lm[LM.leftWrist] = at(0.08 + 2 * arm[0], -0.2 + 2 * arm[1])
  lm[LM.rightElbow] = at(-0.08 - arm[0], -0.2 + arm[1])
  lm[LM.rightWrist] = at(-0.08 - 2 * arm[0], -0.2 + 2 * arm[1])
  return lm
}

const mirrorX = (lm: Landmark[]) => lm.map((l) => ({ ...l, x: 1 - l.x }))
const rotate = (lm: Landmark[], deg: number) => {
  const r = (deg * Math.PI) / 180
  return lm.map((l) => ({ ...l, x: 0.5 + (l.x - 0.5) * Math.cos(r) - (l.y - 0.5) * Math.sin(r), y: 0.5 + (l.x - 0.5) * Math.sin(r) + (l.y - 0.5) * Math.cos(r) }))
}

describe('poseSimilarity', () => {
  const T = REFERENCE_POSES.tPose
  const UP = REFERENCE_POSES.armsUp

  it('scores the matching pose ~100 and other poses clearly lower', () => {
    expect(poseSimilarity(pose('tee'), T)).toBeCloseTo(100, 0)
    expect(poseSimilarity(pose('up'), UP)).toBeCloseTo(100, 0)
    // arms down vs T-pose: all four arm segments are 90° off (score 0), legs match (score 1)
    expect(poseSimilarity(pose('down'), T)).toBeCloseTo(50, 0)
    expect(poseSimilarity(pose('down'), UP)).toBeCloseTo(50, 0)
    expect(poseSimilarity(pose('tee'), UP)!).toBeLessThan(HOLD.threshold)
    expect(poseSimilarity(pose('up'), T)!).toBeLessThan(HOLD.threshold)
  })

  it('does not depend on position or size in the frame', () => {
    const a = poseSimilarity(pose('tee'), T)!
    expect(poseSimilarity(pose('tee', { cx: 0.3, cy: 0.6, scale: 0.4 }), T)).toBeCloseTo(a, 5)
  })

  it('does not depend on the frame aspect ratio when given it', () => {
    // The same physical pose in a 16:9 frame: normalised x is squeezed by 9/16.
    const wide = pose('tee').map((l) => ({ ...l, x: 0.5 + ((l.x - 0.5) * 9) / 16 }))
    expect(poseSimilarity(wide, T, 16 / 9)).toBeCloseTo(poseSimilarity(pose('tee'), T)!, 3)
  })

  it('is unaffected by a mirrored image and by the person facing away', () => {
    // Mirroring the pixels but keeping the labels = a person seen from behind.
    expect(poseSimilarity(mirrorX(pose('tee')), T)).toBeCloseTo(100, 0)
    expect(poseSimilarity(mirrorX(pose('up')), UP)).toBeCloseTo(100, 0)
  })

  it('tolerates a slight lean of the whole body', () => {
    expect(poseSimilarity(rotate(pose('tee'), 12), T)!).toBeGreaterThan(95)
  })

  it('degrades smoothly with the size of the error', () => {
    const scores = [0, 20, 45, 70].map((d) => {
      const lm = pose('tee')
      const r = (d * Math.PI) / 180
      // drop both arms by d degrees
      for (const [sh, el, wr, sign] of [[LM.leftShoulder, LM.leftElbow, LM.leftWrist, 1], [LM.rightShoulder, LM.rightElbow, LM.rightWrist, -1]] as const) {
        const s = lm[sh]!
        lm[el] = p(s.x + sign * 0.12 * Math.cos(r), s.y + 0.12 * Math.sin(r))
        lm[wr] = p(s.x + sign * 0.24 * Math.cos(r), s.y + 0.24 * Math.sin(r))
      }
      return poseSimilarity(lm, T)!
    })
    expect(scores[0]).toBeGreaterThan(scores[1]!)
    expect(scores[1]).toBeGreaterThan(scores[2]!)
    expect(scores[2]).toBeGreaterThan(scores[3]!)
    expect(scores[1]!).toBeGreaterThan(HOLD.threshold) // 20° off still passes
    expect(scores[2]!).toBeLessThan(HOLD.threshold) // 45° off does not
  })

  it('returns null when a required arm segment or a shoulder is not visible', () => {
    const lm = pose('tee')
    lm[LM.leftWrist] = { ...lm[LM.leftWrist]!, visibility: 0.1 }
    expect(poseSimilarity(lm, T)).toBeNull()
    const noShoulder = pose('tee')
    noShoulder[LM.rightShoulder] = { ...noShoulder[LM.rightShoulder]!, visibility: 0.1 }
    expect(poseSimilarity(noShoulder, T)).toBeNull()
    expect(poseSimilarity([], T)).toBeNull()
  })

  it('judges on the arms alone when the legs are out of frame (upper-body shot)', () => {
    const lm = pose('tee')
    for (const i of [LM.leftHip, LM.rightHip, LM.leftKnee, LM.rightKnee, LM.leftAnkle, LM.rightAnkle]) lm[i] = { ...lm[i]!, visibility: 0.05 }
    expect(poseSimilarity(lm, T)).toBeCloseTo(100, 0)
    const down = pose('down')
    for (const i of [LM.leftHip, LM.rightHip, LM.leftKnee, LM.rightKnee, LM.leftAnkle, LM.rightAnkle]) down[i] = { ...down[i]!, visibility: 0.05 }
    expect(poseSimilarity(down, T)).toBeCloseTo(0, 0)
  })

  it('returns null for coincident shoulders instead of NaN', () => {
    const lm = pose('tee')
    lm[LM.leftShoulder] = { ...lm[LM.rightShoulder]! }
    expect(poseSimilarity(lm, T)).toBeNull()
  })
})

describe('HoldChallenge', () => {
  const run = (c: HoldChallenge, score: number | null, fromMs: number, toMs: number, stepMs = 50) => {
    let s = c.state()
    for (let t = fromMs; t <= toMs; t += stepMs) s = c.update(score, t)
    return s
  }

  it('completes after holding above the threshold for the hold time', () => {
    const c = new HoldChallenge()
    expect(run(c, 95, 0, HOLD.holdMs - 200).done).toBe(false)
    const s = run(c, 95, HOLD.holdMs - 150, HOLD.holdMs + 100)
    expect(s.done).toBe(true)
    expect(s.progress).toBe(1)
  })

  it('reports progress while holding', () => {
    const c = new HoldChallenge()
    const s = run(c, 90, 0, HOLD.holdMs / 2)
    expect(s.holding).toBe(true)
    expect(s.progress).toBeGreaterThan(0.4)
    expect(s.progress).toBeLessThan(0.6)
  })

  it('never starts below the threshold', () => {
    const c = new HoldChallenge()
    const s = run(c, HOLD.threshold - 1, 0, 10_000)
    expect(s).toEqual({ progress: 0, done: false, holding: false })
  })

  it('survives a dip shorter than the grace period', () => {
    const c = new HoldChallenge()
    run(c, 90, 0, 1500)
    run(c, 60, 1550, 1550 + HOLD.graceMs - 100)
    expect(c.state().progress).toBeGreaterThan(0.4)
    expect(run(c, 90, 1550 + HOLD.graceMs - 50, 4000).done).toBe(true)
  })

  it('resets when the pose is lost for longer than the grace period', () => {
    const c = new HoldChallenge()
    run(c, 90, 0, 2000)
    const s = run(c, 60, 2050, 2050 + HOLD.graceMs + 200)
    expect(s.progress).toBe(0)
    expect(s.holding).toBe(false)
    expect(run(c, 90, 3000, 3000 + HOLD.holdMs - 300).done).toBe(false)
  })

  it('treats missing scores like a dip, and jitter around the threshold does not complete it early', () => {
    const c = new HoldChallenge()
    run(c, 90, 0, 1000)
    expect(run(c, null, 1050, 1050 + HOLD.graceMs + 200).progress).toBe(0)
    const j = new HoldChallenge()
    let s = j.state()
    for (let i = 0; i * 50 <= HOLD.holdMs - 500; i++) s = j.update(HOLD.threshold + (i % 2 ? 2 : -2), i * 50)
    expect(s.done).toBe(false)
  })

  it('does not credit a long stall between frames', () => {
    const c = new HoldChallenge()
    c.update(95, 0)
    c.update(95, 50)
    const s = c.update(95, 60_000) // tab was frozen for a minute
    expect(s.done).toBe(false)
    expect(s.progress).toBeLessThan(0.2)
  })

  it('stays done until reset', () => {
    const c = new HoldChallenge()
    run(c, 95, 0, HOLD.holdMs + 200)
    expect(c.update(0, 99_999).done).toBe(true)
    c.reset()
    expect(c.state()).toEqual({ progress: 0, done: false, holding: false })
  })
})
