import { describe, expect, it } from 'vitest'
import { ARM_RAISE, RepCounter, SQUAT, type RepConfig } from './reps'

/** Feed samples at a fixed rate; returns the final count. */
function feed(counter: RepCounter, values: Array<number | null>, stepMs = 33, t0 = 0): number {
  let last = counter.state()
  values.forEach((v, i) => {
    last = counter.update(v, t0 + i * stepMs)
  })
  return last.count
}

/** Linear ramp a → b in n samples. */
const ramp = (a: number, b: number, n: number) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1))
const hold = (v: number, n: number) => Array.from<number>({ length: n }).fill(v)
/** Deterministic pseudo-noise in [-amp, amp]. */
const noise = (i: number, amp: number) => Math.sin(i * 12.9898) * amp

describe('RepCounter — arm raise (active above the threshold)', () => {
  const oneRep = [...hold(20, 10), ...ramp(20, 170, 20), ...hold(170, 10), ...ramp(170, 20, 20), ...hold(20, 10)]

  it('counts one full up-and-down cycle as one rep, on the way back down', () => {
    const c = new RepCounter(ARM_RAISE)
    const up = [...hold(20, 10), ...ramp(20, 170, 20), ...hold(170, 10)]
    expect(feed(c, up)).toBe(0) // not counted until the arms come back down
    expect(c.state().phase).toBe('active')
    expect(feed(c, [...ramp(170, 20, 20), ...hold(20, 10)], 33, up.length * 33)).toBe(1)
    expect(c.state().phase).toBe('rest')
  })

  it('counts several reps', () => {
    const c = new RepCounter(ARM_RAISE)
    expect(feed(c, [...oneRep, ...oneRep, ...oneRep])).toBe(3)
  })

  it('does not count when the signal only jitters around the enter threshold', () => {
    const c = new RepCounter(ARM_RAISE)
    const jitter = Array.from({ length: 300 }, (_, i) => ARM_RAISE.enter + noise(i, 6))
    expect(feed(c, [...hold(20, 5), ...jitter])).toBe(0)
  })

  it('does not count when the signal only jitters around the exit threshold', () => {
    const c = new RepCounter(ARM_RAISE)
    const jitter = Array.from({ length: 300 }, (_, i) => ARM_RAISE.exit + noise(i, 6))
    expect(feed(c, jitter)).toBe(0)
    // …and while "up", wobbling around the exit threshold completes at most the one rep.
    const c2 = new RepCounter(ARM_RAISE)
    expect(feed(c2, [...hold(20, 5), ...hold(170, 20), ...jitter, ...hold(20, 10)])).toBe(1)
  })

  it('counts a noisy but real rep exactly once', () => {
    const c = new RepCounter(ARM_RAISE)
    const noisy = oneRep.map((v, i) => v + noise(i, 5))
    expect(feed(c, [...noisy, ...noisy])).toBe(2)
  })

  it('ignores a single-frame spike (shorter than the dwell time)', () => {
    const c = new RepCounter(ARM_RAISE)
    expect(feed(c, [...hold(20, 10), 175, ...hold(20, 10), 175, 175, ...hold(20, 10)])).toBe(0)
    expect(c.state().phase).toBe('rest')
  })

  it('ignores a half-raise that never reaches the enter threshold', () => {
    const c = new RepCounter(ARM_RAISE)
    expect(feed(c, [...hold(20, 10), ...ramp(20, ARM_RAISE.enter - 5, 20), ...ramp(ARM_RAISE.enter - 5, 20, 20)])).toBe(0)
  })

  it('freezes on missing samples: no count, and a rep under way is not lost', () => {
    const c = new RepCounter(ARM_RAISE)
    const withGap = [...hold(20, 10), ...ramp(20, 170, 20), ...hold(170, 5), ...Array.from<null>({ length: 30 }).fill(null), ...hold(170, 5), ...ramp(170, 20, 20), ...hold(20, 10)]
    expect(feed(c, withGap)).toBe(1)
    const onlyGaps = new RepCounter(ARM_RAISE)
    expect(feed(onlyGaps, [null, null, Number.NaN, null])).toBe(0)
  })

  it('does not let a dwell timer bridge a gap in the data', () => {
    const c = new RepCounter({ ...ARM_RAISE, minDwellMs: 100 })
    // one "up" sample, a long gap, one more "up" sample: two isolated frames, not a held pose
    c.update(20, 0)
    c.update(170, 33)
    c.update(null, 66)
    c.update(null, 500)
    expect(c.update(170, 533).phase).toBe('rest')
    expect(c.update(170, 566).phase).toBe('rest')
    expect(c.update(170, 640).phase).toBe('active')
  })

  it('rejects a cycle faster than the minimum rep time', () => {
    const cfg: RepConfig = { enter: 135, exit: 115, minDwellMs: 0, minRepMs: 400 }
    const c = new RepCounter(cfg)
    expect(feed(c, [20, 170, 20, 170, 20], 50)).toBe(0)
    expect(feed(new RepCounter(cfg), [20, 170, 170, 170, 170, 170, 170, 170, 170, 170, 20], 50)).toBe(1)
  })

  it('works at low frame rates (10 fps)', () => {
    const c = new RepCounter(ARM_RAISE)
    const slow = [...hold(20, 3), ...ramp(20, 170, 6), ...hold(170, 3), ...ramp(170, 20, 6), ...hold(20, 3)]
    expect(feed(c, [...slow, ...slow], 100)).toBe(2)
  })

  it('reports progress between the thresholds and resets cleanly', () => {
    const c = new RepCounter(ARM_RAISE)
    expect(c.update(ARM_RAISE.exit, 0).progress).toBe(0)
    expect(c.update((ARM_RAISE.exit + ARM_RAISE.enter) / 2, 33).progress).toBeCloseTo(0.5)
    expect(c.update(180, 66).progress).toBe(1)
    feed(c, oneRep, 33, 1000)
    c.reset()
    expect(c.state()).toEqual({ count: 0, phase: 'rest', progress: 0 })
  })
})

describe('RepCounter — squat (active below the threshold)', () => {
  const oneSquat = [...hold(170, 10), ...ramp(170, 80, 20), ...hold(80, 10), ...ramp(80, 170, 20), ...hold(170, 10)]

  it('counts down-and-up as one rep', () => {
    expect(feed(new RepCounter(SQUAT), [...oneSquat, ...oneSquat])).toBe(2)
  })

  it('ignores a shallow knee bend', () => {
    const shallow = [...hold(170, 10), ...ramp(170, SQUAT.enter + 8, 20), ...ramp(SQUAT.enter + 8, 170, 20)]
    expect(feed(new RepCounter(SQUAT), shallow)).toBe(0)
  })

  it('does not count jitter around either threshold', () => {
    const atEnter = Array.from({ length: 300 }, (_, i) => SQUAT.enter + noise(i, 6))
    expect(feed(new RepCounter(SQUAT), [...hold(170, 5), ...atEnter])).toBe(0)
    const atExit = Array.from({ length: 300 }, (_, i) => SQUAT.exit + noise(i, 6))
    expect(feed(new RepCounter(SQUAT), atExit)).toBe(0)
  })

  it('progress is 1 at the bottom and 0 standing', () => {
    const c = new RepCounter(SQUAT)
    expect(c.update(175, 0).progress).toBe(0)
    expect(c.update(70, 33).progress).toBe(1)
  })
})

it('rejects a configuration without hysteresis', () => {
  expect(() => new RepCounter({ enter: 100, exit: 100, minDwellMs: 0, minRepMs: 0 })).toThrow()
})
