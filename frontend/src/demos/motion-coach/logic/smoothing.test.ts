import { describe, expect, it } from 'vitest'
import { FpsMeter, pushSeries, Smoother, type SeriesPoint } from './smoothing'

describe('Smoother', () => {
  it('starts at the first sample and converges to a step', () => {
    const s = new Smoother(100)
    expect(s.update(10, 0)).toBe(10)
    const after1Tau = s.update(20, 100)!
    expect(after1Tau).toBeCloseTo(10 + 10 * (1 - Math.exp(-1)), 5)
    let v = after1Tau
    for (let t = 133; t < 2000; t += 33) v = s.update(20, t)!
    expect(v).toBeCloseTo(20, 2)
  })

  it('smooths equally at 15 fps and 60 fps (time-based, not per-frame)', () => {
    // the same 400 ms of a step input, sampled 24 times or 6 times
    const run = (steps: number) => {
      const s = new Smoother(120)
      s.update(0, 0)
      let v = 0
      for (let i = 1; i <= steps; i++) v = s.update(100, (400 * i) / steps)!
      return v
    }
    expect(run(24)).toBeCloseTo(run(6), 6)
    expect(run(24)).toBeCloseTo(100 * (1 - Math.exp(-400 / 120)), 6)
  })

  it('reduces jitter', () => {
    const s = new Smoother(120)
    const out: number[] = []
    for (let i = 0; i < 200; i++) out.push(s.update(90 + (i % 2 ? 5 : -5), i * 33)!)
    const tail = out.slice(50)
    expect(Math.max(...tail) - Math.min(...tail)).toBeLessThan(3)
  })

  it('holds the last value over a short gap, then gives up', () => {
    const s = new Smoother(100, 400)
    s.update(50, 0)
    expect(s.update(null, 200)).toBe(50)
    expect(s.update(null, 400)).toBe(50)
    expect(s.update(null, 401)).toBeNull()
    // the next valid sample restarts from itself instead of gliding from the stale value
    expect(s.update(120, 500)).toBe(120)
  })

  it('treats NaN/Infinity as missing and never returns NaN', () => {
    const s = new Smoother()
    expect(s.update(Number.NaN, 0)).toBeNull()
    s.update(30, 10)
    expect(s.update(Number.POSITIVE_INFINITY, 20)).toBe(30)
  })

  it('tolerates a repeated or backwards timestamp', () => {
    const s = new Smoother(100)
    s.update(10, 100)
    expect(s.update(20, 100)).toBe(10)
    expect(s.update(20, 50)).toBe(10)
  })

  it('passes samples through when tau is 0, and reset forgets', () => {
    const s = new Smoother(0)
    s.update(1, 0)
    expect(s.update(9, 1)).toBe(9)
    s.reset()
    expect(s.update(null, 2)).toBeNull()
  })
})

describe('FpsMeter', () => {
  it('measures a steady rate', () => {
    const m = new FpsMeter(1000)
    let fps = 0
    for (let i = 0; i <= 60; i++) fps = m.tick(i * (1000 / 30))
    expect(fps).toBeCloseTo(30, 0)
  })

  it('is 0 until two frames were seen and forgets old frames', () => {
    const m = new FpsMeter(1000)
    expect(m.fps()).toBe(0)
    expect(m.tick(0)).toBe(0)
    for (let i = 1; i <= 30; i++) m.tick(i * 10) // 100 fps burst
    expect(m.tick(5000)).toBe(0) // long stall: only this frame is inside the window
    expect(m.tick(5100)).toBeCloseTo(10)
  })

  it('does not divide by zero on identical timestamps', () => {
    const m = new FpsMeter()
    m.tick(5)
    expect(m.tick(5)).toBe(0)
    m.reset()
    expect(m.fps()).toBe(0)
  })
})

describe('pushSeries', () => {
  const pt = (t: number): SeriesPoint => ({ t, left: t, right: null })

  it('keeps only the window', () => {
    const s: SeriesPoint[] = []
    for (let t = 0; t <= 2000; t += 100) pushSeries(s, pt(t), 1000)
    expect(s[0]!.t).toBe(1000)
    expect(s.at(-1)!.t).toBe(2000)
    expect(s).toHaveLength(11)
  })

  it('restarts when time goes backwards', () => {
    const s: SeriesPoint[] = []
    pushSeries(s, pt(500), 1000)
    pushSeries(s, pt(600), 1000)
    pushSeries(s, pt(100), 1000)
    expect(s.map((p) => p.t)).toEqual([100])
  })
})
