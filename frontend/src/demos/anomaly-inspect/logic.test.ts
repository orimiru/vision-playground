import { describe, expect, it } from 'vitest'
import { AXIS_END, axisX, dotPlot, heatColor, initialIndex, isFlagged, outcomeOf, paintHeat, polysToPath, tally, upsample } from './logic'

describe('verdicts', () => {
  it('flags at score >= threshold', () => {
    expect(isFlagged(50, 50)).toBe(true)
    expect(isFlagged(49.99, 50)).toBe(false)
  })
  it('names the four outcomes', () => {
    expect(outcomeOf(80, true, 50)).toBe('caught')
    expect(outcomeOf(20, true, 50)).toBe('missed')
    expect(outcomeOf(80, false, 50)).toBe('falseAlarm')
    expect(outcomeOf(20, false, 50)).toBe('passed')
  })
  it('tallies every image exactly once and follows the threshold', () => {
    const scores = [10, 40, 60, 90, 30, 70]
    const defect = [false, false, false, true, true, true]
    expect(tally(scores, defect, 50)).toEqual({ caught: 2, missed: 1, falseAlarm: 1, passed: 2 })
    expect(tally(scores, defect, 0)).toEqual({ caught: 3, missed: 0, falseAlarm: 3, passed: 0 })
    expect(tally(scores, defect, 100)).toEqual({ caught: 0, missed: 3, falseAlarm: 0, passed: 3 })
    const t = tally(scores, defect, 35)
    expect(t.caught + t.missed + t.falseAlarm + t.passed).toBe(scores.length)
  })
})

describe('heat map colours', () => {
  it('is transparent well below the threshold and strong above it', () => {
    expect(heatColor(20, 50)[3]).toBe(0)
    expect(heatColor(30, 50)[3]).toBe(0)
    expect(heatColor(45, 50)[3]).toBeGreaterThan(0)
    expect(heatColor(60, 50)[3]).toBe(190)
    expect(heatColor(200, 50)).toEqual([255, 0, 30, 190])
  })
  it('goes from yellow to red', () => {
    expect(heatColor(30, 50)[1]).toBe(230)
    expect(heatColor(50, 50)[1]).toBeLessThan(heatColor(40, 50)[1])
  })
  it('survives a zero threshold', () => {
    expect(heatColor(10, 0)[3]).toBe(0)
  })
  it('paints levels stored as 2 × score', () => {
    const px = paintHeat(new Uint8Array([40, 100, 255]), 50)
    expect(px.length).toBe(12)
    expect(px[3]).toBe(0) // score 20
    expect(px[7]).toBeGreaterThan(100) // score 50 = at the threshold
    expect(px[11]).toBe(190) // score 127.5
  })
})

describe('score axis and dot plot', () => {
  it('is linear to 100 and squeezes the rest into the tail', () => {
    expect(axisX(0, 300)).toBe(0)
    expect(axisX(50, 300)).toBe(50)
    expect(axisX(100, 300)).toBe(100)
    expect(axisX(200, 300)).toBe(115)
    expect(axisX(300, 300)).toBe(AXIS_END)
    expect(axisX(-5, 300)).toBe(0)
    expect(axisX(120, 100)).toBe(AXIS_END)
  })
  it('stacks dots per bin and per class', () => {
    const dots = dotPlot([1, 2, 3, 11, 2], [false, false, true, false, true], 5)
    expect(dots.map((d) => d.level)).toEqual([0, 1, 0, 0, 1])
    expect(dots[0]!.x).toBe(2.5)
    expect(dots[3]!.x).toBe(12.5)
  })
  it('keeps every dot on the axis', () => {
    const dots = dotPlot([250, -3, 400], [true, false, true], 5)
    expect(dots[0]!.x).toBeGreaterThan(100)
    expect(dots[2]!.x).toBe(AXIS_END - 2.5)
    expect(dots[1]!.x).toBe(2.5)
  })
})

describe('upsample', () => {
  it('keeps a constant map constant and has the right size', () => {
    const out = upsample(new Uint8Array(6).fill(77), 3, 2, 4)
    expect(out.length).toBe(3 * 4 * 2 * 4)
    expect(new Set(out)).toEqual(new Set([77]))
  })
  it('interpolates between cells and clamps at the edges', () => {
    const out = upsample(new Uint8Array([0, 80]), 2, 1, 4)
    expect([...out.subarray(0, 8)]).toEqual([0, 0, 10, 30, 50, 70, 80, 80])
    expect([...out.subarray(24)]).toEqual([0, 0, 10, 30, 50, 70, 80, 80])
  })
})

describe('initialIndex', () => {
  it('prefers the highest-scoring flagged defect', () => {
    expect(initialIndex([{ score: 95, defect: false }, { score: 90, defect: true }, { score: 70, defect: true }], 50)).toBe(1)
  })
  it('falls back to the first item', () => {
    expect(initialIndex([{ score: 10, defect: false }, { score: 5, defect: true }], 50)).toBe(0)
    expect(initialIndex([], 50)).toBe(0)
  })
})

describe('polysToPath', () => {
  it('closes each polygon and skips degenerate ones', () => {
    expect(polysToPath([[0, 0, 4, 0, 4, 4], [1, 1, 2, 2]])).toBe('M0 0L4 0L4 4Z')
  })
})
