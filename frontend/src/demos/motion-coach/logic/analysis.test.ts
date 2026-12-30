import { describe, expect, it } from 'vitest'
import { analyze, computeSeries, fillGaps, findReps, postureShares, repAt, repsDoneAt, runsAtOrAbove, SPECS, type Series } from './analysis'
import { makeTrack } from './track'

/** Piecewise-linear series through (frame, value) knots. */
function ramp(knots: Array<[number, number]>): number[] {
  const out: number[] = []
  for (let k = 0; k < knots.length - 1; k++) {
    const [f0, v0] = knots[k]!
    const [f1, v1] = knots[k + 1]!
    for (let f = f0; f < f1; f++) out.push(v0 + ((v1 - v0) * (f - f0)) / (f1 - f0))
  }
  out.push(knots[knots.length - 1]![1])
  return out
}

describe('fillGaps', () => {
  it('interpolates short gaps and leaves long or open-ended ones', () => {
    expect(fillGaps([10, null, null, 40], 3)).toEqual([10, 20, 30, 40])
    expect(fillGaps([10, null, null, 40], 1)).toEqual([10, null, null, 40])
    expect(fillGaps([null, 5, null], 3)).toEqual([null, 5, null])
  })
})

describe('findReps', () => {
  // knee-like: rest high (≥150), active low (≤110)
  const squat = (v: number[]) => findReps(v, 30, 110, 150)

  it('finds complete repetitions with start, peak and end', () => {
    const v = ramp([[0, 175], [30, 175], [60, 70], [90, 175], [120, 175], [150, 90], [180, 175], [200, 175]])
    const reps = squat(v)
    expect(reps).toHaveLength(2)
    expect(reps[0]!.peak).toBe(60)
    expect(reps[0]!.peakValue).toBe(70)
    expect(reps[0]!.startClipped).toBe(false)
    // start = last frame still on the rest side, end = first frame back on it
    expect(v[reps[0]!.start]!).toBeGreaterThan(150)
    expect(v[reps[0]!.start + 1]!).toBeLessThanOrEqual(150)
    expect(v[reps[0]!.end]!).toBeGreaterThan(150)
    expect(reps[0]!.activeFrom).toBeLessThan(60)
    expect(reps[0]!.activeTo).toBeGreaterThan(60)
    expect(reps[1]!.peakValue).toBe(90)
  })

  it('does not count a movement that never reaches the active line', () => {
    expect(squat(ramp([[0, 175], [30, 120], [60, 175]]))).toHaveLength(0)
  })

  it('needs the return past the exit line: hovering between the lines is still the same rep', () => {
    const v = ramp([[0, 175], [20, 80], [40, 130], [60, 80], [80, 175], [90, 175]])
    expect(squat(v)).toHaveLength(1)
  })

  it('counts a clip that starts mid-descent, marked as clipped', () => {
    const reps = squat(ramp([[0, 125], [20, 60], [50, 175], [60, 175]]))
    expect(reps).toHaveLength(1)
    expect(reps[0]!.start).toBe(0)
    expect(reps[0]!.startClipped).toBe(true)
  })

  it('ignores a movement already at the bottom when the clip starts, and one unfinished at the end', () => {
    expect(squat(ramp([[0, 70], [30, 175], [40, 175]]))).toHaveLength(0)
    expect(squat(ramp([[0, 175], [30, 70], [40, 80]]))).toHaveLength(0)
    // …but the next full one after an initial bottom is counted
    expect(squat(ramp([[0, 70], [30, 175], [60, 70], [90, 175], [95, 175]]))).toHaveLength(1)
  })

  it('rejects single-frame spikes and skips missing samples', () => {
    const spike = new Array<number | null>(60).fill(175)
    spike[30] = 60
    expect(squat(spike as number[])).toHaveLength(0)
    const v: Array<number | null> = ramp([[0, 175], [30, 70], [60, 175], [70, 175]])
    v[29] = null
    v[30] = null
    v[45] = null
    expect(findReps(v, 30, 110, 150)).toHaveLength(1)
    expect(findReps([null, null], 30, 110, 150)).toEqual([])
  })

  it('works when the active side is the larger value (arm raise) and rejects equal thresholds', () => {
    const reps = findReps(ramp([[0, 20], [30, 170], [60, 170], [90, 20], [100, 20]]), 30, 135, 115)
    expect(reps).toHaveLength(1)
    expect(reps[0]!.peakValue).toBe(170)
    expect(() => findReps([1, 2], 30, 100, 100)).toThrow()
  })
})

describe('postureShares', () => {
  it('splits time into upright / leaning / beyond the line and finds the longest run', () => {
    const lean = [...new Array<number>(30).fill(5), ...new Array<number>(30).fill(30), ...new Array<number>(60).fill(70)]
    const { posture, longestDeepSec } = postureShares(lean, 30, 60)
    expect(posture).toEqual({ upright: 0.25, leaning: 0.25, deep: 0.5 })
    expect(longestDeepSec).toBe(2)
    // moving the line changes the shares
    expect(postureShares(lean, 30, 25).posture).toEqual({ upright: 0.25, leaning: 0, deep: 0.75 })
  })
  it('ignores unknown frames, which also break a run', () => {
    const { posture, longestDeepSec } = postureShares([70, 70, null, 70, 5], 1, 60)
    expect(posture).toEqual({ upright: 0.25, leaning: 0, deep: 0.75 })
    expect(longestDeepSec).toBe(2)
    expect(postureShares([null], 30, 60).posture).toBeNull()
  })
})

function series(partial: Partial<Series> & { primary: Array<number | null> }): Series {
  const blank = new Array<number | null>(partial.primary.length).fill(null)
  return { fps: 30, left: blank, right: blank, knee: blank, lean: blank, elbow: blank, sideDiff: blank, ...partial }
}

describe('analyze', () => {
  it('lunge: depth against the target, tempo split, range of motion', () => {
    const knee = ramp([[0, 175], [30, 175], [60, 70], [75, 70], [105, 175], [120, 175], [150, 100], [180, 175], [190, 175]])
    const lean = knee.map(() => 20)
    const a = analyze(series({ primary: knee, knee, lean }), 'lunge', 90)
    expect(a.reps).toHaveLength(2)
    expect(a.reps.map((r) => r.ok)).toEqual([true, false])
    expect(a.reps[0]!.value).toBe(70)
    expect(a.reps[0]!.secondary).toBe(20)
    const r = a.reps[0]!
    expect(r.goSec + r.holdSec + r.backSec).toBeCloseTo(r.durationSec)
    expect(r.holdSec).toBeGreaterThan(0.5) // 15 frames flat at the bottom plus the way through the zone
    expect(a.min).toBe(70)
    expect(a.max).toBe(175)
    expect(a.meanDurationSec).toBeGreaterThan(1.5)
    // a looser target makes both count
    expect(analyze(series({ primary: knee, knee, lean }), 'lunge', 100).reps.every((x) => x.ok)).toBe(true)
  })

  it('press: left/right difference and elbow angle at the top', () => {
    const arm = ramp([[0, 20], [30, 172], [60, 172], [90, 20], [100, 20]])
    const a = analyze(series({ primary: arm, sideDiff: arm.map(() => 6), elbow: arm.map(() => 168) }), 'press', 160)
    expect(a.reps).toHaveLength(1)
    expect(a.reps[0]!.ok).toBe(true)
    expect(a.meanSideDiff).toBe(6)
    expect(a.meanElbowAtPeak).toBe(168)
    expect(analyze(series({ primary: arm }), 'press', 175).reps[0]!.ok).toBe(false)
  })

  it('lift: the row reports the forward bend the lift started from, and the knee there', () => {
    const lean = ramp([[0, 63], [10, 63], [40, 5], [120, 5], [150, 58], [160, 58]])
    const knee = lean.map((v) => 180 - v)
    const a = analyze(series({ primary: lean, lean, knee }), 'lift', 60)
    expect(a.reps).toHaveLength(1)
    expect(a.reps[0]!.value).toBe(63)
    expect(a.reps[0]!.valueFrame).toBeLessThanOrEqual(10)
    expect(a.reps[0]!.secondary).toBe(117)
    expect(a.reps[0]!.ok).toBe(false) // 63° is beyond a 60° line
    expect(analyze(series({ primary: lean, lean, knee }), 'lift', 70).reps[0]!.ok).toBe(true)
    expect(a.posture!.deep).toBeGreaterThan(0)
    expect(a.posture!.upright + a.posture!.leaning + a.posture!.deep).toBeCloseTo(1)
    expect(a.meanSideDiff).toBeNull()
  })

  it('reports nothing rather than inventing numbers for an empty series', () => {
    const a = analyze(series({ primary: [null, null, null] }), 'lunge', 90)
    expect(a.reps).toEqual([])
    expect(a.min).toBeNull()
    expect(a.meanDurationSec).toBeNull()
    expect(a.posture).toBeNull()
  })
})

describe('repsDoneAt / repAt', () => {
  const reps = findReps(ramp([[0, 175], [30, 70], [60, 175], [90, 70], [120, 175], [130, 175]]), 30, 110, 150)
  it('counts up as the playhead passes each repetition', () => {
    expect(reps).toHaveLength(2)
    expect(repsDoneAt(reps, 0)).toBe(0)
    expect(repsDoneAt(reps, reps[0]!.end)).toBe(1)
    expect(repsDoneAt(reps, 129)).toBe(2)
    expect(repAt(reps, 30)).toBe(0)
    expect(repAt(reps, 90)).toBe(1)
    expect(repAt(reps, 129)).toBe(-1)
  })
})

describe('computeSeries', () => {
  it('measures knee angle and trunk lean from keypoints, with left and right separate', () => {
    // one frame: upright trunk, left knee at a right angle, right leg straight
    const kp = new Array<number>(17 * 3).fill(0)
    const put = (k: number, x: number, y: number) => {
      kp[k * 3] = x * 8
      kp[k * 3 + 1] = y * 8
      kp[k * 3 + 2] = 900
    }
    put(5, 100, 100)
    put(6, 100, 100)
    put(11, 100, 200)
    put(12, 100, 200)
    put(13, 200, 200) // left knee forward
    put(15, 200, 300) // left ankle below it
    put(14, 100, 300)
    put(16, 100, 400)
    const track = makeTrack(Int16Array.from([...kp, ...kp]), { fps: 30, width: 640, height: 480, coordScale: 8, scoreScale: 1000 })
    const s = computeSeries(track, 'lunge')
    expect(s.left[0]).toBeCloseTo(90)
    expect(s.right[0]).toBeCloseTo(180)
    expect(s.primary[0]).toBeCloseTo(135)
    expect(s.sideDiff[0]).toBeCloseTo(90)
    expect(s.lean[0]).toBeCloseTo(0)
    expect(computeSeries(track, 'lift').primary[1]).toBeCloseTo(0)
  })
  it('has a spec for every exercise with distinct thresholds and the initial target inside its range', () => {
    for (const spec of Object.values(SPECS)) {
      expect(spec.enter).not.toBe(spec.exit)
      expect(spec.target.initial).toBeGreaterThanOrEqual(spec.target.min)
      expect(spec.target.initial).toBeLessThanOrEqual(spec.target.max)
    }
  })
})

describe('runsAtOrAbove', () => {
  it('returns each unbroken run, including one that reaches the end', () => {
    expect(runsAtOrAbove([70, 70, 10, null, 60, 80], 60)).toEqual([
      { start: 0, end: 1 },
      { start: 4, end: 5 },
    ])
    expect(runsAtOrAbove([1, 2], 60)).toEqual([])
  })
})
