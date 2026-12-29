import { describe, expect, it } from 'vitest'
import { advance, decodePoints, formatTime, frameAt, graspEndpoints, groupPoints, liftedAt, placedCount, projectPoint, samplePose, sizeLabel, stepIndexAt, stepStart } from './replay-logic'
import type { Detection, Grasp, Step } from './types'

const steps: Step[] = [
  { step: 'see', object: null, t0: 0, t1: 0.6 },
  { step: 'locate', object: null, t0: 0.6, t1: 1.2 },
  { step: 'grasp', object: 3, t0: 1.2, t1: 3 },
  { step: 'move', object: 3, t0: 3, t1: 5 },
  { step: 'place', object: 3, t0: 5, t1: 7 },
  { step: 'grasp', object: 1, t0: 7, t1: 9 },
  { step: 'move', object: 1, t0: 9, t1: 11 },
  { step: 'place', object: 1, t0: 11, t1: 13 },
  { step: 'done', object: null, t0: 13, t1: 15 },
]

describe('frameAt', () => {
  const times = [0, 0.1, 0.2, 0.4]
  it('finds the surrounding frames and blend factor', () => {
    expect(frameAt(times, 0.15)).toEqual({ i0: 1, i1: 2, f: expect.closeTo(0.5, 6) })
    expect(frameAt(times, 0.25)).toEqual({ i0: 2, i1: 3, f: expect.closeTo(0.25, 6) })
    expect(frameAt(times, 0.1)).toEqual({ i0: 1, i1: 2, f: 0 })
  })
  it('clamps outside the recording', () => {
    expect(frameAt(times, -1)).toEqual({ i0: 0, i1: 0, f: 0 })
    expect(frameAt(times, 9)).toEqual({ i0: 3, i1: 3, f: 0 })
    expect(frameAt([], 1)).toEqual({ i0: 0, i1: 0, f: 0 })
  })
})

describe('samplePose', () => {
  const s = Math.SQRT1_2
  // 2 frames × 2 bodies; body 1 moves 1 m in x and turns 90° about z
  const poses = new Float32Array([0, 0, 0, 0, 0, 0, 1, /**/ 0, 0, 0, 0, 0, 0, 1, /**/ 0, 0, 0, 0, 0, 0, 1, /**/ 1, 0, 0, 0, 0, s, s])
  it('interpolates position linearly and keeps the quaternion unit length', () => {
    const out = new Float32Array(7)
    samplePose(poses, 2, 0, 1, 0.5, 1, out)
    expect(out[0]).toBeCloseTo(0.5)
    expect(Math.hypot(out[3]!, out[4]!, out[5]!, out[6]!)).toBeCloseTo(1, 6)
    expect(2 * Math.atan2(out[5]!, out[6]!)).toBeCloseTo(Math.PI / 4, 5) // halfway = 45°
  })
  it('returns the frame itself at f = 0 and takes the short way for q and −q', () => {
    const out = new Float32Array(7)
    samplePose(poses, 2, 1, 1, 0, 1, out)
    expect(Array.from(out)).toEqual([1, 0, 0, 0, 0, expect.closeTo(s, 6), expect.closeTo(s, 6)])
    const flipped = new Float32Array([0, 0, 0, 0, 0, 0, 1, /**/ 0, 0, 0, 0, 0, 0, -1])
    samplePose(flipped, 1, 0, 1, 0.5, 0, out)
    expect(Math.abs(out[6]!)).toBeCloseTo(1, 6) // not the zero quaternion
  })
})

describe('timeline steps', () => {
  it('finds the step at a time', () => {
    expect(stepIndexAt(steps, 0)).toBe(0)
    expect(stepIndexAt(steps, 4)).toBe(3)
    expect(stepIndexAt(steps, 99)).toBe(steps.length - 1)
  })
  it('jumps to a step inside the current object cycle', () => {
    expect(stepStart(steps, 'place', 8)).toBe(11) // object 1 is being handled
    expect(stepStart(steps, 'grasp', 12)).toBe(7) // back to the start of the same cycle
    expect(stepStart(steps, 'grasp', 0.3)).toBe(1.2) // before any cycle: the next one
    expect(stepStart(steps, 'see', 8)).toBe(0)
    expect(stepStart(steps, 'move', 14)).toBe(3) // after the last cycle: the first one
  })
  it('knows which objects have been lifted away', () => {
    expect(liftedAt(steps, 2.9)).toEqual([])
    expect(liftedAt(steps, 3)).toEqual([3])
    expect(liftedAt(steps, 12)).toEqual([3, 1])
  })
  it('groups point indices by label', () => {
    const groups = groupPoints(new Uint8Array([0, 2, 0, 1, 2, 2]), 2)
    expect(groups.map((g) => Array.from(g))).toEqual([[0, 2], [3], [1, 4, 5]])
  })
  it('counts released objects', () => {
    expect(placedCount(steps, 6.9)).toBe(0)
    expect(placedCount(steps, 7)).toBe(1)
    expect(placedCount(steps, 15)).toBe(2)
  })
})

describe('camera projection', () => {
  const k = [
    [900, 0, 320],
    [0, 900, 240],
    [0, 0, 1],
  ]
  // camera 1 m above the origin looking straight down: x right = world +y, y down = world +x
  const cam = [
    [0, 1, 0, 0],
    [1, 0, 0, 0],
    [0, 0, -1, 1],
    [0, 0, 0, 1],
  ]
  it('puts the point under the camera at the principal point', () => {
    expect(projectPoint(k, cam, [0, 0, 0])).toEqual([320, 240])
  })
  it('scales with depth and follows the axes', () => {
    const [u, v] = projectPoint(k, cam, [0.1, 0.05, 0])
    expect(u).toBeCloseTo(320 + 900 * 0.05)
    expect(v).toBeCloseTo(240 + 900 * 0.1)
    expect(projectPoint(k, cam, [0, 0.05, 0.5])[0]).toBeCloseTo(320 + 900 * 0.1) // half the distance → twice the offset
  })
})

describe('small helpers', () => {
  const det = { center: [0.5, 0, 0.025], size: [0.05, 0.05, 0.05] } as Detection
  const grasp: Grasp = { position: [0.5, 0, 0.015], yaw: Math.PI / 2, opening: 0.05, feasible: true }
  it('places the fingertips either side of the object at its top', () => {
    const [a, b] = graspEndpoints(grasp, det, 0.01)
    expect(a[1]).toBeCloseTo(-0.035)
    expect(b[1]).toBeCloseTo(0.035)
    expect(a[0]).toBeCloseTo(0.5)
    expect(a[2]).toBeCloseTo(0.05)
  })
  it('decodes points, formats sizes and times', () => {
    expect(Array.from(decodePoints(new Int16Array([20000, -10000, 0]), 5e-5))).toEqual([expect.closeTo(1, 6), expect.closeTo(-0.5, 6), 0])
    expect(sizeLabel([0.0504, 0.0496, 0.05])).toBe('50 × 50 × 50')
    expect(formatTime(0)).toBe('0:00.0')
    expect(formatTime(75.26)).toBe('1:15.3')
  })
  it('advances the clock and stops at the end', () => {
    expect(advance(1, 0.016, 2, 10)).toEqual({ t: expect.closeTo(1.032, 6), ended: false })
    expect(advance(9.99, 0.1, 1, 10)).toEqual({ t: 10, ended: true })
    expect(advance(1, 30, 1, 10).t).toBeCloseTo(1.25) // a long pause is capped
  })
})
