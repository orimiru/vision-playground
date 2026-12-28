import { describe, expect, it } from 'vitest'
import {
  applyHomography,
  backproject,
  distance,
  isPlanarEnough,
  pointInPolygon,
  polygon3dArea,
  polygonArea,
  polygonAreaSigned,
  polylineLength,
  robustDepth,
  scaleIntrinsics,
  type Vec2,
} from './geometry'

// Same numbers as tests/test_measure_anything.py — keep the two files in step.
const H = [0.5, 0.1, -100, -0.05, 0.6, -80, 0.0002, 0.0004, 1]
const QUAD: Vec2[] = [
  [100, 200],
  [500, 300],
  [450, 700],
  [120, 640],
]
const K = { fx: 500, fy: 500, cx: 320, cy: 240 }

describe('homography', () => {
  it('maps points and distances', () => {
    const m = QUAD.map(([x, y]) => applyHomography(H, x, y)!)
    expect(m[0]![0]).toBeCloseTo(-27.272727, 5)
    expect(m[0]![1]).toBeCloseTo(31.818182, 5)
    expect(m[1]![0]).toBeCloseTo(147.540984, 5)
    expect(m[1]![1]).toBeCloseTo(61.47541, 5)
    expect(distance(m[0]!, m[1]!)).toBeCloseTo(177.311547, 5)
    expect(polylineLength(m)).toBeCloseTo(471.257821, 5)
    expect(polygonArea(m)).toBeCloseTo(27404.938157, 4)
  })
  it('returns null at infinity', () => {
    expect(applyHomography([1, 0, 0, 0, 1, 0, 1, 0, -5], 5, 1)).toBeNull()
  })
})

describe('shoelace', () => {
  it('area and orientation', () => {
    const square: Vec2[] = [
      [0, 0],
      [4, 0],
      [4, 3],
      [0, 3],
    ]
    expect(polygonAreaSigned(square)).toBe(12)
    expect(polygonAreaSigned([...square].reverse())).toBe(-12)
    expect(polygonArea([...square].reverse())).toBe(12)
    expect(polygonArea([[0, 0], [4, 0], [4, 1], [1, 1], [1, 3], [0, 3]])).toBe(6)
    expect(polygonArea([[0, 0], [1, 1]])).toBe(0)
    expect(polylineLength([[0, 0], [3, 4], [3, 10]])).toBe(11)
    expect(polylineLength([[1, 1]])).toBe(0)
  })
})

describe('rgb-d', () => {
  it('back-projects pixels and measures 3-D distance', () => {
    const a = backproject(420, 240, 2.0, K)
    const b = backproject(320, 340, 1.5, K)
    expect(a).toEqual([0.4, 0, 2])
    expect(b[0]).toBeCloseTo(0)
    expect(b[1]).toBeCloseTo(0.3)
    expect(distance(a, b)).toBeCloseTo(0.70710678, 7)
  })
  it('scales intrinsics with the image', () => {
    const k = { fx: 535.4, fy: 539.2, cx: 320.6, cy: 248.1 } // TUM fr3 in the continuous convention
    const half = scaleIntrinsics(k, 0.5, 0.5)
    expect(half.fx).toBeCloseTo(267.7)
    expect(half.fy).toBeCloseTo(269.6)
    expect(half.cx).toBeCloseTo(160.3)
    expect(half.cy).toBeCloseTo(124.05)
    const p = backproject(100, 80, 1.2, half)
    const q = backproject(200, 160, 1.2, k)
    p.forEach((v, i) => expect(v).toBeCloseTo(q[i]!, 10))
  })
  it('takes a robust depth and refuses holes', () => {
    const w = 10
    const h = 8
    const d = new Uint16Array(w * h).fill(1000)
    for (let r = 0; r < 4; r++) for (let c = 0; c < 5; c++) d[r * w + c] = 0
    d[6 * w + 7] = 1300
    d[5 * w + 8] = 0
    expect(robustDepth(d, w, h, 7.5, 6.5)).toBe(1000)
    expect(robustDepth(d, w, h, 2.5, 1.5)).toBeNull()
    expect(robustDepth(d, w, h, 8.2, 5.9)).toBeNull()
    expect(robustDepth(d, w, h, 5.5, 2.5)).toBe(1000)
    expect(robustDepth(d, w, h, 5.5, 0.5)).toBeNull()
    expect(robustDepth(d, w, h, 9.5, 7.5)).toBeNull()
    expect(robustDepth(d, w, h, -0.1, 3)).toBeNull()
    expect(robustDepth(d, w, h, 10.0, 3)).toBeNull()
    expect(robustDepth(d, w, h, 3, 8.0)).toBeNull()
    expect(robustDepth(new Uint16Array([1000, 1010, 1020, 1030]), 2, 2, 0.5, 0.5, 1, 0.4)).toBe(1015)
  })
})

describe('polygons', () => {
  it('point in polygon', () => {
    const poly: Vec2[] = [
      [0, 0],
      [10, 0],
      [10, 10],
      [5, 4],
      [0, 10],
    ]
    expect(pointInPolygon([2, 2], poly)).toBe(true)
    expect(pointInPolygon([9, 8], poly)).toBe(true)
    expect(pointInPolygon([5, 8], poly)).toBe(false)
    expect(pointInPolygon([11, 5], poly)).toBe(false)
    expect(pointInPolygon([-1, -1], poly)).toBe(false)
  })
  it('3-D polygon area and planarity', () => {
    const tilted = polygon3dArea([[0, 0, 2], [1, 0, 2], [1, 1, 3], [0, 1, 3]])
    expect(tilted.area).toBeCloseTo(1.41421356, 7)
    expect(tilted.deviation).toBeCloseTo(0, 12)
    expect(isPlanarEnough(tilted.area, tilted.deviation)).toBe(true)
    const bent = polygon3dArea([[0, 0, 2], [1, 0, 2], [1, 1, 3.5], [0, 1, 3]])
    expect(bent.area).toBeCloseTo(1.62018517, 7)
    expect(bent.deviation).toBeCloseTo(0.07715167, 7)
    expect(isPlanarEnough(bent.area, bent.deviation)).toBe(false)
    const slightly = polygon3dArea([[0, 0, 2], [1, 0, 2], [1, 1, 3.05], [0, 1, 3]])
    expect(isPlanarEnough(slightly.area, slightly.deviation)).toBe(true)
    expect(polygon3dArea([[0, 0, 0], [1, 0, 0]])).toEqual({ area: 0, deviation: 0 })
  })
})
