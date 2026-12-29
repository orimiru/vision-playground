import { describe, expect, it } from 'vitest'
import {
  boxesByVolume,
  cellColor,
  classify,
  containerEdges,
  EMPTY_COLOR,
  errorPoints,
  fillResult,
  floorFill,
  formatPoints,
  occupiedVolume,
  OVER_COLOR,
  pickRect,
  pickRegion,
  pointInPolygon,
  polygonArea,
  projectPoint,
  rampColor,
  rectCorners,
  seenShare,
  volumeFill,
} from './fill'
import { sampleDataSchema } from './types'

/** 2 x 2 m floor at 0.1 m cells with one 1 x 1 x 1 m box in a corner — the case in tests/test_load_rate.py. */
function oneBox(): Uint16Array {
  const h = new Uint16Array(20 * 20)
  for (let j = 0; j < 10; j++) for (let i = 0; i < 10; i++) h[j * 20 + i] = 1000
  return h
}

describe('fill rate (same numbers as the Python tests)', () => {
  it('volume: one box is 1/8 of a 2 x 2 x 2 m container', () => {
    const h = oneBox()
    expect(occupiedVolume(h, 0.1, 2)).toBeCloseTo(1, 9)
    expect(volumeFill(h, 0.1, 2)).toBeCloseTo(0.125, 9)
  })

  it('nothing above the limit counts', () => {
    const h = oneBox()
    expect(volumeFill(h, 0.1, 0.5)).toBeCloseTo(0.25, 9)
    expect(volumeFill(new Uint16Array(400).fill(2600), 0.1, 2)).toBeCloseTo(1, 9)
  })

  it('floor area: the box stands on a quarter of the floor; the threshold is exclusive', () => {
    const h = oneBox()
    expect(floorFill(h, 0.05)).toBeCloseTo(0.25, 9)
    expect(floorFill(h, 1.0)).toBe(0)
    expect(floorFill(h, 0.999)).toBeCloseTo(0.25, 9)
  })

  it('reports used and free space in both modes', () => {
    const h = oneBox()
    const v = fillResult(h, 0.1, 'volume', 2, 0.05)
    expect(v.capacity).toBeCloseTo(8, 9)
    expect(v.used).toBeCloseTo(1, 9)
    expect(v.free).toBeCloseTo(7, 9)
    expect(v.fill).toBeCloseTo(0.125, 9)
    const f = fillResult(h, 0.1, 'floor', 2, 0.05)
    expect(f.capacity).toBeCloseTo(4, 9)
    expect(f.used).toBeCloseTo(1, 9)
    expect(f.free).toBeCloseTo(3, 9)
  })

  it('handles empty input', () => {
    expect(volumeFill(new Uint16Array(0), 0.1, 2)).toBe(0)
    expect(floorFill(new Uint16Array(0), 0.05)).toBe(0)
    expect(seenShare(new Uint8Array(0))).toBe(0)
  })

  it('error is in percentage points, signed', () => {
    expect(errorPoints(0.612, 0.6)).toBeCloseTo(1.2, 9)
    expect(formatPoints(1.24)).toBe('+1.2')
    expect(formatPoints(-0.36)).toBe('−0.4')
  })

  it('free space as reference boxes, by volume only', () => {
    expect(boxesByVolume(7, [0.6, 0.4, 0.4])).toBe(72) // 7 / 0.096 = 72.9
    expect(boxesByVolume(0.096, [0.6, 0.4, 0.4])).toBe(1)
    expect(boxesByVolume(0.05, [0.6, 0.4, 0.4])).toBe(0)
  })

  it('seen share counts measured cells', () => {
    expect(seenShare(Uint8Array.from([1, 1, 0, 1]))).toBe(0.75)
  })
})

describe('projection and picking', () => {
  // camera 3 m above the origin looking straight down, f = 500 px, principal point (320, 240):
  // x_cam = x, y_cam = -y, z_cam = 3 - z
  const P = [500, 0, -320, 960, 0, -500, -240, 720, 0, 0, -1, 3]

  it('projects container points to pixels', () => {
    expect(projectPoint(P, 0, 0, 0)).toEqual([320, 240])
    const p = projectPoint(P, 0.6, 0.3, 0)!
    expect(p[0]).toBeCloseTo(420, 9)
    expect(p[1]).toBeCloseTo(190, 9)
    // a point 1 m higher is closer to the camera, so it lands further from the centre
    expect(projectPoint(P, 0.6, 0.3, 1)![0]).toBeCloseTo(470, 9)
    expect(projectPoint(P, 0, 0, 3.5)).toBeNull()
  })

  it('gives the 12 edges of the load space', () => {
    const edges = containerEdges(P, 1, 1, 1)
    expect(edges).toHaveLength(12)
    expect(edges.filter((e) => e.kind === 'floor')).toHaveLength(4)
    expect(edges.filter((e) => e.kind === 'top')).toHaveLength(4)
    expect(containerEdges(P, 1, 1, 3.5).filter((e) => e.kind === 'top')).toHaveLength(0)
  })

  const square = [10, 10, 30, 10, 30, 30, 10, 30]
  const inner = [18, 18, 22, 18, 22, 22, 18, 22]

  it('point in polygon and area', () => {
    expect(pointInPolygon(square, 20, 20)).toBe(true)
    expect(pointInPolygon(square, 31, 20)).toBe(false)
    expect(polygonArea(square)).toBe(400)
    const lShape = [0, 0, 20, 0, 20, 10, 10, 10, 10, 20, 0, 20]
    expect(pointInPolygon(lShape, 15, 15)).toBe(false)
    expect(pointInPolygon(lShape, 5, 15)).toBe(true)
    expect(polygonArea(lShape)).toBe(300)
  })

  it('picks the smallest region under the tap', () => {
    expect(pickRegion([square, inner], 20, 20)).toBe(1)
    expect(pickRegion([square, inner], 12, 12)).toBe(0)
    expect(pickRegion([square, inner], 50, 50)).toBeNull()
  })

  it('rotated rectangles: corners and picking', () => {
    const r = { cx: 1, cy: 1, l: 2, w: 1, yaw: Math.PI / 2 }
    const c = rectCorners(r)
    expect(c[0]![0]).toBeCloseTo(1.5, 9)
    expect(c[0]![1]).toBeCloseTo(0, 9)
    expect(pickRect([r], 1.2, 1.9)).toBe(0) // inside along the rotated long side
    expect(pickRect([r], 1.9, 1.2)).toBeNull()
    expect(pickRect([{ cx: 1, cy: 1, l: 4, w: 4, yaw: 0 }, r], 1, 1)).toBe(1)
  })
})

describe('colours', () => {
  it('free floor, cargo and over-limit cargo are told apart', () => {
    expect(classify(0.02, 0.05, 1.5)).toBe('empty')
    expect(classify(0.05, 0.05, 1.5)).toBe('empty')
    expect(classify(0.8, 0.05, 1.5)).toBe('cargo')
    expect(classify(1.52, 0.05, 1.5)).toBe('cargo') // within measurement noise of the limit
    expect(classify(1.6, 0.05, 1.5)).toBe('over')
    expect(cellColor(0, 0.05, 1.5)).toEqual(EMPTY_COLOR)
    expect(cellColor(1.7, 0.05, 1.5)).toEqual(OVER_COLOR)
  })

  it('the ramp runs from light to dark and clamps', () => {
    const lum = (c: number[]) => 0.2126 * c[0]! + 0.7152 * c[1]! + 0.0722 * c[2]!
    const steps = [0, 0.25, 0.5, 0.75, 1].map((t) => lum(rampColor(t)))
    for (let i = 1; i < steps.length; i++) expect(steps[i]!).toBeLessThan(steps[i - 1]!)
    expect(rampColor(-1)).toEqual(rampColor(0))
    expect(rampColor(2)).toEqual(rampColor(1))
  })
})

describe('sample data schema', () => {
  const valid = {
    container: { kind: 'pallet', length: 1.1, width: 1.1, limit: 1.5, cell: 0.02 },
    grid: { nx: 55, ny: 55 },
    floorThreshold: 0.05,
    projection: new Array(12).fill(0),
    pixelHeight: { width: 320, height: 240, noData: 65535 },
    estimate: { volumeFill: 0.31, floorFill: 0.4, seenFraction: 0.95 },
    truth: { volumeFill: 0.3, floorFill: 0.4, boxVolume: 0.5, capacity: 1.8, boxCount: 1, boxes: [[0.5, 0.5, 0, 0.6, 0.4, 0, 0.3]] },
    segments: [{ id: 0, polygon: [0, 0, 1, 0, 1, 1], est: { cx: 0.5, cy: 0.5, l: 0.6, w: 0.4, yaw: 0, top: 0.3 } }],
    cameras: [{ name: 'A', role: 'overview', position: [0, 0, 3], references: 4, floorRmsMm: 12 }],
    sensor: { depthWidth: 640, depthHeight: 480, axialSigmaA: 0.0012, axialSigmaB: 0.0019, axialSigmaZ0: 0.4, edgeDropProbability: 0.5 },
    evaluation: { scenes: 60, meanAbsErrorPt: 1, maxAbsErrorPt: 3, biasPt: 1 },
  }

  it('accepts a well-formed payload and rejects a broken one', () => {
    expect(sampleDataSchema.safeParse(valid).success).toBe(true)
    expect(sampleDataSchema.safeParse({ ...valid, container: { ...valid.container, kind: 'ship' } }).success).toBe(false)
    expect(sampleDataSchema.safeParse({ ...valid, projection: [1, 2, 3] }).success).toBe(false)
    expect(sampleDataSchema.safeParse({ ...valid, truth: { ...valid.truth, boxes: [[1, 2, 3]] } }).success).toBe(false)
  })
})
