import { describe, expect, it } from 'vitest'
import {
  advanceTour,
  clampLook,
  clampOrbit,
  decodeSplats,
  dragLook,
  LOOK_LIMITS,
  makeSortScratch,
  nearestPhoto,
  NO_LOOK,
  orbitPosition,
  overviewRadius,
  pathMap,
  poseOnPath,
  rotate,
  slerp,
  sortBackToFront,
  walkCamera,
  type PathCamera,
  type Quat,
  type SplatMeta,
} from './splat-logic'

const meta: SplatMeta = { count: 2, boundsMin: [-1, 0, -2], boundsMax: [1, 2, 2], logScaleMin: Math.log(0.01), logScaleMax: Math.log(1) }
const IDENTITY: Quat = [0, 0, 0, 1]
const yawQuat = (deg: number): Quat => [0, Math.sin((deg * Math.PI) / 360), 0, Math.cos((deg * Math.PI) / 360)]

describe('decodeSplats', () => {
  it('maps quantised positions onto the bounds and builds an axis-aligned covariance', () => {
    const positions = new Uint16Array([0, 0, 0, 65535, 65535, 65535])
    const scales = new Uint8Array([255, 0, 0, 0, 0, 0]) // first: 1 m along x, 1 cm along y and z
    const rotations = new Uint8Array([255, 128, 128, 128, 255, 128, 128, 128]) // ≈ identity (w, x, y, z)
    const colors = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 128])
    const s = decodeSplats(positions, scales, rotations, colors, meta)
    expect(Array.from(s.centers)).toEqual([-1, 0, -2, 1, 2, 2])
    expect(s.covariances[0]).toBeCloseTo(1, 3) // xx
    expect(s.covariances[3]).toBeLessThan(3e-4) // yy (1 cm)², plus the 8-bit rotation's rounding
    expect(s.covariances[5]).toBeLessThan(3e-4) // zz
    expect(Math.abs(s.covariances[1]!)).toBeLessThan(0.01) // xy
    expect(s.colors[7]).toBe(128)
  })

  it('rotates the covariance with the quaternion (90° about z swaps x and y extents)', () => {
    const h = Math.SQRT1_2
    const q = (v: number) => Math.round(v * 127.5 + 127.5)
    const s = decodeSplats(new Uint16Array(3), new Uint8Array([255, 0, 0]), new Uint8Array([q(h), q(0), q(0), q(h)]), new Uint8Array(4), { ...meta, count: 1 })
    expect(s.covariances[0]).toBeLessThan(0.001) // xx is now the small one
    expect(s.covariances[3]).toBeCloseTo(1, 2) // yy carries the 1 m extent
  })

  it('rejects arrays that do not match the count', () => {
    expect(() => decodeSplats(new Uint16Array(3), new Uint8Array(6), new Uint8Array(8), new Uint8Array(8), meta)).toThrow(/count 2/)
  })
})

describe('sortBackToFront', () => {
  it('orders farthest first along the viewing direction and is a permutation', () => {
    const centers = new Float32Array([0, 0, -1, 0, 0, -5, 0, 0, -3, 0, 0, 2])
    const order = sortBackToFront(centers, 4, [0, 0, -1], new Float32Array(4), makeSortScratch(4))
    expect(Array.from(order)).toEqual([1, 2, 0, 3]) // depth 5, 3, 1, −2 (behind)
    const reversed = sortBackToFront(centers, 4, [0, 0, 1], new Float32Array(4), makeSortScratch(4))
    expect(Array.from(reversed)).toEqual([3, 0, 2, 1])
  })

  it('handles all Gaussians at the same depth', () => {
    const order = sortBackToFront(new Float32Array(9), 3, [0, 0, -1], new Float32Array(3), makeSortScratch(3))
    expect(Array.from(order).sort()).toEqual([0, 1, 2])
  })

  it('sorts a larger random set correctly', () => {
    const n = 5000
    const centers = Float32Array.from({ length: n * 3 }, (_, i) => Math.sin(i * 12.9898) * 4)
    const order = sortBackToFront(centers, n, [0.6, 0, -0.8], new Float32Array(n), makeSortScratch(n))
    const depth = (i: number) => centers[i * 3]! * 0.6 - centers[i * 3 + 2]! * 0.8
    for (let k = 1; k < n; k++) expect(depth(order[k - 1]!)).toBeGreaterThanOrEqual(depth(order[k]!) - 1e-3)
    expect(new Set(order).size).toBe(n)
  })
})

describe('camera path', () => {
  const cams: PathCamera[] = [
    { p: [0, 1, 0], q: IDENTITY },
    { p: [1, 1, 0], q: yawQuat(90) },
    { p: [2, 1, 0], q: yawQuat(90) },
  ]

  it('passes exactly through the photo positions', () => {
    expect(poseOnPath(cams, 1).p).toEqual([1, 1, 0])
    expect(poseOnPath(cams, 1).q[1]).toBeCloseTo(Math.SQRT1_2)
    expect(poseOnPath(cams, 2).p).toEqual([2, 1, 0])
  })

  it('interpolates between photos and clamps outside the range', () => {
    const mid = poseOnPath(cams, 0.5)
    expect(mid.p[0]).toBeGreaterThan(0.3)
    expect(mid.p[0]).toBeLessThan(0.7)
    expect(mid.q[1]).toBeCloseTo(Math.sin(Math.PI / 8)) // 45° of yaw
    expect(poseOnPath(cams, -3).p).toEqual([0, 1, 0])
    expect(poseOnPath(cams, 99).p).toEqual([2, 1, 0])
  })

  it('slerp takes the short way round and keeps unit length', () => {
    const q = slerp(IDENTITY, [0, 0, 0, -1], 0.5)
    expect(Math.hypot(...q)).toBeCloseTo(1)
    expect(Math.abs(q[3])).toBeCloseTo(1)
  })

  it('advanceTour stops at the last photo', () => {
    expect(advanceTour(0, 0.5, 10, 4)).toEqual({ s: 2, done: false })
    expect(advanceTour(8.9, 0.5, 10, 4)).toEqual({ s: 9, done: true })
  })

  it('nearestPhoto reports the closest strip photo and whether the view is exactly there', () => {
    expect(nearestPhoto([0, 20, 40], 21)).toEqual({ slot: 1, exact: false })
    expect(nearestPhoto([0, 20, 40], 40)).toEqual({ slot: 2, exact: true })
  })

  it('pathMap fits the route into the box, x right and z down', () => {
    const map = pathMap(cams, 100, 10)
    const [x0, y0] = map.at(0)
    const [x2, y2] = map.at(2)
    expect(x0).toBeCloseTo(10)
    expect(x2).toBeCloseTo(90)
    expect(y0).toBeCloseTo(50)
    expect(y2).toBeCloseTo(50)
    expect(map.points.split(' ')).toHaveLength(3)
  })
})

describe('looking around', () => {
  const base: PathCamera = { p: [0, 1.5, 0], q: IDENTITY }

  it('no look-around leaves the photo pose untouched', () => {
    expect(walkCamera(base, NO_LOOK)).toEqual({ p: [0, 1.5, 0], q: IDENTITY })
  })

  it('stepping back moves against the viewing direction (a three.js camera looks down −z)', () => {
    const c = walkCamera(base, { yaw: 0, pitch: 0, back: 0.5 })
    expect(c.p[2]).toBeCloseTo(0.5)
    const forward = rotate(c.q, [0, 0, -1])
    expect(forward[2]).toBeCloseTo(-1)
  })

  it('positive yaw turns left, positive pitch looks up', () => {
    const left = rotate(walkCamera(base, { yaw: Math.PI / 4, pitch: 0, back: 0 }).q, [0, 0, -1])
    expect(left[0]).toBeLessThan(-0.5)
    const up = rotate(walkCamera(base, { yaw: 0, pitch: Math.PI / 6, back: 0 }).q, [0, 0, -1])
    expect(up[1]).toBeCloseTo(0.5)
  })

  it('dragging right turns the view left (the scene follows the finger) and is clamped', () => {
    const look = dragLook(NO_LOOK, 50, 0, 300, 48)
    expect(look.yaw).toBeGreaterThan(0)
    expect(dragLook(NO_LOOK, 1e6, 1e6, 300, 48)).toEqual({ yaw: LOOK_LIMITS.yaw, pitch: LOOK_LIMITS.pitch, back: 0 })
    expect(clampLook({ yaw: 0, pitch: 0, back: 9 }).back).toBe(LOOK_LIMITS.backMax)
    expect(clampLook({ yaw: 0, pitch: 0, back: -9 }).back).toBe(LOOK_LIMITS.backMin)
  })
})

describe('overview orbit', () => {
  it('keeps the camera above the floor and within the radius range', () => {
    const o = clampOrbit({ azimuth: 1, elevation: -1, radius: 100 }, 1, 6)
    expect(o.elevation).toBeGreaterThan(0.2)
    expect(o.radius).toBe(6)
    expect(orbitPosition([0, 1, 0], o)[1]).toBeGreaterThan(1)
  })

  it('orbitPosition is at the given distance from the target', () => {
    const p = orbitPosition([1, 1, 1], { azimuth: 0.7, elevation: 0.5, radius: 3 })
    expect(Math.hypot(p[0] - 1, p[1] - 1, p[2] - 1)).toBeCloseTo(3)
  })

  it('a larger scene needs a larger distance', () => {
    expect(overviewRadius(6, 5, 2, 48, 4 / 3)).toBeGreaterThan(overviewRadius(3, 2.5, 1, 48, 4 / 3))
  })
})
