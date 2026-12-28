import { describe, expect, it } from 'vitest'
import { luminance, parseHex, seededRandom } from './backgrounds'
import {
  actualFormat,
  apply,
  ASPECT_IDS,
  ASPECTS,
  blurRadius,
  boxBlur,
  castShadowMatrix,
  clampPlacement,
  contactPoints,
  DEFAULT_PLACEMENT,
  dragPlacement,
  EXPORT_LONG_SIDE,
  exportFilename,
  fitBox,
  groundContact,
  hitTest,
  invert,
  multiply,
  pinchPlacement,
  pointInPolygon,
  previewSize,
  productMatrix,
  productScale,
  shadowBufferScale,
  shadowOffset,
  SIZE_MAX,
  SIZE_MIN,
  sizeForAspect,
  type Mat,
} from './compose'
import { sampleDataSchema } from './types'

const CUT = { width: 400, height: 800 }
const CANVAS = { width: 1000, height: 1000 }
const SQUARE: Array<[number, number]> = [
  [0, 0],
  [1, 0],
  [1, 1],
  [0, 1],
]

describe('layout for each aspect ratio', () => {
  it('export size keeps the long side and the ratio', () => {
    expect(sizeForAspect(ASPECTS['1:1'], EXPORT_LONG_SIDE)).toEqual({ width: 1600, height: 1600 })
    expect(sizeForAspect(ASPECTS['4:5'], EXPORT_LONG_SIDE)).toEqual({ width: 1280, height: 1600 })
    expect(sizeForAspect(ASPECTS['3:4'], EXPORT_LONG_SIDE)).toEqual({ width: 1200, height: 1600 })
    expect(sizeForAspect(ASPECTS['16:9'], EXPORT_LONG_SIDE)).toEqual({ width: 1600, height: 900 })
    for (const id of ASPECT_IDS) {
      const s = sizeForAspect(ASPECTS[id], EXPORT_LONG_SIDE)
      expect(Math.max(s.width, s.height)).toBe(EXPORT_LONG_SIDE)
      expect(s.width / s.height).toBeCloseTo(ASPECTS[id], 2)
    }
  })
  it('the stage fits the column width and the height cap', () => {
    expect(fitBox(1, 358, 523)).toEqual({ width: 358, height: 358 }) // phone, square: width-limited
    const tall = fitBox(3 / 4, 358, 400) // phone, portrait: height-limited
    expect(tall.height).toBeCloseTo(400)
    expect(tall.width).toBeCloseTo(300)
    const wide = fitBox(16 / 9, 900, 558)
    expect(wide.width).toBe(900)
    expect(wide.height).toBeCloseTo(506.25)
  })
  it('the preview backing store follows the device pixel ratio up to a cap', () => {
    expect(previewSize({ width: 358, height: 358 }, 3)).toEqual({ width: 716, height: 716 }) // dpr capped at 2
    expect(previewSize({ width: 900, height: 506 }, 2)).toEqual({ width: 1400, height: 787 }) // long side capped
    expect(previewSize({ width: 300, height: 400 }, 1)).toEqual({ width: 300, height: 400 })
    expect(previewSize({ width: 0, height: 0 }, 2)).toEqual({ width: 1, height: 1 })
  })
})

describe('transform maths', () => {
  it('the long side of the product is `size` × the canvas short side', () => {
    expect(productScale({ ...DEFAULT_PLACEMENT, size: 0.5 }, CUT, CANVAS)).toBeCloseTo(500 / 800)
    expect(productScale({ ...DEFAULT_PLACEMENT, size: 0.5 }, CUT, { width: 1600, height: 900 })).toBeCloseTo(450 / 800)
  })
  it('maps the cut-out centre to the placement centre for any rotation', () => {
    for (const rotation of [0, 30, 90, -135]) {
      const m = productMatrix({ x: 0.3, y: 0.7, size: 0.5, rotation }, CUT, CANVAS)
      const c = apply(m, 200, 400)
      expect(c.x).toBeCloseTo(300)
      expect(c.y).toBeCloseTo(700)
    }
  })
  it('without rotation corners land on an axis-aligned box', () => {
    const m = productMatrix({ x: 0.5, y: 0.5, size: 0.8, rotation: 0 }, CUT, CANVAS)
    expect(apply(m, 0, 0)).toEqual({ x: 300, y: 100 })
    expect(apply(m, 400, 800)).toEqual({ x: 700, y: 900 })
  })
  it('rotation is clockwise on screen: 90° sends the top edge to the right', () => {
    const m = productMatrix({ x: 0.5, y: 0.5, size: 0.8, rotation: 90 }, CUT, CANVAS)
    const top = apply(m, 200, 0)
    expect(top.x).toBeCloseTo(900)
    expect(top.y).toBeCloseTo(500)
  })
  it('invert and multiply are consistent', () => {
    const m = productMatrix({ x: 0.4, y: 0.6, size: 0.7, rotation: 25 }, CUT, CANVAS)
    const id = multiply(invert(m), m)
    ;[1, 0, 0, 1, 0, 0].forEach((v, i) => expect(id[i]).toBeCloseTo(v))
    const p = apply(invert(m), ...Object.values(apply(m, 123, 456)) as [number, number])
    expect(p.x).toBeCloseTo(123)
    expect(p.y).toBeCloseTo(456)
    const n: Mat = [2, 0, 0, 2, 10, 20]
    const q = apply(multiply(n, m), 5, 6)
    const r = apply(m, 5, 6)
    expect(q.x).toBeCloseTo(2 * r.x + 10)
    expect(q.y).toBeCloseTo(2 * r.y + 20)
    expect(() => invert([0, 0, 0, 0, 1, 1])).toThrow()
  })
  it('drag moves by canvas pixels and pinch scales, both clamped', () => {
    const p = dragPlacement(DEFAULT_PLACEMENT, 100, -50, CANVAS)
    expect(p.x).toBeCloseTo(DEFAULT_PLACEMENT.x + 0.1)
    expect(p.y).toBeCloseTo(DEFAULT_PLACEMENT.y - 0.05)
    expect(dragPlacement(DEFAULT_PLACEMENT, 99999, 0, CANVAS).x).toBe(1.1)
    expect(pinchPlacement(DEFAULT_PLACEMENT, 0.5, 100, 150).size).toBeCloseTo(0.75)
    expect(pinchPlacement(DEFAULT_PLACEMENT, 0.5, 100, 1).size).toBe(SIZE_MIN)
    expect(pinchPlacement(DEFAULT_PLACEMENT, 0.5, 100, 9999).size).toBe(SIZE_MAX)
    expect(pinchPlacement(DEFAULT_PLACEMENT, 0.5, 0, 50)).toBe(DEFAULT_PLACEMENT)
    expect(clampPlacement({ x: -5, y: 5, size: 9, rotation: 999 })).toEqual({ x: -0.1, y: 1.1, size: SIZE_MAX, rotation: 180 })
  })
})

describe('hit-testing the product for drag', () => {
  const m = productMatrix({ x: 0.5, y: 0.5, size: 0.8, rotation: 0 }, CUT, CANVAS) // box 300..700 × 100..900
  const diamond: Array<[number, number]> = [
    [0.5, 0],
    [1, 0.5],
    [0.5, 1],
    [0, 0.5],
  ]
  it('uses the hull, not the bounding box', () => {
    expect(hitTest(m, diamond, CUT, 500, 500)).toBe(true)
    expect(hitTest(m, diamond, CUT, 310, 110)).toBe(false) // inside the bbox corner, outside the hull
    expect(hitTest(m, SQUARE, CUT, 310, 110)).toBe(true)
    expect(hitTest(m, SQUARE, CUT, 290, 500)).toBe(false)
  })
  it('accepts near misses within the slop', () => {
    expect(hitTest(m, SQUARE, CUT, 290, 500, 12)).toBe(true)
    expect(hitTest(m, SQUARE, CUT, 280, 500, 12)).toBe(false)
  })
  it('follows the rotation', () => {
    const r = productMatrix({ x: 0.5, y: 0.5, size: 0.8, rotation: 90 }, CUT, CANVAS) // now 100..900 × 300..700
    expect(hitTest(r, SQUARE, CUT, 150, 500)).toBe(true)
    expect(hitTest(r, SQUARE, CUT, 500, 150)).toBe(false)
  })
  it('falls back to the cut-out rectangle without a hull', () => {
    expect(hitTest(m, [], CUT, 500, 500)).toBe(true)
    expect(hitTest(m, [], CUT, 100, 500)).toBe(false)
  })
  it('pointInPolygon handles concave shapes', () => {
    const L = [
      { x: 0, y: 0 },
      { x: 2, y: 0 },
      { x: 2, y: 1 },
      { x: 1, y: 1 },
      { x: 1, y: 2 },
      { x: 0, y: 2 },
    ]
    expect(pointInPolygon(0.5, 1.5, L)).toBe(true)
    expect(pointInPolygon(1.5, 1.5, L)).toBe(false)
  })
})

describe('shadow', () => {
  it('offset follows the angle: 0 = right, 90 = down (towards the viewer)', () => {
    const right = shadowOffset(0, 100, 0.5)
    expect(right.x).toBeCloseTo(50)
    expect(right.y).toBeCloseTo(0)
    const down = shadowOffset(90, 100, 0.5)
    expect(down.x).toBeCloseTo(0)
    expect(down.y).toBeCloseTo(50)
    const upLeft = shadowOffset(225, 100, 1)
    expect(upLeft.x).toBeCloseTo(-70.71, 1)
    expect(upLeft.y).toBeCloseTo(-70.71, 1)
  })
  it('the cast matrix keeps the foot in place and moves the top by the offset', () => {
    const groundY = 800
    for (const angle of [30, 140, 250, 322]) {
      const s = castShadowMatrix(groundY, angle, 0.6)
      const foot = apply(s, 420, groundY)
      expect(foot.x).toBeCloseTo(420)
      expect(foot.y).toBeCloseTo(groundY)
      const top = apply(s, 420, groundY - 300)
      const o = shadowOffset(angle, 300, 0.6)
      expect(top.x).toBeCloseTo(420 + o.x)
      expect(top.y).toBeCloseTo(groundY + o.y)
    }
  })
  it('never collapses to a line when the light is exactly sideways', () => {
    const s = castShadowMatrix(500, 0, 0.6)
    expect(Math.abs(apply(s, 0, 400).y - 500)).toBeGreaterThan(3)
    expect(() => invert(s)).not.toThrow()
  })
  it('finds the ground line and footprint from the contact line', () => {
    // a table: two legs touch the ground, the top is higher
    const contact = [null, 1, 0.6, 0.6, 1, null]
    const pts = contactPoints(contact)
    expect(pts).toHaveLength(8)
    const m = productMatrix({ x: 0.5, y: 0.5, size: 0.6, rotation: 0 }, { width: 600, height: 600 }, CANVAS) // box 200..800
    const g = groundContact(m, [...pts, ...SQUARE.slice(0, 2)], { width: 600, height: 600 })
    expect(g.y).toBeCloseTo(800)
    expect(g.left).toBeCloseTo(300) // left edge of band 1
    expect(g.right).toBeCloseTo(700) // right edge of band 4
  })
  it('after a rotation the lowest outline point becomes the ground', () => {
    const m = productMatrix({ x: 0.5, y: 0.5, size: 0.8, rotation: 180 }, CUT, CANVAS)
    const g = groundContact(m, SQUARE, CUT)
    expect(g.y).toBeCloseTo(900)
    expect(g.left).toBeCloseTo(300)
    expect(g.right).toBeCloseTo(700)
    const tilted = groundContact(productMatrix({ x: 0.5, y: 0.5, size: 0.8, rotation: 45 }, CUT, CANVAS), SQUARE, CUT)
    expect(tilted.right - tilted.left).toBeLessThan(1) // resting on one corner
  })
  it('blur radius scales with the output so preview and export match', () => {
    const a = blurRadius(0.5, { width: 400, height: 400 })
    const b = blurRadius(0.5, { width: 1600, height: 1600 })
    expect(b / a).toBeCloseTo(4)
    expect(blurRadius(0, CANVAS)).toBeGreaterThan(0)
    expect(blurRadius(1, CANVAS)).toBeGreaterThan(blurRadius(0.2, CANVAS))
  })
  it('the shadow buffer is small but never coarser than the blur allows', () => {
    const big = { width: 1600, height: 1600 }
    const soft = shadowBufferScale(big, 60)
    expect(soft * 1600).toBeCloseTo(360)
    const sharp = shadowBufferScale(big, 4)
    expect(sharp).toBeGreaterThan(soft)
    expect(sharp * 1600).toBeLessThanOrEqual(720)
    expect(shadowBufferScale({ width: 200, height: 200 }, 10)).toBe(1)
  })
})

describe('boxBlur', () => {
  it('spreads an impulse symmetrically and keeps its mass', () => {
    const w = 31
    const d = new Float32Array(w * w)
    d[15 * w + 15] = 255
    boxBlur(d, w, w, 2, 3)
    const sum = d.reduce((a, b) => a + b, 0)
    expect(sum).toBeCloseTo(255, 2)
    expect(d[15 * w + 15]).toBeLessThan(40)
    expect(d[15 * w + 13]).toBeCloseTo(d[15 * w + 17]!, 4)
    expect(d[13 * w + 15]).toBeCloseTo(d[15 * w + 13]!, 4)
    expect(d[15 * w + 15]).toBeGreaterThan(d[15 * w + 18]!)
    expect(d[0]).toBe(0) // support of 3 passes of radius 2 is ±6
  })
  it('leaves a constant interior constant and fades towards the border', () => {
    const w = 40
    const d = new Float32Array(w * w).fill(100)
    boxBlur(d, w, w, 3, 3)
    expect(d[20 * w + 20]).toBeCloseTo(100, 3)
    expect(d[0]).toBeLessThan(100)
  })
  it('is a no-op below one pixel', () => {
    const d = new Float32Array([1, 2, 3, 4])
    expect(Array.from(boxBlur(d, 2, 2, 0.3))).toEqual([1, 2, 3, 4])
  })
})

describe('export', () => {
  it('names the file after what the browser produced', () => {
    expect(actualFormat('webp', 'image/webp')).toBe('webp')
    expect(actualFormat('webp', 'image/png')).toBe('png') // Safari without a WebP encoder
    expect(actualFormat('png', 'image/png')).toBe('png')
    expect(exportFilename('mug', '4:5', 'png')).toBe('orimiru-product-studio-mug-4x5.png')
    expect(exportFilename('mug', '16:9', 'webp')).toBe('orimiru-product-studio-mug-16x9.webp')
  })
})

describe('backgrounds', () => {
  it('parses hex colours and rejects anything else', () => {
    expect(parseHex('#fff')).toEqual([255, 255, 255])
    expect(parseHex('#1A2b3C')).toEqual([26, 43, 60])
    expect(parseHex('red')).toBeNull()
    expect(parseHex('#12345')).toBeNull()
  })
  it('luminance orders dark and light', () => {
    expect(luminance([0, 0, 0])).toBe(0)
    expect(luminance([255, 255, 255])).toBeCloseTo(1)
    expect(luminance([40, 40, 40])).toBeLessThan(0.2)
  })
  it('noise is deterministic', () => {
    const a = seededRandom(7)
    const b = seededRandom(7)
    const xs = Array.from({ length: 5 }, () => a())
    expect(Array.from({ length: 5 }, () => b())).toEqual(xs)
    expect(xs.every((v) => v >= 0 && v < 1)).toBe(true)
    expect(new Set(xs).size).toBe(5)
  })
})

describe('manifest.data schema', () => {
  const ok = { cutout: { width: 400, height: 800 }, bbox: [10, 20, 200, 400], contact: [null, 1, 0.9], footprint: [0.3, 0.6], hull: [[0, 0], [1, 0], [1, 1]] }
  it('accepts pipeline output (extra keys are ignored)', () => {
    expect(sampleDataSchema.parse({ ...ok, worker: { peakVramMb: 5000 } }).cutout.width).toBe(400)
    expect(sampleDataSchema.parse({ ...ok, footprint: null }).footprint).toBeNull()
  })
  it('rejects malformed data', () => {
    expect(() => sampleDataSchema.parse({ ...ok, contact: [] })).toThrow()
    expect(() => sampleDataSchema.parse({ ...ok, hull: [[0, 2]] })).toThrow()
    expect(() => sampleDataSchema.parse({ ...ok, cutout: { width: 0, height: 1 } })).toThrow()
    expect(() => sampleDataSchema.parse(undefined)).toThrow()
  })
})
