import { describe, expect, it } from 'vitest'
import {
  adaptiveThresholdInv,
  approxPolyClosed,
  cellsFromSeparators,
  closing,
  clusterPositions,
  connectedComponents,
  convexHull,
  CvError,
  detectPageQuad,
  detectTableGrid,
  ellipseElement,
  findTableBbox,
  fitLineHuber,
  gaussianBlurU8,
  gaussianKernelU8,
  homographyFromQuad,
  invert3x3,
  isUsableQuad,
  lineMasks,
  mapPoint,
  minAreaRect,
  minChannel,
  normalizeIllumination,
  opening,
  orderQuad,
  otsuThreshold,
  polygonArea,
  rectifiedSize,
  roundHalfEven,
  toGray,
  traceBoundary,
  warpPerspective,
  windowExtreme,
  type Planes,
  type Pt,
  type Quad,
} from './cv'
import fixtures from './fixtures/cv-fixtures.json'

// Reference values come from pipelines/paper-to-excel/postprocess.py and OpenCV (fixtures/make_cv_fixtures.py).

const bytes = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))
function unpackBits(b64: string, n: number): Uint8Array {
  const packed = bytes(b64)
  const out = new Uint8Array(n)
  for (let i = 0; i < n; i++) out[i] = (packed[i >> 3]! >> (7 - (i & 7))) & 1 ? 255 : 0
  return out
}
function planes(rgb: Uint8Array, width: number, height: number): Planes {
  const n = width * height
  const p: Planes = { width, height, r: new Uint8Array(n), g: new Uint8Array(n), b: new Uint8Array(n) }
  for (let i = 0; i < n; i++) {
    p.r[i] = rgb[i * 3]!
    p.g[i] = rgb[i * 3 + 1]!
    p.b[i] = rgb[i * 3 + 2]!
  }
  return p
}
function interleave(p: Planes): Uint8Array {
  const n = p.width * p.height
  const out = new Uint8Array(n * 3)
  for (let i = 0; i < n; i++) out.set([p.r[i]!, p.g[i]!, p.b[i]!], i * 3)
  return out
}
/** Largest absolute difference and the number of values that differ by more than `tol`. */
function diff(got: ArrayLike<number>, want: ArrayLike<number>, tol = 0) {
  expect(got.length).toBe(want.length)
  let max = 0
  let off = 0
  for (let i = 0; i < want.length; i++) {
    const d = Math.abs(got[i]! - want[i]!)
    if (d > max) max = d
    if (d > tol) off++
  }
  return { max, off }
}
const mismatches = (got: Uint8Array, want: Uint8Array) => diff(got, want).off

const P = fixtures.photo
const photoRgb = bytes(P.rgb)
const T = fixtures.table
const tableGray = bytes(T.gray)

describe('building blocks match OpenCV', () => {
  it('rounds halves to even, like Python and cvRound', () => {
    expect([0.5, 1.5, 2.5, -0.5, -1.5, 2.4, 2.6, -2.5].map(roundHalfEven).map((v) => v + 0)).toEqual([0, 2, 2, 0, -2, 2, 3, -2])
  })

  it.each(Object.entries(fixtures.elements))('elliptical structuring element %s', (k, rows) => {
    expect(ellipseElement(Number(k)).map((r) => [r.dy, r.lo, r.hi])).toEqual(rows)
  })

  it.each(Object.entries(fixtures.kernels))('fixed-point Gaussian kernel, sigma %s', (sigma, float) => {
    const k = gaussianKernelU8(Number(sigma))
    expect(k.length).toBe(float.length)
    expect(k.reduce((a, b) => a + b, 0)).toBe(256)
    for (let i = 0; i < k.length; i++) expect(Math.abs(k[i]! - float[i]!)).toBeLessThan(1)
  })

  it('Gaussian blur of the minimum channel is bit-exact', () => {
    const mn = minChannel(photoRgb, P.width * P.height, 3)
    expect(diff(gaussianBlurU8(mn, P.width, P.height, 3), bytes(P.blur3))).toEqual({ max: 0, off: 0 })
  })

  it('Otsu threshold and the cleaned page mask', () => {
    const blur = bytes(P.blur3)
    const t = otsuThreshold(blur)
    expect(t).toBe(P.otsu)
    const el = ellipseElement(15)
    const mask = opening(closing(Uint8Array.from(blur, (v) => (v > t ? 255 : 0)), P.width, P.height, el), P.width, P.height, el)
    expect(mismatches(mask, unpackBits(P.mask, P.width * P.height))).toBe(0)
  })

  it('window minimum / maximum equals the brute-force definition, also at the borders', () => {
    const w = 23
    const h = 9
    const src = Uint8Array.from({ length: w * h }, (_, i) => (i * 7919 + ((i * i) % 13) * 31) % 256)
    for (const [lo, hi] of [[-3, 3], [-4, 3], [0, 0], [-1, 6], [-30, 30]] as const)
      for (const vertical of [false, true])
        for (const max of [false, true]) {
          const got = windowExtreme(src, w, h, lo, hi, vertical, max)
          for (let y = 0; y < h; y++)
            for (let x = 0; x < w; x++) {
              let v = max ? 0 : 255
              for (let d = lo; d <= hi; d++) {
                const xx = vertical ? x : x + d
                const yy = vertical ? y + d : y
                if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue
                v = max ? Math.max(v, src[yy * w + xx]!) : Math.min(v, src[yy * w + xx]!)
              }
              expect(got[y * w + x]).toBe(v)
            }
        }
  })

  it('connected components, boundary tracing and contour area', () => {
    const mask = unpackBits(P.mask, P.width * P.height)
    const cc = connectedComponents(mask, P.width, P.height)
    expect(cc.count).toBe(2)
    const cnt = traceBoundary(cc.labels, P.width, P.height, 1, cc.first[1]!)
    expect(cnt.length).toBe(P.contourPoints)
    expect(polygonArea(cnt)).toBe(P.contourArea)
    // an L-shaped blob with a one-pixel spur: every boundary pixel is visited, the spur twice
    const small = Uint8Array.from([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0])
    const c2 = connectedComponents(small, 5, 4)
    expect([c2.x0[1], c2.y0[1], c2.x1[1], c2.y1[1], c2.area[1]]).toEqual([1, 1, 5, 4, 6])
    expect(traceBoundary(c2.labels, 5, 4, 1, c2.first[1]!)).toEqual([[1, 1], [2, 1], [3, 1], [4, 1], [3, 1], [2, 1], [1, 2], [1, 3], [1, 2]])
    expect(traceBoundary(connectedComponents(Uint8Array.from([0, 1, 0, 0]), 2, 2).labels, 2, 2, 1, 1)).toEqual([[1, 0]])
  })

  it('hull, polygon approximation, minimum-area rectangle and robust line fit', () => {
    const sq: Pt[] = []
    for (let i = 0; i <= 20; i++) sq.push([i, 0], [20, i], [20 - i, 20], [0, 20 - i])
    sq.push([10, 10], [3, 7])
    const hull = convexHull(sq)
    expect(hull).toHaveLength(4)
    expect(polygonArea(hull)).toBe(400)
    // a rounded quadrilateral collapses to its four corners
    const ring: Pt[] = []
    const corners: Pt[] = [[10, 12], [210, 30], [190, 300], [25, 280]]
    for (let e = 0; e < 4; e++) {
      const a = corners[e]!
      const b = corners[(e + 1) % 4]!
      for (let s = 2; s < 48; s++) ring.push([a[0] + ((b[0] - a[0]) * s) / 50, a[1] + ((b[1] - a[1]) * s) / 50])
    }
    const approx = approxPolyClosed(convexHull(ring), 0.02 * 900)
    expect(approx).toHaveLength(4)
    for (const c of corners) expect(Math.min(...approx.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1])))).toBeLessThan(12)
    const box = minAreaRect(convexHull(corners))
    expect(polygonArea(box)).toBeGreaterThanOrEqual(polygonArea(corners))
    expect(polygonArea(box)).toBeLessThan(1.25 * polygonArea(corners))
    // a line with two gross outliers: Huber ignores them, least squares would not
    const pts: Pt[] = Array.from({ length: 60 }, (_, i) => [i, 5 + 0.25 * i + (i % 2 ? 0.1 : -0.1)])
    pts.push([20, 40], [40, -30])
    const [vx, vy, x0, y0] = fitLineHuber(pts)
    expect(Math.abs(vy / vx - 0.25)).toBeLessThan(0.004)
    expect(Math.abs(y0 - (5 + 0.25 * x0))).toBeLessThan(0.3)
  })
})

describe('page detection and rectification match the Python pipeline', () => {
  it('finds the same page corners', () => {
    const quad = detectPageQuad(photoRgb, P.width, P.height, 3)
    for (let i = 0; i < 4; i++) expect(Math.hypot(quad[i]![0] - P.quad[i]![0]!, quad[i]![1] - P.quad[i]![1]!)).toBeLessThan(0.1)
  })

  it('rejects a photo without a sheet', () => {
    const flat = new Uint8Array(60 * 80 * 3).fill(120)
    expect(() => detectPageQuad(flat, 60, 80, 3)).toThrow(CvError)
    // a sheet that fills the frame has no visible edges
    const full = new Uint8Array(60 * 80 * 3).fill(230)
    for (let i = 0; i < 60 * 3; i++) full[i] = 20
    expect(() => detectPageQuad(full, 60, 80, 3)).toThrow(/page/)
  })

  it('orders corners and sizes the rectified page', () => {
    const q = P.quad as Quad
    expect(orderQuad([q[2], q[0], q[3], q[1]])).toEqual(q)
    expect(rectifiedSize(q, 120)).toEqual(P.rectified)
    expect(isUsableQuad(q)).toBe(true)
    expect(isUsableQuad([q[0], q[2], q[1], q[3]])).toBe(false)
    expect(isUsableQuad([q[0], q[1], [q[1][0] + 1, q[1][1] + 1], q[3]])).toBe(false)
  })

  it('homography', () => {
    const h = homographyFromQuad(P.quad as Quad, P.rectified[0]!, P.rectified[1]!)
    for (let i = 0; i < 9; i++) expect(Math.abs(h[i]! - P.homography[i]!)).toBeLessThan(1e-6 * Math.max(1, Math.abs(P.homography[i]!)))
    const back = mapPoint(invert3x3(h), P.rectified[0]!, P.rectified[1]!)
    expect(Math.hypot(back[0] - P.quad[2]![0]!, back[1] - P.quad[2]![1]!)).toBeLessThan(1e-3)
  })

  it('bicubic perspective warp', () => {
    const [rw, rh] = P.rectified as [number, number]
    const got = interleave(warpPerspective(photoRgb, P.width, P.height, 3, P.homography, rw, rh))
    // OpenCV blends with 15-bit integer weights: values may land one level away, a few two
    const d = diff(got, bytes(P.rect), 1)
    expect(d.max).toBeLessThanOrEqual(2)
    expect(d.off).toBeLessThan(got.length * 0.015)
    expect(diff(got, bytes(P.rect), 0).off).toBeLessThan(got.length * 0.2)
  })

  it('lighting normalisation and grey conversion are bit-exact', () => {
    const [rw, rh] = P.rectified as [number, number]
    const rect = planes(bytes(P.rect), rw, rh)
    const want = bytes(P.normalized)
    const exact = normalizeIllumination(rect)
    expect(diff(interleave(exact), want)).toEqual({ max: 0, off: 0 })
    expect(diff(toGray(exact), bytes(P.gray))).toEqual({ max: 0, off: 0 })
  })
})

describe('ruled-line grid matches the Python pipeline', () => {
  it('adaptive threshold', () => {
    expect(mismatches(adaptiveThresholdInv(tableGray, T.width, T.height, 31, 12), unpackBits(T.binary, T.width * T.height))).toBe(0)
  })

  it.each(T.masks)('line masks, minimum length $minLen', (m) => {
    const { hor, ver } = lineMasks(tableGray, T.width, T.height, m.minLen)
    expect(mismatches(hor, unpackBits(m.hor, T.width * T.height))).toBe(0)
    expect(mismatches(ver, unpackBits(m.ver, T.width * T.height))).toBe(0)
  })

  it('table bounding box', () => {
    const { hor, ver } = lineMasks(tableGray, T.width, T.height, 40)
    for (const m of [hor, ver])
      for (let y = 0; y < T.height; y++) for (let x = 0; x < T.width; x++) if (x < 10 || y < 10 || x >= T.width - 10 || y >= T.height - 10) m[y * T.width + x] = 0
    expect(findTableBbox(hor, ver, T.width, T.height)).toEqual(T.tableBbox)
  })

  it('rows, columns and merged cells', () => {
    const g = detectTableGrid(tableGray, T.width, T.height)
    expect(g.bbox).toEqual(T.grid.bbox)
    expect(g.xs.length).toBe(T.grid.xs.length)
    expect(g.ys.length).toBe(T.grid.ys.length)
    g.xs.forEach((x, i) => expect(x).toBeCloseTo(T.grid.xs[i]!, 9))
    g.ys.forEach((y, i) => expect(y).toBeCloseTo(T.grid.ys[i]!, 9))
    expect(g.cells.map((c) => [c.row, c.col, c.rowSpan, c.colSpan])).toEqual(T.grid.cells.map((c) => c.slice(0, 4)))
    // the fixture has a 1×2 header span, a 2×1 span and a 1×3 totals label
    expect(g.cells.filter((c) => c.rowSpan > 1 || c.colSpan > 1).map((c) => [c.rowSpan, c.colSpan])).toEqual([[1, 2], [2, 1], [1, 3]])
  })

  it('a page without ruled lines raises noGrid', () => {
    expect(T.blankRaises).toBe(true)
    try {
      detectTableGrid(new Uint8Array(200 * 120).fill(230), 200, 120)
      expect.unreachable()
    } catch (e) {
      expect(e).toBeInstanceOf(CvError)
      expect((e as CvError).kind).toBe('noGrid')
    }
  })

  it.each(fixtures.separators)('merging cells from separators (%#)', (s) => {
    const cells = cellsFromSeparators(s.xs, s.ys, s.hSep, s.vSep)
    expect(cells.map((c) => [c.row, c.col, c.rowSpan, c.colSpan, ...c.bbox])).toEqual(s.cells)
  })

  it('clusters line positions', () => {
    expect(clusterPositions([10, 50, 12, 55, 100], [1, 2, 3, 2, 5], 7)).toEqual([[11.5, 4], [52.5, 4], [100, 5]])
    expect(clusterPositions([], [], 7)).toEqual([])
  })
})
