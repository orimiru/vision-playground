/**
 * Classical image processing of the "your own photo" mode, in plain TypeScript over typed
 * arrays — ports of the pure functions in pipelines/paper-to-excel/postprocess.py
 * (`detect_page_quad`, `normalize_illumination`, `detect_table_grid`) and of the OpenCV
 * calls they make. No model is involved here. Verified against the Python functions in
 * cv.test.ts (fixtures/make_cv_fixtures.py).
 *
 * Conventions: pixel coordinates, origin top-left; quads are TL, TR, BR, BL; homographies
 * are 3×3 row-major. Grey / single-channel images are `Uint8Array` of `width * height`.
 */

export type Pt = [number, number]
export type Quad = [Pt, Pt, Pt, Pt]

/** `noPage`: no sheet of paper found in the photo. `noGrid`: no ruled table on the page. */
export class CvError extends Error {
  readonly kind: 'noPage' | 'noGrid'
  constructor(kind: 'noPage' | 'noGrid', detail: string) {
    super(detail)
    this.name = 'CvError'
    this.kind = kind
  }
}

/** Python's `round()` / OpenCV's `cvRound`: halves go to the even neighbour. */
export function roundHalfEven(x: number): number {
  const r = Math.round(x)
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r
}

// ------------------------------------------------------------------ filters

/** Per-pixel minimum of the first three channels of an interleaved image. */
export function minChannel(px: ArrayLike<number>, n: number, channels: number): Uint8Array {
  const out = new Uint8Array(n)
  for (let i = 0, p = 0; i < n; i++, p += channels) {
    const a = px[p]!
    const b = px[p + 1]!
    const c = px[p + 2]!
    out[i] = a < b ? (a < c ? a : c) : b < c ? b : c
  }
  return out
}

/** OpenCV's 8-bit Gaussian kernel for `ksize = (0, 0)`: 1/256 fixed point, rounding error diffused, sum exactly 256. */
export function gaussianKernelU8(sigma: number): Int32Array {
  const n = roundHalfEven(sigma * 6 + 1) | 1
  const k = new Float64Array(n)
  let sum = 0
  for (let i = 0; i < n; i++) {
    const x = i - (n - 1) / 2
    k[i] = Math.exp((-0.5 / (sigma * sigma)) * x * x)
    sum += k[i]!
  }
  const out = new Int32Array(n)
  const half = n >> 1
  let err = 0
  let used = 0
  for (let i = 0; i < half; i++) {
    const adj = (k[i]! / sum) * 256 + err
    const v = roundHalfEven(adj)
    err = adj - v
    out[i] = v
    out[n - 1 - i] = v
    used += 2 * v
  }
  out[half] = 256 - used
  return out
}

const reflect101 = (i: number, n: number): number => {
  if (n === 1) return 0
  while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i
  return i
}

/** `cv2.GaussianBlur(src, (0, 0), sigma)` on an 8-bit image (bit-exact fixed-point path, reflect-101 border). */
export function gaussianBlurU8(src: Uint8Array, w: number, h: number, sigma: number): Uint8Array {
  const k = gaussianKernelU8(sigma)
  const n = k.length
  const r = n >> 1
  // horizontal: 8.8 fixed point, at most 255 * 256
  const tmp = new Uint16Array(w * h)
  const line = new Int32Array(w + 2 * r)
  for (let y = 0; y < h; y++) {
    const row = y * w
    for (let i = 0; i < w + 2 * r; i++) line[i] = src[row + reflect101(i - r, w)]!
    for (let x = 0; x < w; x++) {
      let acc = k[r]! * line[x + r]!
      for (let j = 0; j < r; j++) acc += k[j]! * (line[x + j]! + line[x + n - 1 - j]!)
      tmp[row + x] = acc
    }
  }
  // vertical: 16.16 fixed point, rounded
  const out = new Uint8Array(w * h)
  const acc = new Int32Array(w)
  for (let y = 0; y < h; y++) {
    const mid = y * w
    const kc = k[r]!
    for (let x = 0; x < w; x++) acc[x] = kc * tmp[mid + x]!
    for (let j = 0; j < r; j++) {
      const a = reflect101(y - r + j, h) * w
      const b = reflect101(y + r - j, h) * w
      const kj = k[j]!
      if (kj === 0) continue
      for (let x = 0; x < w; x++) acc[x]! += kj * (tmp[a + x]! + tmp[b + x]!)
    }
    for (let x = 0; x < w; x++) out[mid + x] = (acc[x]! + 32768) >> 16
  }
  return out
}

/** Otsu's threshold exactly as `cv2.threshold(..., THRESH_OTSU)` computes it. */
export function otsuThreshold(src: Uint8Array): number {
  const hist = new Float64Array(256)
  for (let i = 0; i < src.length; i++) hist[src[i]!]!++
  const scale = 1 / src.length
  let mu = 0
  for (let i = 0; i < 256; i++) mu += i * hist[i]!
  mu *= scale
  let mu1 = 0
  let q1 = 0
  let maxSigma = 0
  let maxVal = 0
  const EPS = 1.1920928955078125e-7
  for (let i = 0; i < 256; i++) {
    const p = hist[i]! * scale
    mu1 *= q1
    q1 += p
    const q2 = 1 - q1
    if (Math.min(q1, q2) < EPS || Math.max(q1, q2) > 1 - EPS) continue
    mu1 = (mu1 + i * p) / q1
    const mu2 = (mu - q1 * mu1) / q2
    const sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2)
    if (sigma > maxSigma) {
      maxSigma = sigma
      maxVal = i
    }
  }
  return maxVal
}

// ------------------------------------------------------------------ morphology

/** One row of a structuring element: offsets `lo..hi` (inclusive) at row offset `dy`, relative to the anchor. */
export interface ElementRow {
  dy: number
  lo: number
  hi: number
}

/** `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))`, anchored at its centre. */
export function ellipseElement(k: number): ElementRow[] {
  const r = k >> 1
  const c = k >> 1
  const inv = r ? 1 / (r * r) : 0
  const rows: ElementRow[] = []
  for (let i = 0; i < k; i++) {
    const dy = i - r
    if (Math.abs(dy) > r) continue
    const dx = roundHalfEven(c * Math.sqrt((r * r - dy * dy) * inv))
    const j1 = Math.max(c - dx, 0)
    const j2 = Math.min(c + dx + 1, k)
    rows.push({ dy, lo: j1 - c, hi: j2 - 1 - c })
  }
  return rows
}

/**
 * Minimum or maximum over the window `[i + lo, i + hi]` along rows (or columns), in linear
 * time (van Herk / Gil–Werman). Samples outside the image are ignored — OpenCV's default
 * border for erode / dilate.
 */
export function windowExtreme(src: Uint8Array, w: number, h: number, lo: number, hi: number, vertical: boolean, max: boolean): Uint8Array {
  const out = new Uint8Array(w * h)
  const len = vertical ? h : w
  const lines = vertical ? w : h
  const step = vertical ? w : 1
  const k = hi - lo + 1
  const m = len + k - 1
  const p = new Uint8Array(m)
  const pre = new Uint8Array(m)
  const suf = new Uint8Array(m)
  const flip = max ? 0 : 255
  for (let l = 0; l < lines; l++) {
    const base = vertical ? l : l * w
    // p[i] is the sample at i + lo (0 = "nothing there")
    for (let i = 0; i < m; i++) {
      const s = i + lo
      p[i] = s >= 0 && s < len ? src[base + s * step]! ^ flip : 0
    }
    for (let i = 0; i < m; i++) pre[i] = i % k === 0 ? p[i]! : Math.max(pre[i - 1]!, p[i]!)
    for (let i = m - 1; i >= 0; i--) suf[i] = i === m - 1 || i % k === k - 1 ? p[i]! : Math.max(suf[i + 1]!, p[i]!)
    for (let i = 0; i < len; i++) out[base + i * step] = Math.max(suf[i]!, pre[i + k - 1]!) ^ flip
  }
  return out
}

/** `cv2.dilate` (max = true) or `cv2.erode` with an arbitrary element given as rows of runs. */
export function morph(src: Uint8Array, w: number, h: number, element: readonly ElementRow[], max: boolean): Uint8Array {
  const out = new Uint8Array(w * h)
  if (!max) out.fill(255)
  const byRun = new Map<string, ElementRow[]>()
  for (const r of element) {
    const key = `${r.lo},${r.hi}`
    const list = byRun.get(key)
    if (list) list.push(r)
    else byRun.set(key, [r])
  }
  for (const rows of byRun.values()) {
    const { lo, hi } = rows[0]!
    const runs = lo === 0 && hi === 0 ? src : windowExtreme(src, w, h, lo, hi, false, max)
    for (const { dy } of rows) {
      const y0 = Math.max(0, -dy)
      const y1 = Math.min(h, h - dy)
      for (let y = y0; y < y1; y++) {
        const o = y * w
        const s = (y + dy) * w
        if (max) {
          for (let x = 0; x < w; x++) {
            const v = runs[s + x]!
            if (v > out[o + x]!) out[o + x] = v
          }
        } else {
          for (let x = 0; x < w; x++) {
            const v = runs[s + x]!
            if (v < out[o + x]!) out[o + x] = v
          }
        }
      }
    }
  }
  return out
}

export const dilate = (src: Uint8Array, w: number, h: number, el: readonly ElementRow[]) => morph(src, w, h, el, true)
export const erode = (src: Uint8Array, w: number, h: number, el: readonly ElementRow[]) => morph(src, w, h, el, false)
/** `cv2.morphologyEx(src, cv2.MORPH_CLOSE, element)`. */
export const closing = (src: Uint8Array, w: number, h: number, el: readonly ElementRow[]) => erode(dilate(src, w, h, el), w, h, el)
/** `cv2.morphologyEx(src, cv2.MORPH_OPEN, element)`. */
export const opening = (src: Uint8Array, w: number, h: number, el: readonly ElementRow[]) => dilate(erode(src, w, h, el), w, h, el)

// ------------------------------------------------------------------ connected components, contours

export interface Components {
  /** 0 = background; components are numbered from 1 in raster order of their first pixel. */
  labels: Int32Array
  /** Number of labels including the background. */
  count: number
  /** Per label: bounding box (x1 / y1 exclusive), pixel count, coordinate sums (centroid = sum / area), first pixel. */
  x0: Int32Array
  y0: Int32Array
  x1: Int32Array
  y1: Int32Array
  area: Int32Array
  sumX: Float64Array
  sumY: Float64Array
  first: Int32Array
}

/** 8-connected components of the non-zero pixels, with the statistics of `cv2.connectedComponentsWithStats`. */
export function connectedComponents(mask: ArrayLike<number>, w: number, h: number): Components {
  const n = w * h
  const labels = new Int32Array(n)
  const stack = new Int32Array(n)
  const x0: number[] = [0]
  const y0: number[] = [0]
  const x1: number[] = [0]
  const y1: number[] = [0]
  const area: number[] = [0]
  const sumX: number[] = [0]
  const sumY: number[] = [0]
  const first: number[] = [-1]
  let count = 1
  for (let start = 0; start < n; start++) {
    if (!mask[start] || labels[start]) continue
    const label = count++
    let top = 0
    stack[top++] = start
    labels[start] = label
    let bx0 = w
    let by0 = h
    let bx1 = 0
    let by1 = 0
    let a = 0
    let sx = 0
    let sy = 0
    while (top > 0) {
      const i = stack[--top]!
      const x = i % w
      const y = (i - x) / w
      a++
      sx += x
      sy += y
      if (x < bx0) bx0 = x
      if (x >= bx1) bx1 = x + 1
      if (y < by0) by0 = y
      if (y >= by1) by1 = y + 1
      const ya = y > 0 ? y - 1 : y
      const yb = y < h - 1 ? y + 1 : y
      const xa = x > 0 ? x - 1 : x
      const xb = x < w - 1 ? x + 1 : x
      for (let yy = ya; yy <= yb; yy++)
        for (let xx = xa; xx <= xb; xx++) {
          const j = yy * w + xx
          if (mask[j] && !labels[j]) {
            labels[j] = label
            stack[top++] = j
          }
        }
    }
    x0.push(bx0)
    y0.push(by0)
    x1.push(bx1)
    y1.push(by1)
    area.push(a)
    sumX.push(sx)
    sumY.push(sy)
    first.push(start)
  }
  return {
    labels,
    count,
    x0: Int32Array.from(x0),
    y0: Int32Array.from(y0),
    x1: Int32Array.from(x1),
    y1: Int32Array.from(y1),
    area: Int32Array.from(area),
    sumX: Float64Array.from(sumX),
    sumY: Float64Array.from(sumY),
    first: Int32Array.from(first),
  }
}

// clockwise on screen (y down): E, SE, S, SW, W, NW, N, NE
const DX = [1, 1, 0, -1, -1, -1, 0, 1]
const DY = [0, 1, 1, 1, 0, -1, -1, -1]

/**
 * Outer boundary of one component as an ordered list of pixels (Moore neighbour tracing,
 * 8-connected) — the points `cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_NONE)` returns.
 * `start` must be the component's first pixel in raster order.
 */
export function traceBoundary(labels: Int32Array, w: number, h: number, label: number, start: number): Pt[] {
  const sx = start % w
  const sy = (start - sx) / w
  const inside = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && labels[y * w + x] === label
  const pts: Pt[] = [[sx, sy]]
  let x = sx
  let y = sy
  // the pixel to the west of the first pixel is background: start searching there
  let from = 4
  let firstDir = -1
  const limit = 4 * w * h + 8
  for (let guard = 0; guard < limit; guard++) {
    let dir = -1
    for (let k = 0; k < 8; k++) {
      const d = (from + k) % 8
      if (inside(x + DX[d]!, y + DY[d]!)) {
        dir = d
        break
      }
    }
    if (dir < 0) break // a single pixel
    if (x === sx && y === sy) {
      if (firstDir < 0) firstDir = dir
      else if (dir === firstDir) break
    }
    x += DX[dir]!
    y += DY[dir]!
    pts.push([x, y])
    // resume at the background pixel examined just before the one we moved to
    from = dir % 2 === 0 ? (dir + 6) % 8 : (dir + 5) % 8
  }
  if (pts.length > 1) pts.pop() // the walk ends back on the first pixel
  return pts
}

/** Area of a closed polygon (shoelace), as `cv2.contourArea`. */
export function polygonArea(pts: readonly Pt[]): number {
  let a = 0
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) a += pts[j]![0] * pts[i]![1] - pts[i]![0] * pts[j]![1]
  return Math.abs(a) / 2
}

/** Convex hull (monotone chain), without repeated or collinear points. */
export function convexHull(points: readonly Pt[]): Pt[] {
  const pts = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1])
  if (pts.length < 3) return pts
  const cross = (o: Pt, a: Pt, b: Pt) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const lower: Pt[] = []
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2]!, lower[lower.length - 1]!, p) <= 0) lower.pop()
    lower.push(p)
  }
  const upper: Pt[] = []
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i]!
    while (upper.length >= 2 && cross(upper[upper.length - 2]!, upper[upper.length - 1]!, p) <= 0) upper.pop()
    upper.push(p)
  }
  lower.pop()
  upper.pop()
  return [...lower, ...upper]
}

export function closedLength(pts: readonly Pt[]): number {
  let len = 0
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) len += Math.hypot(pts[i]![0] - pts[j]![0], pts[i]![1] - pts[j]![1])
  return len
}

/** `cv2.approxPolyDP(curve, epsilon, True)` — Douglas–Peucker on a closed curve, OpenCV's variant. */
export function approxPolyClosed(src: readonly Pt[], epsilon: number): Pt[] {
  const count = src.length
  if (count === 0) return []
  const eps = epsilon * epsilon
  const dst: Pt[] = []
  const stack: Array<[number, number]> = []
  // 1. two approximately farthest points
  let rightStart = 0
  let pos = 0
  let startPt: Pt = src[0]!
  let leEps = false
  for (let it = 0; it < 3; it++) {
    let maxDist = 0
    pos = (pos + rightStart) % count
    startPt = src[pos]!
    pos = (pos + 1) % count
    for (let j = 1; j < count; j++) {
      const pt = src[pos]!
      pos = (pos + 1) % count
      const dx = pt[0] - startPt[0]
      const dy = pt[1] - startPt[1]
      const dist = dx * dx + dy * dy
      if (dist > maxDist) {
        maxDist = dist
        rightStart = j
      }
    }
    leEps = maxDist <= eps
  }
  if (leEps) dst.push(startPt)
  else {
    const sliceStart = pos % count
    const sliceEnd = (rightStart + sliceStart) % count
    stack.push([sliceEnd, sliceStart], [sliceStart, sliceEnd])
  }
  // 2. recursive splitting
  while (stack.length > 0) {
    const [s, e] = stack.pop()!
    const endPt = src[e]!
    let p = s
    startPt = src[p]!
    p = (p + 1) % count
    let split = s
    let le = true
    if (p !== e) {
      const dx = endPt[0] - startPt[0]
      const dy = endPt[1] - startPt[1]
      let maxDist = 0
      while (p !== e) {
        const pt = src[p]!
        const dist = Math.abs((pt[1] - startPt[1]) * dx - (pt[0] - startPt[0]) * dy)
        if (dist > maxDist) {
          maxDist = dist
          split = p
        }
        p = (p + 1) % count
      }
      le = maxDist * maxDist <= eps * (dx * dx + dy * dy)
    }
    if (le) dst.push(startPt)
    else stack.push([split, e], [s, split])
  }
  // 3. drop points left on (almost) straight lines
  let n = dst.length
  const total = n
  if (total < 3) return dst
  let rp = total - 1
  const read = (): Pt => {
    const v = dst[rp]!
    rp = (rp + 1) % total
    return v
  }
  let a = read()
  let wp = rp
  let pt = read()
  for (let i = 0; i < total && n > 2; i++) {
    const end = read()
    const dx = end[0] - a[0]
    const dy = end[1] - a[1]
    const dist = Math.abs((pt[0] - a[0]) * dy - (pt[1] - a[1]) * dx)
    const inner = (pt[0] - a[0]) * (end[0] - pt[0]) + (pt[1] - a[1]) * (end[1] - pt[1])
    if (dist * dist <= 0.5 * eps * (dx * dx + dy * dy) && dx !== 0 && dy !== 0 && inner >= 0) {
      n--
      a = end
      dst[wp] = a
      wp = (wp + 1) % total
      pt = read()
      i++
      continue
    }
    a = pt
    dst[wp] = a
    wp = (wp + 1) % total
    pt = end
  }
  return dst.slice(0, n)
}

/** Corners of the minimum-area enclosing rectangle of a convex polygon (`cv2.boxPoints(cv2.minAreaRect(hull))`, in some order). */
export function minAreaRect(hull: readonly Pt[]): Pt[] {
  let best: Pt[] = []
  let bestArea = Infinity
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i]!
    const b = hull[(i + 1) % hull.length]!
    const len = Math.hypot(b[0] - a[0], b[1] - a[1])
    if (len === 0) continue
    const ux = (b[0] - a[0]) / len
    const uy = (b[1] - a[1]) / len
    let u0 = Infinity
    let u1 = -Infinity
    let v0 = Infinity
    let v1 = -Infinity
    for (const p of hull) {
      const u = (p[0] - a[0]) * ux + (p[1] - a[1]) * uy
      const v = -(p[0] - a[0]) * uy + (p[1] - a[1]) * ux
      if (u < u0) u0 = u
      if (u > u1) u1 = u
      if (v < v0) v0 = v
      if (v > v1) v1 = v
    }
    const area = (u1 - u0) * (v1 - v0)
    if (area < bestArea) {
      bestArea = area
      const at = (u: number, v: number): Pt => [a[0] + u * ux - v * uy, a[1] + u * uy + v * ux]
      best = [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)]
    }
  }
  return best
}

/** Weighted total-least-squares line: [vx, vy, x0, y0]. */
function fitLineWeighted(pts: readonly Pt[], wts: Float64Array | null): [number, number, number, number] {
  let sw = 0
  let x = 0
  let y = 0
  let x2 = 0
  let y2 = 0
  let xy = 0
  for (let i = 0; i < pts.length; i++) {
    const w = wts ? wts[i]! : 1
    const px = pts[i]![0]
    const py = pts[i]![1]
    sw += w
    x += w * px
    y += w * py
    x2 += w * px * px
    y2 += w * py * py
    xy += w * px * py
  }
  x /= sw
  y /= sw
  const dx2 = x2 / sw - x * x
  const dy2 = y2 / sw - y * y
  const dxy = xy / sw - x * y
  const t = Math.atan2(2 * dxy, dx2 - dy2) / 2
  return [Math.cos(t), Math.sin(t), x, y]
}

/**
 * Robust line through points, Huber loss (`cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)`):
 * iteratively re-weighted least squares from the plain least-squares line. OpenCV starts
 * from random subsets instead, so the two agree to a few hundredths of a pixel, not bit for bit.
 */
export function fitLineHuber(pts: readonly Pt[]): [number, number, number, number] {
  const C = 1.345
  let line = fitLineWeighted(pts, null)
  const w = new Float64Array(pts.length)
  for (let it = 0; it < 30; it++) {
    const [vx, vy, x0, y0] = line
    for (let i = 0; i < pts.length; i++) {
      const r = Math.abs((pts[i]![0] - x0) * vy - (pts[i]![1] - y0) * vx)
      w[i] = r < C ? 1 : C / r
    }
    const next = fitLineWeighted(pts, w)
    const dot = Math.min(1, Math.abs(next[0] * vx + next[1] * vy))
    const moved = Math.max(Math.abs(next[2] - x0), Math.abs(next[3] - y0))
    line = next
    if (Math.acos(dot) < 1e-4 && moved < 1e-3) break
  }
  return line
}

// ------------------------------------------------------------------ quads & homographies

/** Order 4 points TL, TR, BR, BL (rotation below 45°). */
export function orderQuad(pts: readonly Pt[]): Quad {
  const cx = (pts[0]![0] + pts[1]![0] + pts[2]![0] + pts[3]![0]) / 4
  const cy = (pts[0]![1] + pts[1]![1] + pts[2]![1] + pts[3]![1]) / 4
  const sorted = [...pts].sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx))
  let start = 0
  for (let i = 1; i < 4; i++) if (sorted[i]![0] + sorted[i]![1] < sorted[start]![0] + sorted[start]![1]) start = i
  return [0, 1, 2, 3].map((i) => sorted[(i + start) % 4]!) as Quad
}

/** Mean (width, height) of a TL, TR, BR, BL quad. */
export function quadSize(q: Quad): [number, number] {
  const d = (a: Pt, b: Pt) => Math.hypot(a[0] - b[0], a[1] - b[1])
  return [(d(q[1], q[0]) + d(q[2], q[3])) / 2, (d(q[3], q[0]) + d(q[2], q[1])) / 2]
}

export function rectifiedSize(q: Quad, width: number): [number, number] {
  const [w, h] = quadSize(q)
  return [width, roundHalfEven((width * h) / w)]
}

/** Solve a small dense linear system in place (Gaussian elimination, partial pivoting). */
function solve(a: number[][], b: number[]): number[] {
  const n = b.length
  for (let c = 0; c < n; c++) {
    let p = c
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r]![c]!) > Math.abs(a[p]![c]!)) p = r
    if (Math.abs(a[p]![c]!) < 1e-12) throw new CvError('noPage', 'the four corners do not form a usable quadrilateral')
    ;[a[c], a[p]] = [a[p]!, a[c]!]
    ;[b[c], b[p]] = [b[p]!, b[c]!]
    for (let r = c + 1; r < n; r++) {
      const f = a[r]![c]! / a[c]![c]!
      if (f === 0) continue
      for (let k = c; k < n; k++) a[r]![k]! -= f * a[c]![k]!
      b[r]! -= f * b[c]!
    }
  }
  const x = new Array<number>(n).fill(0)
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r]!
    for (let k = r + 1; k < n; k++) s -= a[r]![k]! * x[k]!
    x[r] = s / a[r]![r]!
  }
  return x
}

/** H mapping photo pixels → rectified pixels (quad corners → image corners), as `cv2.getPerspectiveTransform`. */
export function homographyFromQuad(quad: Quad, width: number, height: number): number[] {
  const dst: Pt[] = [
    [0, 0],
    [width, 0],
    [width, height],
    [0, height],
  ]
  const a: number[][] = []
  const b: number[] = []
  for (let i = 0; i < 4; i++) {
    const x = Math.fround(quad[i]![0])
    const y = Math.fround(quad[i]![1])
    const u = dst[i]![0]
    a.push([x, y, 1, 0, 0, 0, -x * u, -y * u])
    b.push(u)
  }
  for (let i = 0; i < 4; i++) {
    const x = Math.fround(quad[i]![0])
    const y = Math.fround(quad[i]![1])
    const v = dst[i]![1]
    a.push([0, 0, 0, x, y, 1, -x * v, -y * v])
    b.push(v)
  }
  return [...solve(a, b), 1]
}

export function invert3x3(m: readonly number[]): number[] {
  const [a, b, c, d, e, f, g, h, i] = m as [number, number, number, number, number, number, number, number, number]
  const A = e * i - f * h
  const B = -(d * i - f * g)
  const C = d * h - e * g
  const det = a * A + b * B + c * C
  return [A / det, -(b * i - c * h) / det, (b * f - c * e) / det, B / det, (a * i - c * g) / det, -(a * f - c * d) / det, C / det, -(a * h - b * g) / det, (a * e - b * d) / det]
}

export function mapPoint(h: readonly number[], x: number, y: number): Pt {
  const w = h[6]! * x + h[7]! * y + h[8]!
  return [(h[0]! * x + h[1]! * y + h[2]!) / w, (h[3]! * x + h[4]! * y + h[5]!) / w]
}

/** Is this a convex quadrilateral of a usable size (TL, TR, BR, BL order)? */
export function isUsableQuad(q: Quad, minSide = 16): boolean {
  let sign = 0
  for (let i = 0; i < 4; i++) {
    const a = q[i]!
    const b = q[(i + 1) % 4]!
    const c = q[(i + 2) % 4]!
    if (Math.hypot(b[0] - a[0], b[1] - a[1]) < minSide) return false
    const cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
    if (cross === 0) return false
    if (sign === 0) sign = Math.sign(cross)
    else if (Math.sign(cross) !== sign) return false
  }
  return sign > 0
}

// ------------------------------------------------------------------ page detection

/**
 * Find the sheet of paper in a photo: the largest bright, low-chroma blob — port of
 * `postprocess.detect_page_quad`. `px` is interleaved with `channels` per pixel (RGB or
 * RGBA; channel order does not matter). The constants are the pipeline's, chosen for a photo
 * of about 1500 × 2000 px.
 */
export function detectPageQuad(px: ArrayLike<number>, w: number, h: number, channels: number): Quad {
  const sigma = 3
  const kernel = 15
  const edgeDist = 12
  const n = w * h
  const mn = gaussianBlurU8(minChannel(px, n, channels), w, h, sigma)
  let lo = 255
  let hi = 0
  for (let i = 0; i < n; i++) {
    const v = mn[i]!
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  if (hi - lo < 40) throw new CvError('noPage', 'no page-like region found (no bright sheet on a darker background)')
  const t = otsuThreshold(mn)
  const raw = new Uint8Array(n)
  for (let i = 0; i < n; i++) raw[i] = mn[i]! > t ? 255 : 0
  const el = ellipseElement(kernel)
  const mask = opening(closing(raw, w, h, el), w, h, el)

  const cc = connectedComponents(mask, w, h)
  if (cc.count < 2) throw new CvError('noPage', 'no page-like region found')
  // the contour with the largest enclosed area; a contour cannot enclose more than its bounding box
  const order = Array.from({ length: cc.count - 1 }, (_, i) => i + 1).sort((a, b) => (cc.x1[b]! - cc.x0[b]!) * (cc.y1[b]! - cc.y0[b]!) - (cc.x1[a]! - cc.x0[a]!) * (cc.y1[a]! - cc.y0[a]!))
  let cnt: Pt[] = []
  let area = -1
  for (const label of order) {
    if ((cc.x1[label]! - cc.x0[label]!) * (cc.y1[label]! - cc.y0[label]!) <= area) break
    const c = traceBoundary(cc.labels, w, h, label, cc.first[label]!)
    const a = polygonArea(c)
    if (a > area) {
      area = a
      cnt = c
    }
  }
  if (!(area > 0.15 * n && area < 0.97 * n)) throw new CvError('noPage', 'page region too small, or the sheet fills the frame so its edges are not visible')

  const hull = convexHull(cnt)
  const peri = closedLength(hull)
  let approx: Pt[] | null = null
  for (const eps of [0.02, 0.03, 0.05, 0.08]) {
    const a = approxPolyClosed(hull, eps * peri)
    if (a.length === 4) {
      approx = a
      break
    }
  }
  const quad = orderQuad(approx ?? minAreaRect(hull))

  // refine: fit a line to the contour points near each edge (ignoring the corner regions)
  const lines: Array<[number, number, number, number]> = []
  for (let i = 0; i < 4; i++) {
    const a = quad[i]!
    const b = quad[(i + 1) % 4]!
    const dx = b[0] - a[0]
    const dy = b[1] - a[1]
    const len = Math.hypot(dx, dy)
    const sel: Pt[] = []
    for (const p of cnt) {
      const tt = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (len * len)
      const dist = Math.abs((p[0] - a[0]) * dy - (p[1] - a[1]) * dx) / len
      if (tt > 0.1 && tt < 0.9 && dist < edgeDist) sel.push(p)
    }
    lines.push(sel.length < 20 ? [dx / len, dy / len, a[0], a[1]] : fitLineHuber(sel))
  }
  const refined: Pt[] = []
  for (let i = 0; i < 4; i++) {
    const [vx1, vy1, x1, y1] = lines[(i + 3) % 4]!
    const [vx2, vy2, x2, y2] = lines[i]!
    const det = vx1 * -vy2 - -vx2 * vy1
    if (Math.abs(det) < 1e-9) throw new CvError('noPage', 'the edges of the sheet are parallel')
    const s = ((x2 - x1) * -vy2 - -vx2 * (y2 - y1)) / det
    refined.push([x1 + s * vx1, y1 + s * vy1])
  }
  return orderQuad(refined)
}

// ------------------------------------------------------------------ rectification

/** Three 8-bit planes (R, G, B) of the same size. */
export interface Planes {
  width: number
  height: number
  r: Uint8Array
  g: Uint8Array
  b: Uint8Array
}

const CUBIC_A = -0.75
const TAB = 32
const CUBIC = (() => {
  const t = new Float32Array(TAB * 4)
  for (let i = 0; i < TAB; i++) {
    const x = i / TAB
    const c0 = ((CUBIC_A * (x + 1) - 5 * CUBIC_A) * (x + 1) + 8 * CUBIC_A) * (x + 1) - 4 * CUBIC_A
    const c1 = ((CUBIC_A + 2) * x - (CUBIC_A + 3)) * x * x + 1
    const c2 = ((CUBIC_A + 2) * (1 - x) - (CUBIC_A + 3)) * (1 - x) * (1 - x) + 1
    t.set([c0, c1, c2, 1 - c0 - c1 - c2], i * 4)
  }
  return t
})()

/**
 * `cv2.warpPerspective(src, H, (dw, dh), flags=cv2.INTER_CUBIC)` for an interleaved 8-bit
 * image (`channels` ≥ 3; the first three are used): bicubic, source positions quantised to
 * 1/32 px, black outside. OpenCV blends with 15-bit integer weights, so single values can
 * differ by one level.
 */
export function warpPerspective(src: ArrayLike<number>, sw: number, sh: number, channels: number, hmat: readonly number[], dw: number, dh: number): Planes {
  const m = invert3x3(hmat)
  const n = dw * dh
  const out: Planes = { width: dw, height: dh, r: new Uint8Array(n), g: new Uint8Array(n), b: new Uint8Array(n) }
  const planes = [out.r, out.g, out.b]
  const clampInt = (v: number) => (v > 2147483647 ? 2147483647 : v < -2147483648 ? -2147483648 : v)
  for (let y = 0; y < dh; y++) {
    const X0 = m[1]! * y + m[2]!
    const Y0 = m[4]! * y + m[5]!
    const W0 = m[7]! * y + m[8]!
    for (let x = 0; x < dw; x++) {
      let W = W0 + m[6]! * x
      W = W ? TAB / W : 0
      const X = roundHalfEven(clampInt((X0 + m[0]! * x) * W))
      const Y = roundHalfEven(clampInt((Y0 + m[3]! * x) * W))
      const ix = (X >> 5) - 1
      const iy = (Y >> 5) - 1
      const fx = (X & 31) * 4
      const fy = (Y & 31) * 4
      const o = y * dw + x
      if (ix >= 0 && iy >= 0 && ix + 3 < sw && iy + 3 < sh) {
        for (let c = 0; c < 3; c++) {
          let acc = 0
          for (let j = 0; j < 4; j++) {
            const p = ((iy + j) * sw + ix) * channels + c
            acc += CUBIC[fy + j]! * (CUBIC[fx]! * src[p]! + CUBIC[fx + 1]! * src[p + channels]! + CUBIC[fx + 2]! * src[p + 2 * channels]! + CUBIC[fx + 3]! * src[p + 3 * channels]!)
          }
          planes[c]![o] = acc < 0 ? 0 : acc > 255 ? 255 : Math.round(acc)
        }
      } else if (ix + 3 >= 0 && iy + 3 >= 0 && ix < sw && iy < sh) {
        for (let c = 0; c < 3; c++) {
          let acc = 0
          for (let j = 0; j < 4; j++) {
            const yy = iy + j
            if (yy < 0 || yy >= sh) continue
            for (let i = 0; i < 4; i++) {
              const xx = ix + i
              if (xx < 0 || xx >= sw) continue
              acc += CUBIC[fy + j]! * CUBIC[fx + i]! * src[(yy * sw + xx) * channels + c]!
            }
          }
          planes[c]![o] = acc < 0 ? 0 : acc > 255 ? 255 : Math.round(acc)
        }
      }
    }
  }
  return out
}

/** One plane of `normalize_illumination`: closing (removes the ink), a wide Gaussian, then divide by that paper-colour estimate. */
function normalizePlane(src: Uint8Array, w: number, h: number): Uint8Array {
  const bg = gaussianBlurU8(closing(src, w, h, ellipseElement(25)), w, h, 15)
  const out = new Uint8Array(w * h)
  for (let i = 0; i < w * h; i++) {
    // float32 arithmetic and truncation, as numpy does it
    const v = Math.fround(Math.fround(src[i]! / Math.max(bg[i]!, 1)) * 245)
    out[i] = v >= 255 ? 255 : v
  }
  return out
}

/** Flatten uneven lighting / shadows: divide by a smooth estimate of the paper colour — port of `postprocess.normalize_illumination`. */
export function normalizeIllumination(p: Planes): Planes {
  const { width, height } = p
  return { width, height, r: normalizePlane(p.r, width, height), g: normalizePlane(p.g, width, height), b: normalizePlane(p.b, width, height) }
}

/** `cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)` (15-bit fixed-point BT.601, as OpenCV 5 computes it). */
export function toGray(p: Planes): Uint8Array {
  const n = p.width * p.height
  const out = new Uint8Array(n)
  for (let i = 0; i < n; i++) out[i] = (p.r[i]! * 9798 + p.g[i]! * 19235 + p.b[i]! * 3735 + 16384) >> 15
  return out
}

/** Planes → interleaved RGBA (opaque), for a canvas. */
export function toRgba(p: Planes): Uint8ClampedArray<ArrayBuffer> {
  const n = p.width * p.height
  const out = new Uint8ClampedArray(new ArrayBuffer(n * 4))
  for (let i = 0, o = 0; i < n; i++, o += 4) {
    out[o] = p.r[i]!
    out[o + 1] = p.g[i]!
    out[o + 2] = p.b[i]!
    out[o + 3] = 255
  }
  return out
}

// ------------------------------------------------------------------ ruled-line table grid

/** `cv2.adaptiveThreshold(gray, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY_INV, block, c)`. */
export function adaptiveThresholdInv(gray: Uint8Array, w: number, h: number, block: number, c: number): Uint8Array {
  const r = block >> 1
  const clamp = (i: number, n: number) => (i < 0 ? 0 : i >= n ? n - 1 : i)
  // box sums with replicated borders, separable
  const rowSum = new Int32Array(w * h)
  for (let y = 0; y < h; y++) {
    const row = y * w
    let s = 0
    for (let i = -r; i <= r; i++) s += gray[row + clamp(i, w)]!
    rowSum[row] = s
    for (let x = 1; x < w; x++) {
      s += gray[row + clamp(x + r, w)]! - gray[row + clamp(x - r - 1, w)]!
      rowSum[row + x] = s
    }
  }
  const out = new Uint8Array(w * h)
  const col = new Int32Array(w)
  for (let i = -r; i <= r; i++) {
    const row = clamp(i, h) * w
    for (let x = 0; x < w; x++) col[x]! += rowSum[row + x]!
  }
  const area = block * block
  for (let y = 0; y < h; y++) {
    if (y > 0) {
      const add = clamp(y + r, h) * w
      const sub = clamp(y - r - 1, h) * w
      for (let x = 0; x < w; x++) col[x]! += rowSum[add + x]! - rowSum[sub + x]!
    }
    const row = y * w
    for (let x = 0; x < w; x++) out[row + x] = gray[row + x]! - Math.round(col[x]! / area) <= -c ? 255 : 0
  }
  return out
}

/** Binary masks of long horizontal and long vertical dark strokes — port of `postprocess.line_masks`. */
export function lineMasks(gray: Uint8Array, w: number, h: number, minLen: number): { hor: Uint8Array; ver: Uint8Array } {
  const binary = adaptiveThresholdInv(gray, w, h, 31, 12)
  const a = minLen >> 1
  const lo = -a
  const hi = minLen - 1 - a
  // opening with a 1-pixel-thick line, exactly as OpenCV applies it (same window for both steps)
  const hor = windowExtreme(windowExtreme(binary, w, h, lo, hi, false, false), w, h, lo, hi, false, true)
  const ver = windowExtreme(windowExtreme(binary, w, h, lo, hi, true, false), w, h, lo, hi, true, true)
  return { hor, ver }
}

const SQUARE3: ElementRow[] = [
  { dy: -1, lo: -1, hi: 1 },
  { dy: 0, lo: -1, hi: 1 },
  { dy: 1, lo: -1, hi: 1 },
]

/** The table is the largest connected set of crossing ruled lines. Returns x0, y0, x1, y1 — port of `find_table_bbox`. */
export function findTableBbox(hor: Uint8Array, ver: Uint8Array, w: number, h: number): [number, number, number, number] {
  const both = new Uint8Array(w * h)
  for (let i = 0; i < both.length; i++) both[i] = hor[i]! | ver[i]!
  const cc = connectedComponents(dilate(both, w, h, SQUARE3), w, h)
  const nHor = new Int32Array(cc.count)
  const nVer = new Int32Array(cc.count)
  for (let i = 0; i < both.length; i++) {
    const l = cc.labels[i]!
    if (!l) continue
    if (hor[i]) nHor[l]!++
    if (ver[i]) nVer[l]!++
  }
  let best: [number, number, number, number] | null = null
  let bestScore = 0
  for (let l = 1; l < cc.count; l++) {
    if (cc.x1[l]! - cc.x0[l]! <= 60 || cc.y1[l]! - cc.y0[l]! <= 60) continue
    const score = Math.min(nHor[l]!, nVer[l]!)
    if (score > bestScore) {
      best = [cc.x0[l]!, cc.y0[l]!, cc.x1[l]!, cc.y1[l]!]
      bestScore = score
    }
  }
  if (!best) throw new CvError('noGrid', 'no ruled table found')
  return best
}

/** 1-D clustering of line coordinates → [weighted mean position, total weight] — port of `cluster_positions`. */
export function clusterPositions(values: readonly number[], weights: readonly number[], tol: number): Array<[number, number]> {
  if (values.length === 0) return []
  const order = values.map((_, i) => i).sort((a, b) => values[a]! - values[b]! || a - b)
  const groups: number[][] = [[order[0]!]]
  for (const i of order.slice(1)) {
    const g = groups[groups.length - 1]!
    if (values[i]! - values[g[g.length - 1]!]! <= tol) g.push(i)
    else groups.push([i])
  }
  return groups.map((g) => {
    let sw = 0
    let sv = 0
    for (const i of g) {
      sw += weights[i]!
      sv += values[i]! * weights[i]!
    }
    return [sv / sw, sw]
  })
}

/** Cluster the line components of a mask into positions along `axis` (0: y of rows, 1: x of columns). */
export function linePositions(mask: Uint8Array, w: number, h: number, axis: 0 | 1, tol: number, minTotal: number): number[] {
  const cc = connectedComponents(mask, w, h)
  const vals: number[] = []
  const wts: number[] = []
  for (let l = 1; l < cc.count; l++) {
    vals.push(axis === 0 ? cc.sumY[l]! / cc.area[l]! : cc.sumX[l]! / cc.area[l]!)
    wts.push(axis === 0 ? cc.x1[l]! - cc.x0[l]! : cc.y1[l]! - cc.y0[l]!)
  }
  return clusterPositions(vals, wts, tol)
    .filter(([, wt]) => wt >= minTotal)
    .map(([p]) => p)
}

/** Fraction of the segment [a, b] at line position `pos` that is covered by the mask — port of `_coverage`. */
export function coverage(mask: Uint8Array, w: number, h: number, pos: number, a: number, b: number, axis: 0 | 1, band = 4): number {
  const across = axis === 0 ? h : w
  const along = axis === 0 ? w : h
  const p0 = Math.max(0, roundHalfEven(pos) - band)
  const p1 = Math.min(across, roundHalfEven(pos) + band + 1)
  a = roundHalfEven(a)
  b = roundHalfEven(b)
  const margin = Math.max(2, Math.floor((b - a) / 8))
  a += margin
  b -= margin
  if (b <= a) return 1
  a = Math.max(0, a)
  b = Math.min(along, b)
  let hit = 0
  for (let i = a; i < b; i++) {
    for (let p = p0; p < p1; p++) {
      if (mask[axis === 0 ? p * w + i : i * w + p]) {
        hit++
        break
      }
    }
  }
  return hit / (b - a)
}

export interface GridCell {
  row: number
  col: number
  rowSpan: number
  colSpan: number
  /** x0, y0, x1, y1 in rectified pixels. */
  bbox: [number, number, number, number]
}

/**
 * Merge elementary grid cells that are not separated by a ruled segment — port of
 * `cells_from_separators`. `hSep[r][c]`: a line below elementary cell (r, c);
 * `vSep[r][c]`: a line to its right. Non-rectangular merges fall back to elementary cells.
 */
export function cellsFromSeparators(xs: readonly number[], ys: readonly number[], hSep: readonly boolean[][], vSep: readonly boolean[][]): GridCell[] {
  const rows = ys.length - 1
  const cols = xs.length - 1
  const parent = Array.from({ length: rows * cols }, (_, i) => i)
  const find = (i: number): number => {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]!]!
      i = parent[i]!
    }
    return i
  }
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      if (c + 1 < cols && !vSep[r]![c]) parent[find(r * cols + c)] = find(r * cols + c + 1)
      if (r + 1 < rows && !hSep[r]![c]) parent[find(r * cols + c)] = find((r + 1) * cols + c)
    }
  const groups = new Map<number, Array<[number, number]>>()
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      const root = find(r * cols + c)
      const g = groups.get(root)
      if (g) g.push([r, c])
      else groups.set(root, [[r, c]])
    }
  const cells: GridCell[] = []
  for (const members of groups.values()) {
    const r0 = Math.min(...members.map((m) => m[0]))
    const r1 = Math.max(...members.map((m) => m[0]))
    const c0 = Math.min(...members.map((m) => m[1]))
    const c1 = Math.max(...members.map((m) => m[1]))
    if ((r1 - r0 + 1) * (c1 - c0 + 1) === members.length) cells.push({ row: r0, col: c0, rowSpan: r1 - r0 + 1, colSpan: c1 - c0 + 1, bbox: [xs[c0]!, ys[r0]!, xs[c1 + 1]!, ys[r1 + 1]!] })
    else for (const [r, c] of members) cells.push({ row: r, col: c, rowSpan: 1, colSpan: 1, bbox: [xs[c]!, ys[r]!, xs[c + 1]!, ys[r + 1]!] })
  }
  return cells.sort((a, b) => a.row - b.row || a.col - b.col)
}

export interface Grid {
  xs: number[]
  ys: number[]
  cells: GridCell[]
  bbox: [number, number, number, number]
}

/** Recover rows, columns and merged cells of a ruled table from its lines — port of `postprocess.detect_table_grid` (no layout region). */
export function detectTableGrid(gray: Uint8Array, w: number, h: number): Grid {
  const minLen = Math.max(40, Math.floor(w / 25))
  const { hor, ver } = lineMasks(gray, w, h, minLen)
  const edge = 10 // the rectified sheet's own border (desk bleeding in) is not a ruled line
  for (const m of [hor, ver]) {
    for (let y = 0; y < h; y++) {
      if (y < edge || y >= h - edge) m.fill(0, y * w, (y + 1) * w)
      else {
        m.fill(0, y * w, y * w + Math.min(edge, w))
        m.fill(0, Math.max(y * w, (y + 1) * w - edge), (y + 1) * w)
      }
    }
  }
  const [x0, y0, x1, y1] = findTableBbox(hor, ver, w, h)
  for (const m of [hor, ver]) {
    for (let y = 0; y < h; y++) {
      if (y < y0 || y >= y1) m.fill(0, y * w, (y + 1) * w)
      else {
        m.fill(0, y * w, y * w + x0)
        m.fill(0, y * w + x1, (y + 1) * w)
      }
    }
  }
  const tol = 7
  const ys = linePositions(hor, w, h, 0, tol, 0.08 * (x1 - x0))
  const xs = linePositions(ver, w, h, 1, tol, 0.08 * (y1 - y0))
  if (xs.length < 2 || ys.length < 2) throw new CvError('noGrid', 'table grid lines not found')
  const rows = ys.length - 1
  const cols = xs.length - 1
  const hSep: boolean[][] = []
  const vSep: boolean[][] = []
  for (let r = 0; r < rows - 1; r++) hSep.push(Array.from({ length: cols }, (_, c) => coverage(hor, w, h, ys[r + 1]!, xs[c]!, xs[c + 1]!, 0) >= 0.5))
  for (let r = 0; r < rows; r++) vSep.push(Array.from({ length: cols - 1 }, (_, c) => coverage(ver, w, h, xs[c + 1]!, ys[r]!, ys[r + 1]!, 1) >= 0.5))
  return { xs, ys, cells: cellsFromSeparators(xs, ys, hSep, vSep), bbox: [x0, y0, x1, y1] }
}
