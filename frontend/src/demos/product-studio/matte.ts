/**
 * Matte post-processing for the on-device ("your own photo") mode — a TypeScript port of the
 * parts of pipelines/product-studio/ps_matte.py that the browser needs. Pure functions over
 * typed arrays; matte.test.ts compares them with the Python output on the repo's samples.
 *
 * Conventions (same as the Python module): alpha is float32 in [0, 1], row-major [h·w];
 * colour is float32 RGB in [0, 1], interleaved [h·w·3]; pixel origin top-left.
 */

export type BBox = readonly [x: number, y: number, width: number, height: number]

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v)

// --- U²-Net input / output ------------------------------------------------------------------

export const U2NET_SIZE = 320
const MEAN = [0.485, 0.456, 0.406] as const
const STD = [0.229, 0.224, 0.225] as const

/**
 * Network input from the 320 × 320 area-resampled photo (interleaved RGB, 0–255):
 * round to 8 bit, divide by the image maximum, ImageNet mean/std, planar NCHW.
 * (Same as rembg and outputs/ondevice-eval/matte/eval_matte.py.)
 */
export function u2netInput(rgb320: ArrayLike<number>, size = U2NET_SIZE): Float32Array {
  const n = size * size
  let max = 0
  for (let i = 0; i < n * 3; i++) {
    const v = Math.round(rgb320[i]!)
    if (v > max) max = v
  }
  max = Math.max(max, 1e-6)
  const out = new Float32Array(3 * n)
  for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) out[c * n + i] = (Math.round(rgb320[i * 3 + c]!) / max - MEAN[c]!) / STD[c]!
  return out
}

/** Min–max normalise the network's first output to [0, 1]. */
export function normalizeMinMax(pred: ArrayLike<number>): Float32Array {
  let lo = Infinity
  let hi = -Infinity
  for (let i = 0; i < pred.length; i++) {
    const v = pred[i]!
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  const k = 1 / Math.max(hi - lo, 1e-6)
  const out = new Float32Array(pred.length)
  for (let i = 0; i < pred.length; i++) out[i] = (pred[i]! - lo) * k
  return out
}

// --- filters --------------------------------------------------------------------------------

/** Mirror without repeating the edge pixel (OpenCV BORDER_REFLECT_101). */
const reflect101 = (i: number, n: number) => {
  if (n === 1) return 0
  while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i
  return i
}
/** Mirror repeating the edge pixel (OpenCV BORDER_REFLECT). */
const reflect = (i: number, n: number) => {
  while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - 1 - i
  return i
}

/** Gaussian blur of a single-channel image, like cv2.GaussianBlur(a, (0, 0), sigma) on float32. */
export function gaussianBlur(a: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const ksize = Math.round(sigma * 8 + 1) | 1
  const r = ksize >> 1
  const kernel = new Float64Array(ksize)
  let sum = 0
  for (let i = 0; i < ksize; i++) {
    kernel[i] = Math.exp(-((i - r) * (i - r)) / (2 * sigma * sigma))
    sum += kernel[i]!
  }
  for (let i = 0; i < ksize; i++) kernel[i]! /= sum
  const tmp = new Float32Array(w * h)
  const out = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    const row = y * w
    for (let x = 0; x < w; x++) {
      let s = 0
      if (x >= r && x < w - r) for (let k = 0; k < ksize; k++) s += kernel[k]! * a[row + x + k - r]!
      else for (let k = 0; k < ksize; k++) s += kernel[k]! * a[row + reflect101(x + k - r, w)]!
      tmp[row + x] = s
    }
  }
  for (let y = 0; y < h; y++) {
    const inside = y >= r && y < h - r
    for (let x = 0; x < w; x++) {
      let s = 0
      if (inside) for (let k = 0; k < ksize; k++) s += kernel[k]! * tmp[(y + k - r) * w + x]!
      else for (let k = 0; k < ksize; k++) s += kernel[k]! * tmp[reflect101(y + k - r, h) * w + x]!
      out[y * w + x] = s
    }
  }
  return out
}

/** Box mean of radius r over an interleaved image, like cv2.blur(x, (2r+1, 2r+1), borderType=BORDER_REFLECT). */
export function boxMean(src: Float32Array, w: number, h: number, r: number, channels = 1): Float32Array {
  const win = 2 * r + 1
  const tmp = new Float32Array(src.length)
  const out = new Float32Array(src.length)
  const acc = new Float64Array(channels)
  // horizontal
  for (let y = 0; y < h; y++) {
    const row = y * w * channels
    acc.fill(0)
    for (let i = -r; i <= r; i++) {
      const p = row + reflect(i, w) * channels
      for (let c = 0; c < channels; c++) acc[c]! += src[p + c]!
    }
    for (let x = 0; x < w; x++) {
      const o = row + x * channels
      for (let c = 0; c < channels; c++) tmp[o + c] = acc[c]! / win
      const add = row + reflect(x + r + 1, w) * channels
      const sub = row + reflect(x - r, w) * channels
      for (let c = 0; c < channels; c++) acc[c]! += src[add + c]! - src[sub + c]!
    }
  }
  // vertical
  const col = new Float64Array(w * channels)
  for (let i = -r; i <= r; i++) {
    const p = reflect(i, h) * w * channels
    for (let j = 0; j < w * channels; j++) col[j]! += tmp[p + j]!
  }
  for (let y = 0; y < h; y++) {
    const o = y * w * channels
    for (let j = 0; j < w * channels; j++) out[o + j] = col[j]! / win
    const add = reflect(y + r + 1, h) * w * channels
    const sub = reflect(y - r, h) * w * channels
    for (let j = 0; j < w * channels; j++) col[j]! += tmp[add + j]! - tmp[sub + j]!
  }
  return out
}

// --- alpha clean-up -------------------------------------------------------------------------

/** Pull the matte edge inwards by roughly `sigma` px and leave a soft ramp (ps_matte.choke). */
export function choke(alpha: Float32Array, w: number, h: number, sigma: number): Float32Array {
  if (sigma <= 0) return alpha
  const soft = gaussianBlur(alpha, w, h, sigma)
  const out = new Float32Array(alpha.length)
  for (let i = 0; i < alpha.length; i++) out[i] = Math.min(alpha[i]!, clamp01((soft[i]! - 0.5) * 2))
  return out
}

/** 8-connected components of a binary mask. Label 0 = background; returns labels and per-label areas. */
export function labelComponents(mask: Uint8Array, w: number, h: number): { labels: Int32Array; areas: number[] } {
  const labels = new Int32Array(w * h)
  const areas = [0]
  const stack = new Int32Array(w * h)
  for (let start = 0; start < w * h; start++) {
    if (!mask[start] || labels[start]) continue
    const label = areas.length
    let top = 0
    let area = 0
    stack[top++] = start
    labels[start] = label
    while (top > 0) {
      const p = stack[--top]!
      area++
      const px = p % w
      const py = (p - px) / w
      for (let dy = -1; dy <= 1; dy++) {
        const y = py + dy
        if (y < 0 || y >= h) continue
        for (let dx = -1; dx <= 1; dx++) {
          const x = px + dx
          if (x < 0 || x >= w) continue
          const q = y * w + x
          if (mask[q] && !labels[q]) {
            labels[q] = label
            stack[top++] = q
          }
        }
      }
    }
    areas.push(area)
  }
  return { labels, areas }
}

/** Snap near-0 / near-1 values and drop small detached islands (ps_matte.clean_alpha). */
export function cleanAlpha(alpha: Float32Array, w: number, h: number, lo = 0.02, hi = 0.985, keepFrac = 0.02): Float32Array {
  const a = new Float32Array(alpha.length)
  const solid = new Uint8Array(alpha.length)
  const any = new Uint8Array(alpha.length)
  for (let i = 0; i < alpha.length; i++) {
    const v = alpha[i]!
    const s = v < lo ? 0 : v > hi ? 1 : v
    a[i] = s
    solid[i] = s > 0.5 ? 1 : 0
    any[i] = s > 0 ? 1 : 0
  }
  const cc = labelComponents(solid, w, h)
  if (cc.areas.length <= 1) return a
  let largest = 0
  for (let l = 1; l < cc.areas.length; l++) largest = Math.max(largest, cc.areas[l]!)
  // soft pixels survive only when their blob (alpha > 0) touches a kept component
  const blobs = labelComponents(any, w, h)
  const ok = new Uint8Array(blobs.areas.length)
  for (let i = 0; i < a.length; i++) {
    const l = cc.labels[i]!
    if (l && cc.areas[l]! >= keepFrac * largest) ok[blobs.labels[i]!] = 1
  }
  ok[0] = 0
  for (let i = 0; i < a.length; i++) if (!ok[blobs.labels[i]!]) a[i] = 0
  return a
}

/** Tight [x, y, width, height] of pixels with alpha > thresh, or null when empty. */
export function alphaBbox(alpha: Float32Array, w: number, h: number, thresh = 0.02): BBox | null {
  let x0 = w
  let x1 = -1
  let y0 = h
  let y1 = -1
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if (alpha[y * w + x]! > thresh) {
        if (x < x0) x0 = x
        if (x > x1) x1 = x
        if (y < y0) y0 = y
        if (y > y1) y1 = y
      }
  return x1 < 0 ? null : [x0, y0, x1 - x0 + 1, y1 - y0 + 1]
}

export function padBbox(bbox: BBox, pad: number, w: number, h: number): BBox {
  const [x, y, bw, bh] = bbox
  const x0 = Math.max(0, x - pad)
  const y0 = Math.max(0, y - pad)
  return [x0, y0, Math.min(w, x + bw + pad) - x0, Math.min(h, y + bh + pad) - y0]
}

// --- edge colour decontamination ------------------------------------------------------------

function blurFusionStep(image: Float32Array, fg: Float32Array, bg: Float32Array, alpha: Float32Array, w: number, h: number, r: number): { f: Float32Array; b: Float32Array } {
  const n = w * h
  const fa = new Float32Array(n * 3)
  const ba = new Float32Array(n * 3)
  for (let i = 0; i < n; i++) {
    const a = alpha[i]!
    for (let c = 0; c < 3; c++) {
      fa[i * 3 + c] = fg[i * 3 + c]! * a
      ba[i * 3 + c] = bg[i * 3 + c]! * (1 - a)
    }
  }
  const blurredA = boxMean(alpha, w, h, r)
  const blurredF = boxMean(fa, w, h, r, 3)
  const blurredB = boxMean(ba, w, h, r, 3)
  const f = new Float32Array(n * 3)
  for (let i = 0; i < n; i++) {
    const a = alpha[i]!
    const ma = blurredA[i]!
    for (let c = 0; c < 3; c++) {
      const j = i * 3 + c
      const mf = blurredF[j]! / (ma + 1e-5)
      const mb = blurredB[j]! / (1 - ma + 1e-5)
      blurredB[j] = mb
      f[j] = clamp01(mf + a * (image[j]! - a * mf - (1 - a) * mb))
    }
  }
  return { f, b: blurredB }
}

/** Foreground colour by two passes of Blur Fusion (Forte & Pitié, ICIP 2021) — ps_matte.estimate_foreground. */
export function estimateForeground(image: Float32Array, alpha: Float32Array, w: number, h: number, fine = 6): Float32Array {
  // Python's round() rounds half to even; so does this
  const radius = Math.max(8, roundHalfEven(0.045 * Math.max(w, h)))
  const first = blurFusionStep(image, image, image, alpha, w, h, radius)
  return blurFusionStep(image, first.f, first.b, alpha, w, h, fine).f
}

/** Cut-out colour: the photo's own pixels where the matte is opaque, the estimated foreground on the edge ramp. */
export function decontaminate(image: Float32Array, alpha: Float32Array, w: number, h: number, opaque = 0.985): Float32Array {
  const f = estimateForeground(image, alpha, w, h)
  for (let i = 0; i < w * h; i++)
    if (alpha[i]! >= opaque) {
      f[i * 3] = image[i * 3]!
      f[i * 3 + 1] = image[i * 3 + 1]!
      f[i * 3 + 2] = image[i * 3 + 2]!
    }
  return f
}

// --- geometry for the compositor ------------------------------------------------------------

export function roundHalfEven(v: number): number {
  const f = Math.floor(v)
  const d = v - f
  if (d < 0.5) return f
  if (d > 0.5) return f + 1
  return f % 2 === 0 ? f : f + 1
}

const round4 = (v: number) => Math.round(v * 1e4) / 1e4

/** Lowest opaque point per column band as a fraction of the height (ps_matte.contact_line). */
export function contactLine(alpha: Float32Array, w: number, h: number, n = 48, thresh = 0.5): Array<number | null> {
  // row index + 1 of the lowest opaque pixel per column, 0 = empty column
  const lowest = new Int32Array(w)
  for (let x = 0; x < w; x++)
    for (let y = h - 1; y >= 0; y--)
      if (alpha[y * w + x]! > thresh) {
        lowest[x] = y + 1
        break
      }
  const out: Array<number | null> = []
  for (let i = 0; i < n; i++) {
    const a = roundHalfEven((i * w) / n)
    const b = Math.max(a + 1, roundHalfEven(((i + 1) * w) / n))
    let best = 0
    for (let x = a; x < b && x < w; x++) best = Math.max(best, lowest[x]!)
    out.push(best === 0 ? null : round4(best / h))
  }
  return out
}

type Pt = [number, number]
const cross = (o: Pt, a: Pt, b: Pt) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

/** Area of a polygon (absolute). */
export function polygonArea(pts: ReadonlyArray<readonly [number, number]>): number {
  let s = 0
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i]!
    const b = pts[(i + 1) % pts.length]!
    s += a[0] * b[1] - b[0] * a[1]
  }
  return Math.abs(s) / 2
}

/**
 * Convex hull of the object as [[x, y], …] in fractions of the width / height
 * (ps_matte.convex_hull). Each pixel contributes its four corners, so the hull encloses the
 * pixels. More than `maxPoints` vertices are reduced by repeatedly dropping the vertex that
 * changes the area least (the Python code uses Douglas–Peucker; both stay within a pixel or
 * two of the true hull).
 */
export function convexHull(alpha: Float32Array, w: number, h: number, thresh = 0.5, maxPoints = 40): Array<[number, number]> {
  // only the first and last opaque pixel of each row can be on the hull
  const pts: Pt[] = []
  let count = 0
  for (let y = 0; y < h; y++) {
    let x0 = -1
    let x1 = -1
    for (let x = 0; x < w; x++)
      if (alpha[y * w + x]! > thresh) {
        if (x0 < 0) x0 = x
        x1 = x
        count++
      }
    if (x0 >= 0) pts.push([x0, y], [x0, y + 1], [x1 + 1, y], [x1 + 1, y + 1])
  }
  if (count < 3) return []
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1])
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
  const hull = [...lower.slice(0, -1), ...upper.slice(0, -1)]
  while (hull.length > maxPoints) {
    let best = 0
    let bestArea = Infinity
    for (let i = 0; i < hull.length; i++) {
      const area = Math.abs(cross(hull[(i + hull.length - 1) % hull.length]!, hull[i]!, hull[(i + 1) % hull.length]!))
      if (area < bestArea) {
        bestArea = area
        best = i
      }
    }
    hull.splice(best, 1)
  }
  return hull.map(([x, y]) => [round4(x / w), round4(y / h)])
}

// --- the whole clean-up ---------------------------------------------------------------------

export interface CutoutConfig {
  /** Choke radius in px at working resolution. */
  chokeSigma: number
  /** Transparent margin around the tight bbox, px. */
  pad: number
  contactBands: number
}

export interface CutoutResult {
  /** [x, y, width, height] of the cut-out rectangle in the working image. */
  bbox: BBox
  /** RGBA, straight alpha, bbox-sized. */
  rgba: Uint8ClampedArray<ArrayBuffer>
  contact: Array<number | null>
  hull: Array<[number, number]>
  /** Share of the frame covered by the product (alpha > 0.5). */
  coverage: number
}

/**
 * Matte → cut-out (the browser's version of `cut_out` in pipelines/product-studio/pipeline.py):
 * choke, clean, bbox, edge decontamination, crop, contact line, hull. Returns null when the
 * matte is empty. `rgba` is the working photo (RGBA 0–255), `alpha` the matte at the same size.
 */
export function cutOut(rgba: ArrayLike<number>, alpha: Float32Array, w: number, h: number, cfg: CutoutConfig): CutoutResult | null {
  const a = cleanAlpha(choke(alpha, w, h, cfg.chokeSigma), w, h)
  const tight = alphaBbox(a, w, h)
  if (!tight) return null
  const n = w * h
  const image = new Float32Array(n * 3)
  let solid = 0
  for (let i = 0; i < n; i++) {
    image[i * 3] = rgba[i * 4]! / 255
    image[i * 3 + 1] = rgba[i * 4 + 1]! / 255
    image[i * 3 + 2] = rgba[i * 4 + 2]! / 255
    if (a[i]! > 0.5) solid++
  }
  const fg = decontaminate(image, a, w, h)
  const bbox = padBbox(tight, cfg.pad, w, h)
  const [bx, by, bw, bh] = bbox
  const out = new Uint8ClampedArray(bw * bh * 4)
  const cropped = new Float32Array(bw * bh)
  for (let y = 0; y < bh; y++)
    for (let x = 0; x < bw; x++) {
      const s = (by + y) * w + bx + x
      const d = y * bw + x
      const av = a[s]!
      cropped[d] = av
      out[d * 4] = Math.floor(fg[s * 3]! * 255 + 0.5)
      out[d * 4 + 1] = Math.floor(fg[s * 3 + 1]! * 255 + 0.5)
      out[d * 4 + 2] = Math.floor(fg[s * 3 + 2]! * 255 + 0.5)
      out[d * 4 + 3] = Math.floor(av * 255 + 0.5)
    }
  return { bbox, rgba: out, contact: contactLine(cropped, bw, bh, cfg.contactBands), hull: convexHull(cropped, bw, bh), coverage: solid / n }
}
