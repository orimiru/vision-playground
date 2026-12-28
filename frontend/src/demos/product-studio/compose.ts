/**
 * Pure layout / transform / shadow maths for Product Studio. No DOM, no canvas.
 *
 * Coordinates: canvas pixels, origin top-left, y down. Angles in degrees, clockwise on
 * screen (because y points down). An affine matrix is [a, b, c, d, e, f] exactly as in
 * CanvasRenderingContext2D.setTransform: x' = a·x + c·y + e, y' = b·x + d·y + f.
 */

export type Mat = readonly [number, number, number, number, number, number]
export interface Size {
  width: number
  height: number
}
export interface Point {
  x: number
  y: number
}

export const ASPECTS = { '1:1': 1, '4:5': 4 / 5, '3:4': 3 / 4, '16:9': 16 / 9 } as const
export type AspectId = keyof typeof ASPECTS
export const ASPECT_IDS = Object.keys(ASPECTS) as AspectId[]

export const EXPORT_LONG_SIDE = 1600

/** Pixel size of an image with the given aspect (width / height) and long side. */
export function sizeForAspect(aspect: number, longSide: number): Size {
  return aspect >= 1 ? { width: longSide, height: Math.round(longSide / aspect) } : { width: Math.round(longSide * aspect), height: longSide }
}

/** Largest box of the given aspect that fits into availWidth × maxHeight (CSS pixels). */
export function fitBox(aspect: number, availWidth: number, maxHeight: number): Size {
  const width = Math.min(availWidth, maxHeight * aspect)
  return { width, height: width / aspect }
}

/** Backing-store size for the preview: CSS size × device pixel ratio, capped to keep phones smooth. */
export function previewSize(css: Size, dpr: number, maxLongSide = 1400): Size {
  const k = Math.min(Math.max(1, dpr), 2, maxLongSide / Math.max(css.width, css.height, 1))
  return { width: Math.max(1, Math.round(css.width * k)), height: Math.max(1, Math.round(css.height * k)) }
}

// --- placement -----------------------------------------------------------------------

/** Where the product sits. x, y: its centre as fractions of the canvas width / height.
 *  size: the product's long side as a fraction of the canvas' short side. rotation: degrees. */
export interface Placement {
  x: number
  y: number
  size: number
  rotation: number
}

export const SIZE_MIN = 0.2
export const SIZE_MAX = 1.5
export const DEFAULT_PLACEMENT: Placement = { x: 0.5, y: 0.53, size: 0.62, rotation: 0 }

export function clampPlacement(p: Placement): Placement {
  const c = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
  // the centre may leave the frame a little, never completely
  return { x: c(p.x, -0.1, 1.1), y: c(p.y, -0.1, 1.1), size: c(p.size, SIZE_MIN, SIZE_MAX), rotation: c(p.rotation, -180, 180) }
}

export function multiply(m: Mat, n: Mat): Mat {
  // apply n first, then m
  return [
    m[0] * n[0] + m[2] * n[1],
    m[1] * n[0] + m[3] * n[1],
    m[0] * n[2] + m[2] * n[3],
    m[1] * n[2] + m[3] * n[3],
    m[0] * n[4] + m[2] * n[5] + m[4],
    m[1] * n[4] + m[3] * n[5] + m[5],
  ]
}

export function apply(m: Mat, x: number, y: number): Point {
  return { x: m[0] * x + m[2] * y + m[4], y: m[1] * x + m[3] * y + m[5] }
}

export function invert(m: Mat): Mat {
  const det = m[0] * m[3] - m[1] * m[2]
  if (Math.abs(det) < 1e-12) throw new Error('singular matrix')
  const a = m[3] / det
  const b = -m[1] / det
  const c = -m[2] / det
  const d = m[0] / det
  return [a, b, c, d, -(a * m[4] + c * m[5]), -(b * m[4] + d * m[5])]
}

export function scaleMat(k: number): Mat {
  return [k, 0, 0, k, 0, 0]
}

/** Canvas pixels per cut-out pixel. */
export function productScale(p: Placement, cutout: Size, canvas: Size): number {
  return (p.size * Math.min(canvas.width, canvas.height)) / Math.max(cutout.width, cutout.height)
}

/** Maps cut-out pixel coordinates to canvas pixels: scale, rotate about the cut-out centre, move. */
export function productMatrix(p: Placement, cutout: Size, canvas: Size): Mat {
  const s = productScale(p, cutout, canvas)
  const t = (p.rotation * Math.PI) / 180
  const cos = Math.cos(t) * s
  const sin = Math.sin(t) * s
  const cx = p.x * canvas.width
  const cy = p.y * canvas.height
  const hw = cutout.width / 2
  const hh = cutout.height / 2
  return [cos, sin, -sin, cos, cx - cos * hw + sin * hh, cy - sin * hw - cos * hh]
}

/** Move by a drag of (dx, dy) canvas pixels. */
export function dragPlacement(p: Placement, dx: number, dy: number, canvas: Size): Placement {
  return clampPlacement({ ...p, x: p.x + dx / canvas.width, y: p.y + dy / canvas.height })
}

/** Pinch: scale by the ratio of finger distances. */
export function pinchPlacement(p: Placement, startSize: number, startDist: number, dist: number): Placement {
  if (startDist <= 0) return p
  return clampPlacement({ ...p, size: startSize * (dist / startDist) })
}

// --- hit testing -----------------------------------------------------------------

export function pointInPolygon(x: number, y: number, poly: readonly Point[]): boolean {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i]!
    const b = poly[j]!
    if (a.y > y !== b.y > y && x < ((b.x - a.x) * (y - a.y)) / (b.y - a.y) + a.x) inside = !inside
  }
  return inside
}

function distToSegment(x: number, y: number, a: Point, b: Point): number {
  const dx = b.x - a.x
  const dy = b.y - a.y
  const len2 = dx * dx + dy * dy
  const t = len2 === 0 ? 0 : Math.min(1, Math.max(0, ((x - a.x) * dx + (y - a.y) * dy) / len2))
  return Math.hypot(x - (a.x + t * dx), y - (a.y + t * dy))
}

/** Outline points (fractions of the cut-out size) → canvas pixels. */
export function toCanvas(m: Mat, pts: ReadonlyArray<readonly [number, number]>, cutout: Size): Point[] {
  return pts.map(([x, y]) => apply(m, x * cutout.width, y * cutout.height))
}

/** Is the canvas point on the product (its convex hull), within `slop` pixels? */
export function hitTest(m: Mat, hull: ReadonlyArray<readonly [number, number]>, cutout: Size, x: number, y: number, slop = 0): boolean {
  const outline: ReadonlyArray<readonly [number, number]> =
    hull.length >= 3
      ? hull
      : [
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 1],
        ]
  const poly = toCanvas(m, outline, cutout)
  if (pointInPolygon(x, y, poly)) return true
  if (slop <= 0) return false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) if (distToSegment(x, y, poly[i]!, poly[j]!) <= slop) return true
  return false
}

// --- shadow ------------------------------------------------------------------------

/** strength 0–1 (opacity), angle: the direction the shadow falls in degrees (0 = right,
 *  90 = towards the viewer / down, 180 = left, 270 = away / up), blur 0–1. */
export interface Shadow {
  strength: number
  angle: number
  blur: number
}
export const DEFAULT_SHADOW: Shadow = { strength: 0.55, angle: 328, blur: 0.4 }
/** Length of the cast shadow relative to the object's height. */
export const SHADOW_LENGTH = 0.6

/** Where the tip of an object of the given height lands, relative to its foot. */
export function shadowOffset(angleDeg: number, height: number, length = SHADOW_LENGTH): Point {
  const t = (angleDeg * Math.PI) / 180
  return { x: Math.cos(t) * height * length, y: Math.sin(t) * height * length }
}

/**
 * Affine map that lays an upright silhouette onto the ground: a point `h` above the
 * ground line y = groundY goes to the ground point shifted by shadowOffset(angle, h).
 * Points on the ground line stay where they are, so the shadow stays attached to the foot.
 */
export function castShadowMatrix(groundY: number, angleDeg: number, length = SHADOW_LENGTH): Mat {
  const o = shadowOffset(angleDeg, 1, length)
  // never collapse to a line: keep a sliver so the shadow fades instead of popping
  const ky = Math.abs(o.y) < 0.04 ? (o.y < 0 ? -0.04 : 0.04) : o.y
  return [1, 0, -o.x, -ky, o.x * groundY, groundY * (1 + ky)]
}

export interface Ground {
  /** Canvas y of the lowest point of the product. */
  y: number
  /** Canvas x range that touches the ground. */
  left: number
  right: number
}

/**
 * Where the placed product meets the ground: the lowest outline point after the transform,
 * and the horizontal extent of the outline points within `tol` × (product height) of it.
 * `outline` should hold the per-column lowest points (contact line) plus the hull, so it
 * works for any rotation.
 */
export function groundContact(m: Mat, outline: ReadonlyArray<readonly [number, number]>, cutout: Size, tol = 0.035): Ground {
  const pts = toCanvas(
    m,
    outline.length
      ? outline
      : [
          [0, 1],
          [1, 1],
        ],
    cutout,
  )
  let top = Infinity
  let y = -Infinity
  for (const p of pts) {
    top = Math.min(top, p.y)
    y = Math.max(y, p.y)
  }
  const limit = y - Math.max(1e-6, tol * (y - top))
  let left = Infinity
  let right = -Infinity
  for (const p of pts) {
    if (p.y >= limit) {
      left = Math.min(left, p.x)
      right = Math.max(right, p.x)
    }
  }
  return { y, left, right }
}

/** Contact-line samples (lowest opaque point per band) → outline points at band centres. */
export function contactPoints(contact: ReadonlyArray<number | null>): Array<[number, number]> {
  const out: Array<[number, number]> = []
  contact.forEach((v, i) => {
    if (v === null) return
    // both band edges, so the footprint spans the full band width
    out.push([i / contact.length, v], [(i + 1) / contact.length, v])
  })
  return out
}

/** Blur radius in canvas pixels for a blur setting of 0–1 (relative to the canvas short side). */
export function blurRadius(blur: number, canvas: Size): number {
  return (0.004 + 0.05 * blur) * Math.min(canvas.width, canvas.height)
}

// --- blur (runs on a small alpha buffer; identical in every browser) -------------------------

/** In-place separable box blur of a single-channel buffer, `passes` times (3 ≈ Gaussian). */
export function boxBlur(data: Float32Array, width: number, height: number, radius: number, passes = 3): Float32Array {
  const r = Math.round(radius)
  if (r < 1) return data
  const tmp = new Float32Array(data.length)
  const win = 2 * r + 1
  for (let p = 0; p < passes; p++) {
    // horizontal: data → tmp
    for (let y = 0; y < height; y++) {
      const o = y * width
      let acc = 0
      for (let x = -r; x <= r; x++) acc += x >= 0 && x < width ? data[o + x]! : 0
      for (let x = 0; x < width; x++) {
        tmp[o + x] = acc / win
        const add = x + r + 1
        const sub = x - r
        acc += (add < width ? data[o + add]! : 0) - (sub >= 0 ? data[o + sub]! : 0)
      }
    }
    // vertical: tmp → data
    for (let x = 0; x < width; x++) {
      let acc = 0
      for (let y = -r; y <= r; y++) acc += y >= 0 && y < height ? tmp[y * width + x]! : 0
      for (let y = 0; y < height; y++) {
        data[y * width + x] = acc / win
        const add = y + r + 1
        const sub = y - r
        acc += (add < height ? tmp[add * width + x]! : 0) - (sub >= 0 ? tmp[sub * width + x]! : 0)
      }
    }
  }
  return data
}

/** Scale of the low-resolution shadow buffer: small enough to blur cheaply, fine enough that
 *  the blur radius is still at least ~1.5 buffer pixels. */
export function shadowBufferScale(canvas: Size, blurPx: number, maxLongSide = 360): number {
  const long = Math.max(canvas.width, canvas.height)
  const byBlur = 1.5 / Math.max(blurPx, 0.5)
  return Math.min(1, Math.max(maxLongSide / long, Math.min(byBlur, 720 / long)))
}

// --- export ------------------------------------------------------------------------

export type ExportFormat = 'png' | 'webp'
export const MIME: Record<ExportFormat, string> = { png: 'image/png', webp: 'image/webp' }

/** What a blob returned by canvas.toBlob really is — browsers without a WebP encoder
 *  silently return PNG, and the file must not be mislabelled. */
export function actualFormat(requested: ExportFormat, blobType: string): ExportFormat {
  return requested === 'webp' && blobType === MIME.webp ? 'webp' : 'png'
}

export function exportFilename(sampleId: string, aspect: AspectId, format: ExportFormat): string {
  return `orimiru-product-studio-${sampleId}-${aspect.replace(':', 'x')}.${format}`
}
