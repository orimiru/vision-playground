/**
 * Pure measurement geometry. Mirrors pipelines/measure-anything/ma_geometry.py one to one
 * (same functions, same test numbers in geometry.test.ts / tests/test_measure_anything.py).
 *
 * Image coordinates are continuous: origin at the top-left corner of the image, x right,
 * y down, the centre of pixel (col, row) is (col + 0.5, row + 0.5).
 * Camera frame: x right, y down, z forward.
 */
export type Vec2 = readonly [number, number]
export type Vec3 = readonly [number, number, number]

export interface Intrinsics {
  fx: number
  fy: number
  cx: number
  cy: number
}

/** Map an image point through a 3x3 row-major homography; null for points at infinity. */
export function applyHomography(h: ArrayLike<number>, x: number, y: number): Vec2 | null {
  const w = h[6]! * x + h[7]! * y + h[8]!
  if (Math.abs(w) <= 1e-12) return null
  return [(h[0]! * x + h[1]! * y + h[2]!) / w, (h[3]! * x + h[4]! * y + h[5]!) / w]
}

export function distance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0
  for (let i = 0; i < a.length; i++) s += (a[i]! - b[i]!) ** 2
  return Math.sqrt(s)
}

export function polylineLength(pts: ReadonlyArray<ArrayLike<number>>): number {
  let s = 0
  for (let i = 1; i < pts.length; i++) s += distance(pts[i - 1]!, pts[i]!)
  return s
}

/**
 * Shoelace formula. Positive when the vertices run counter-clockwise in a y-up frame
 * (clockwise as drawn on a y-down image).
 */
export function polygonAreaSigned(pts: ReadonlyArray<ArrayLike<number>>): number {
  if (pts.length < 3) return 0
  let s = 0
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i]!
    const b = pts[(i + 1) % pts.length]!
    s += a[0]! * b[1]! - b[0]! * a[1]!
  }
  return s / 2
}

export function polygonArea(pts: ReadonlyArray<ArrayLike<number>>): number {
  return Math.abs(polygonAreaSigned(pts))
}

/**
 * Area of a 3-D polygon (Newell's method) and its non-planarity: the largest distance of
 * a vertex from the plane through the centroid with the Newell normal. The area only
 * means something when the deviation is small — check with isPlanarEnough.
 */
export function polygon3dArea(pts: ReadonlyArray<ArrayLike<number>>): { area: number; deviation: number } {
  if (pts.length < 3) return { area: 0, deviation: 0 }
  let nx = 0
  let ny = 0
  let nz = 0
  const c = [0, 0, 0]
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i]!
    const b = pts[(i + 1) % pts.length]!
    nx += a[1]! * b[2]! - a[2]! * b[1]!
    ny += a[2]! * b[0]! - a[0]! * b[2]!
    nz += a[0]! * b[1]! - a[1]! * b[0]!
    for (let k = 0; k < 3; k++) c[k]! += a[k]! / pts.length
  }
  const area = Math.hypot(nx, ny, nz) / 2
  if (area === 0) return { area: 0, deviation: 0 }
  let deviation = 0
  for (const p of pts) {
    const d = Math.abs(((p[0]! - c[0]!) * nx + (p[1]! - c[1]!) * ny + (p[2]! - c[2]!) * nz) / (2 * area))
    if (d > deviation) deviation = d
  }
  return { area, deviation }
}

export const PLANARITY_TOLERANCE = 0.05

/** Vertices may leave their common plane by at most 5 % of sqrt(area). */
export function isPlanarEnough(area: number, deviation: number): boolean {
  return area > 0 && deviation <= PLANARITY_TOLERANCE * Math.sqrt(area)
}

/** Even-odd rule; points exactly on an edge may fall either way. */
export function pointInPolygon(p: ArrayLike<number>, poly: ReadonlyArray<ArrayLike<number>>): boolean {
  const x = p[0]!
  const y = p[1]!
  let inside = false
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = [poly[i]![0]!, poly[i]![1]!]
    const j = (i + 1) % poly.length
    const [x2, y2] = [poly[j]![0]!, poly[j]![1]!]
    if (y1 > y !== y2 > y && x < ((x2 - x1) * (y - y1)) / (y2 - y1) + x1) inside = !inside
  }
  return inside
}

/** Intrinsics (continuous convention) after resizing the image by (sx, sy). */
export function scaleIntrinsics(k: Intrinsics, sx: number, sy: number): Intrinsics {
  return { fx: k.fx * sx, fy: k.fy * sy, cx: k.cx * sx, cy: k.cy * sy }
}

/** Continuous image point + depth along the optical axis -> camera-frame point. */
export function backproject(x: number, y: number, z: number, k: Intrinsics): Vec3 {
  return [((x - k.cx) * z) / k.fx, ((y - k.cy) * z) / k.fy, z]
}

export const DEPTH_WINDOW_RADIUS = 2 // 5x5
export const DEPTH_MIN_VALID_FRACTION = 0.5

/**
 * Depth at a continuous image point, in the units of `depth` (row-major, 0 = missing).
 * Returns null when the point is outside the map, when the pixel under the point has no
 * measurement, or when fewer than `minValidFraction` of the (2r+1)² window is valid (cells
 * outside the map count as missing). Otherwise the median of the valid values in the
 * window. Missing pixels are never filled in or interpolated.
 */
export function robustDepth(
  depth: ArrayLike<number>,
  width: number,
  height: number,
  x: number,
  y: number,
  radius = DEPTH_WINDOW_RADIUS,
  minValidFraction = DEPTH_MIN_VALID_FRACTION,
): number | null {
  const col = Math.floor(x)
  const row = Math.floor(y)
  if (!(col >= 0 && col < width && row >= 0 && row < height) || depth[row * width + col] === 0) return null
  const valid: number[] = []
  for (let r = Math.max(0, row - radius); r <= Math.min(height - 1, row + radius); r++)
    for (let c = Math.max(0, col - radius); c <= Math.min(width - 1, col + radius); c++) {
      const d = depth[r * width + c]!
      if (d > 0) valid.push(d)
    }
  if (valid.length < minValidFraction * (2 * radius + 1) ** 2) return null
  valid.sort((a, b) => a - b)
  const mid = valid.length >> 1
  return valid.length % 2 ? valid[mid]! : (valid[mid - 1]! + valid[mid]!) / 2
}
