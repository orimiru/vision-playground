/**
 * Fill-rate maths on a height map. Mirrors pipelines/load-rate/lr_geometry.py
 * (occupied_volume, volume_fill, floor_fill) and is tested with the same numbers.
 *
 * Height maps are Uint16 millimetres above the load floor, row-major [ny, nx]; cell (j, i)
 * covers x in [i·cell, (i+1)·cell), y in [j·cell, (j+1)·cell) of the container frame
 * (origin at a floor corner, x along the length, y along the width, z up, metres).
 */

export type Mode = 'volume' | 'floor'

/** m³ under the height map, counting nothing above the height limit. */
export function occupiedVolume(heightMm: ArrayLike<number>, cellM: number, limitM: number): number {
  const lim = limitM * 1000
  let sum = 0
  for (let i = 0; i < heightMm.length; i++) sum += Math.min(heightMm[i]!, lim)
  return (sum / 1000) * cellM * cellM
}

/** Occupied volume / (floor area × height limit), 0..1. */
export function volumeFill(heightMm: ArrayLike<number>, cellM: number, limitM: number): number {
  if (heightMm.length === 0 || limitM <= 0) return 0
  return occupiedVolume(heightMm, cellM, limitM) / (heightMm.length * cellM * cellM * limitM)
}

/** Share of floor cells with something taller than the threshold on them, 0..1. */
export function floorFill(heightMm: ArrayLike<number>, thresholdM: number): number {
  if (heightMm.length === 0) return 0
  const thr = thresholdM * 1000
  let n = 0
  for (let i = 0; i < heightMm.length; i++) if (heightMm[i]! > thr) n++
  return n / heightMm.length
}

export interface FillResult {
  /** 0..1 */
  fill: number
  /** m³ (volume mode) or m² (floor mode) in use. */
  used: number
  /** m³ or m² still free. */
  free: number
  capacity: number
}

export function fillResult(heightMm: ArrayLike<number>, cellM: number, mode: Mode, limitM: number, thresholdM: number): FillResult {
  const area = heightMm.length * cellM * cellM
  if (mode === 'volume') {
    const capacity = area * limitM
    const used = occupiedVolume(heightMm, cellM, limitM)
    return { fill: capacity > 0 ? used / capacity : 0, used, free: Math.max(0, capacity - used), capacity }
  }
  const fill = floorFill(heightMm, thresholdM)
  return { fill, used: fill * area, free: (1 - fill) * area, capacity: area }
}

/** Percentage points between an estimate and the truth (both 0..1). */
export const errorPoints = (estimate: number, truth: number) => (estimate - truth) * 100

/** How many reference boxes the free volume equals — by volume only, not a packing plan. */
export function boxesByVolume(freeM3: number, box: readonly [number, number, number]): number {
  const v = box[0] * box[1] * box[2]
  return v > 0 ? Math.max(0, Math.floor(freeM3 / v + 1e-9)) : 0
}

/** Share of cells some camera measured directly. */
export function seenShare(seen: ArrayLike<number>): number {
  if (seen.length === 0) return 0
  let n = 0
  for (let i = 0; i < seen.length; i++) if (seen[i]) n++
  return n / seen.length
}

// ---------------------------------------------------------------- projection and picking

/** [u, v] pixel of a container-frame point under the 3x4 row-major projection, or null behind the camera. */
export function projectPoint(p: ArrayLike<number>, x: number, y: number, z: number): [number, number] | null {
  const w = p[8]! * x + p[9]! * y + p[10]! * z + p[11]!
  if (w <= 1e-9) return null
  return [(p[0]! * x + p[1]! * y + p[2]! * z + p[3]!) / w, (p[4]! * x + p[5]! * y + p[6]! * z + p[7]!) / w]
}

/** The 12 edges of the box [0, L] × [0, W] × [0, H] as pixel segments; edges behind the camera are dropped. */
export function containerEdges(p: ArrayLike<number>, length: number, width: number, height: number) {
  const c = (i: number): [number, number, number] => [i & 1 ? length : 0, i & 2 ? width : 0, i & 4 ? height : 0]
  const pairs: Array<[number, number, 'floor' | 'side' | 'top']> = [
    [0, 1, 'floor'], [1, 3, 'floor'], [3, 2, 'floor'], [2, 0, 'floor'],
    [0, 4, 'side'], [1, 5, 'side'], [2, 6, 'side'], [3, 7, 'side'],
    [4, 5, 'top'], [5, 7, 'top'], [7, 6, 'top'], [6, 4, 'top'],
  ]
  const out: Array<{ a: [number, number]; b: [number, number]; kind: 'floor' | 'side' | 'top' }> = []
  for (const [i, j, kind] of pairs) {
    const a = projectPoint(p, ...c(i))
    const b = projectPoint(p, ...c(j))
    if (a && b) out.push({ a, b, kind })
  }
  return out
}

/** Even-odd point-in-polygon for a flat [x0, y0, x1, y1, ...] outline. */
export function pointInPolygon(poly: ArrayLike<number>, x: number, y: number): boolean {
  let inside = false
  const n = poly.length >> 1
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[2 * i]!
    const yi = poly[2 * i + 1]!
    const xj = poly[2 * j]!
    const yj = poly[2 * j + 1]!
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

export function polygonArea(poly: ArrayLike<number>): number {
  let s = 0
  const n = poly.length >> 1
  for (let i = 0, j = n - 1; i < n; j = i++) s += poly[2 * j]! * poly[2 * i + 1]! - poly[2 * i]! * poly[2 * j + 1]!
  return Math.abs(s) / 2
}

/** Index of the smallest region whose outline contains the point, or null. */
export function pickRegion(polygons: ReadonlyArray<ArrayLike<number>>, x: number, y: number): number | null {
  let best: number | null = null
  let bestArea = Infinity
  polygons.forEach((poly, i) => {
    if (!pointInPolygon(poly, x, y)) return
    const a = polygonArea(poly)
    if (a < bestArea) {
      best = i
      bestArea = a
    }
  })
  return best
}

export interface Rect {
  cx: number
  cy: number
  l: number
  w: number
  yaw: number
}

/** Corners of a rotated rectangle in the floor plane, counter-clockwise (same as lr_geometry.rectangle_corners). */
export function rectCorners(r: Rect): Array<[number, number]> {
  const c = Math.cos(r.yaw)
  const s = Math.sin(r.yaw)
  const local: Array<[number, number]> = [[-r.l / 2, -r.w / 2], [r.l / 2, -r.w / 2], [r.l / 2, r.w / 2], [-r.l / 2, r.w / 2]]
  return local.map(([x, y]) => [r.cx + x * c - y * s, r.cy + x * s + y * c])
}

export function pointInRect(r: Rect, x: number, y: number): boolean {
  const c = Math.cos(r.yaw)
  const s = Math.sin(r.yaw)
  const dx = x - r.cx
  const dy = y - r.cy
  return Math.abs(dx * c + dy * s) <= r.l / 2 && Math.abs(-dx * s + dy * c) <= r.w / 2
}

/** Index of the smallest rectangle containing the floor point, or null. */
export function pickRect(rects: ReadonlyArray<Rect>, x: number, y: number): number | null {
  let best: number | null = null
  let bestArea = Infinity
  rects.forEach((r, i) => {
    if (pointInRect(r, x, y) && r.l * r.w < bestArea) {
      best = i
      bestArea = r.l * r.w
    }
  })
  return best
}

// ---------------------------------------------------------------- colours

export type Rgb = [number, number, number]

/** Sequential ramp for cargo height (low → high): pale yellow → orange → deep magenta. */
const RAMP: Rgb[] = [
  [254, 240, 170],
  [253, 190, 90],
  [245, 125, 60],
  [205, 60, 95],
  [130, 30, 120],
]
export const EMPTY_COLOR: Rgb = [34, 211, 238] // accent: free floor
export const OVER_COLOR: Rgb = [248, 113, 113] // danger: above the load limit

/** Colour of a height as a share of the load limit (0..1); values outside are clamped. */
export function rampColor(t: number): Rgb {
  const x = Math.min(1, Math.max(0, t)) * (RAMP.length - 1)
  const i = Math.min(RAMP.length - 2, Math.floor(x))
  const f = x - i
  const a = RAMP[i]!
  const b = RAMP[i + 1]!
  return [Math.round(a[0] + (b[0] - a[0]) * f), Math.round(a[1] + (b[1] - a[1]) * f), Math.round(a[2] + (b[2] - a[2]) * f)]
}

export type CellClass = 'empty' | 'cargo' | 'over'

/** How a height is shown: free floor, cargo, or cargo above the load limit. */
export function classify(heightM: number, thresholdM: number, limitM: number): CellClass {
  if (heightM <= thresholdM) return 'empty'
  return heightM > limitM + 0.03 ? 'over' : 'cargo'
}

export function cellColor(heightM: number, thresholdM: number, limitM: number): Rgb {
  const k = classify(heightM, thresholdM, limitM)
  return k === 'empty' ? EMPTY_COLOR : k === 'over' ? OVER_COLOR : rampColor(heightM / limitM)
}

// ---------------------------------------------------------------- formatting

export const formatPercent = (v: number) => (v * 100).toFixed(1)
export const formatPoints = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(1)}`
export const formatCm = (m: number) => String(Math.round(m * 100))
