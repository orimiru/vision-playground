import type { Box, Kind, OfflineRegion } from './types'

/**
 * Live region extraction for the threshold slider. Mirrors
 * pipelines/change-detection/cd_postprocess.py::extract_regions — keep the two in step:
 * `value >= threshold`, 8-neighbourhood, min-area filter (map px), boxes [x, y, w, h]
 * scaled to image pixels, sorted by area (largest first; ties: top, then left).
 */
export interface Region {
  bbox: Box
  /** image px² */
  area: number
  /** mean map value inside the region, 0..1 */
  score: number
  centroid: [number, number]
}

export function extractRegions(map: Uint8Array | Uint8ClampedArray, width: number, height: number, threshold: number, minArea = 1, scale = 1): Region[] {
  const n = width * height
  if (map.length < n) throw new Error(`change map has ${map.length} values, expected ${n}`)
  const seen = new Uint8Array(n)
  const stack = new Int32Array(n)
  const out: Region[] = []
  for (let start = 0; start < n; start++) {
    if (seen[start] || map[start]! < threshold) continue
    let top = 0
    stack[top++] = start
    seen[start] = 1
    let area = 0
    let sum = 0
    let sx = 0
    let sy = 0
    let x0 = width
    let y0 = height
    let x1 = -1
    let y1 = -1
    while (top > 0) {
      const i = stack[--top]!
      const x = i % width
      const y = (i - x) / width
      area++
      sum += map[i]!
      sx += x
      sy += y
      if (x < x0) x0 = x
      if (x > x1) x1 = x
      if (y < y0) y0 = y
      if (y > y1) y1 = y
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy
        if (yy < 0 || yy >= height) continue
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx
          if (xx < 0 || xx >= width) continue
          const j = yy * width + xx
          if (!seen[j] && map[j]! >= threshold) {
            seen[j] = 1
            stack[top++] = j
          }
        }
      }
    }
    if (area < minArea) continue
    out.push({
      bbox: [x0 * scale, y0 * scale, (x1 - x0 + 1) * scale, (y1 - y0 + 1) * scale],
      area: area * scale * scale,
      score: sum / area / 255,
      centroid: [(sx / area + 0.5) * scale, (sy / area + 0.5) * scale],
    })
  }
  return out.sort((a, b) => b.area - a.area || a.bbox[1] - b.bbox[1] || a.bbox[0] - b.bbox[0])
}

export function boxIou(a: Box, b: Box): number {
  const ix = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]))
  const iy = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]))
  const inter = ix * iy
  const union = a[2] * a[3] + b[2] * b[3] - inter
  return union > 0 ? inter / union : 0
}

export interface LabelledRegion extends Region {
  kind: Kind
  /** id of the offline region the kind was taken from, if any */
  from?: string
}

/**
 * The kind (added / removed / moved) is decided offline at the default threshold. A
 * live region takes the kind of the offline region it overlaps most; with no overlap
 * the honest answer is the generic "changed".
 */
export function inheritKinds(live: Region[], offline: OfflineRegion[]): LabelledRegion[] {
  return live.map((r) => {
    let best: OfflineRegion | undefined
    let bestIou = 0
    for (const o of offline) {
      const iou = boxIou(r.bbox, o.bbox)
      if (iou > bestIou) {
        bestIou = iou
        best = o
      }
    }
    return best ? { ...r, kind: best.kind, from: best.id } : { ...r, kind: 'changed' }
  })
}

/** Colour ramp for the heat overlay: t in 0..1 → [r, g, b]. Dark violet → orange → pale yellow. */
export function heatColor(t: number): [number, number, number] {
  const stops: Array<[number, number, number]> = [
    [20, 11, 52],
    [120, 28, 109],
    [229, 92, 48],
    [252, 255, 164],
  ]
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(x))
  const f = x - i
  const a = stops[i]!
  const b = stops[i + 1]!
  return [Math.round(a[0] + (b[0] - a[0]) * f), Math.round(a[1] + (b[1] - a[1]) * f), Math.round(a[2] + (b[2] - a[2]) * f)]
}

/**
 * RGBA pixels for the overlay canvas. Values below the threshold stay faint so the
 * visitor sees what the slider cuts away; values at or above it are opaque.
 */
export function renderHeat(map: Uint8Array | Uint8ClampedArray, threshold: number, out: Uint8ClampedArray): void {
  const lut = new Uint8ClampedArray(256 * 4)
  for (let v = 0; v < 256; v++) {
    const [r, g, b] = heatColor(v / 200)
    lut[v * 4] = r
    lut[v * 4 + 1] = g
    lut[v * 4 + 2] = b
    lut[v * 4 + 3] = v >= threshold ? 215 : Math.min(90, v * 1.2)
  }
  for (let i = 0; i < map.length; i++) {
    const v = map[i]! * 4
    const o = i * 4
    out[o] = lut[v]!
    out[o + 1] = lut[v + 1]!
    out[o + 2] = lut[v + 2]!
    out[o + 3] = lut[v + 3]!
  }
}
