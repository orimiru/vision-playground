/** Pure logic for the inspection demo. Mirrors pipelines/anomaly-inspect/ai_scoring.py and pipeline.heat_rgba. */

export interface Tally {
  /** defective and flagged */
  caught: number
  /** defective but passed */
  missed: number
  /** good but flagged */
  falseAlarm: number
  /** good and passed */
  passed: number
}

export type Outcome = keyof Tally

export function isFlagged(score: number, threshold: number): boolean {
  return score >= threshold
}

export function outcomeOf(score: number, defect: boolean, threshold: number): Outcome {
  const flagged = isFlagged(score, threshold)
  return defect ? (flagged ? 'caught' : 'missed') : flagged ? 'falseAlarm' : 'passed'
}

export function tally(scores: ArrayLike<number>, defect: ArrayLike<boolean>, threshold: number): Tally {
  const t: Tally = { caught: 0, missed: 0, falseAlarm: 0, passed: 0 }
  for (let i = 0; i < scores.length; i++) t[outcomeOf(scores[i]!, defect[i]!, threshold)]++
  return t
}

/**
 * Heat colour for a map value relative to the threshold: fully transparent below
 * 0.6 × threshold, then yellow → red, opaque-ish from 1.2 × threshold.
 * Returns [r, g, b, a] with every channel 0–255.
 */
export function heatColor(value: number, threshold: number): [number, number, number, number] {
  const v = threshold > 0 ? value / threshold : 0
  const a = Math.min(1, Math.max(0, (v - 0.6) / 0.6))
  const g = Math.min(230, Math.max(0, 230 - (230 * (v - 0.6)) / 0.8))
  return [255, Math.round(g), 30, Math.round(a * 190)]
}

/** RGBA pixels (row-major, gw × gh) for one heat map. `levels` holds 2 × display score per patch. */
export function paintHeat(levels: Uint8Array, threshold: number): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(new ArrayBuffer(levels.length * 4))
  for (let i = 0; i < levels.length; i++) {
    const c = heatColor(levels[i]! / 2, threshold)
    out[i * 4] = c[0]
    out[i * 4 + 1] = c[1]
    out[i * 4 + 2] = c[2]
    out[i * 4 + 3] = c[3]
  }
  return out
}

/** Bilinear upsampling of a row-major [gh, gw] map by an integer factor (pixel centres at +0.5, edges clamped). */
export function upsample(levels: ArrayLike<number>, gw: number, gh: number, factor: number): Uint8Array {
  const w = gw * factor
  const h = gh * factor
  const out = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) {
    const sy = Math.min(Math.max((y + 0.5) / factor - 0.5, 0), gh - 1)
    const y0 = Math.floor(sy)
    const y1 = Math.min(y0 + 1, gh - 1)
    const fy = sy - y0
    for (let x = 0; x < w; x++) {
      const sx = Math.min(Math.max((x + 0.5) / factor - 0.5, 0), gw - 1)
      const x0 = Math.floor(sx)
      const x1 = Math.min(x0 + 1, gw - 1)
      const fx = sx - x0
      const top = levels[y0 * gw + x0]! * (1 - fx) + levels[y0 * gw + x1]! * fx
      const bot = levels[y1 * gw + x0]! * (1 - fx) + levels[y1 * gw + x1]! * fx
      out[y * w + x] = Math.round(top * (1 - fy) + bot * fy)
    }
  }
  return out
}

/** The score axis is linear up to LINEAR_END; everything above is squeezed into the tail up to AXIS_END. */
export const LINEAR_END = 100
export const AXIS_END = 130

/** Position of a score on the plot axis (0 … AXIS_END). `maxScore` is the largest score in the set. */
export function axisX(score: number, maxScore: number): number {
  const s = Math.max(score, 0)
  if (s <= LINEAR_END) return s
  const span = Math.max(maxScore - LINEAR_END, 1e-9)
  return LINEAR_END + (Math.min(s - LINEAR_END, span) / span) * (AXIS_END - LINEAR_END)
}

export interface Dot {
  /** bin centre on the plot axis */
  x: number
  /** 0-based position in the stack of its bin */
  level: number
  defect: boolean
}

/** Stacked dot plot: axis positions are binned (`binWidth`), good and defective stacked separately. */
export function dotPlot(scores: ArrayLike<number>, defect: ArrayLike<boolean>, binWidth: number): Dot[] {
  let maxScore = LINEAR_END
  for (let i = 0; i < scores.length; i++) maxScore = Math.max(maxScore, scores[i]!)
  const counts = new Map<string, number>()
  const dots: Dot[] = []
  for (let i = 0; i < scores.length; i++) {
    const bin = Math.floor(Math.min(axisX(scores[i]!, maxScore), AXIS_END - 1e-9) / binWidth)
    const key = `${defect[i] ? 'd' : 'g'}${bin}`
    const level = counts.get(key) ?? 0
    counts.set(key, level + 1)
    dots.push({ x: (bin + 0.5) * binWidth, level, defect: defect[i]! })
  }
  return dots
}

/** Index of the item shown first: the highest-scoring defect that is flagged; else the first item. */
export function initialIndex(items: ReadonlyArray<{ score: number; defect: boolean }>, threshold: number): number {
  let best = -1
  for (let i = 0; i < items.length; i++) {
    const it = items[i]!
    if (it.defect && isFlagged(it.score, threshold) && (best < 0 || it.score > items[best]!.score)) best = i
  }
  return Math.max(best, 0)
}

/** SVG path for polygons given as flat [x0, y0, x1, y1, ...]. */
export function polysToPath(polys: ReadonlyArray<ReadonlyArray<number>>): string {
  let d = ''
  for (const p of polys) {
    if (p.length < 6) continue
    d += `M${p[0]} ${p[1]}`
    for (let i = 2; i + 1 < p.length; i += 2) d += `L${p[i]} ${p[i + 1]}`
    d += 'Z'
  }
  return d
}
