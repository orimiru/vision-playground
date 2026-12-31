/**
 * Pure logic of the "your own photos" mode (On-device AI). Same definitions as the offline
 * pipeline (ai_scoring.py): patch distance = 1 − max cosine similarity to the patches of the
 * registered good photos; image score = mean of the top 1 % of patch distances.
 * Python reference: fixtures/ondevice_ref.py.
 */

export const PATCH = 14
/** The shorter side of the model input, in pixels (32 patches). */
export const SHORT_SIDE = 448
/** Longer photos are centre-cropped to this long : short ratio (at most 48 × 32 patches). */
export const MAX_ASPECT = 1.5
/** Long side of the working copy of a visitor's photo. */
export const WORK_SIDE = 1024
export const DIM = 384
export const TOP_FRAC = 0.01
/** Default threshold = this × the mean leave-one-out score of the registered photos. */
export const THRESHOLD_FACTOR = 1.15
/** A threshold needs leave-one-out scores, so at least two good photos. */
export const MIN_GOOD = 2
export const RECOMMENDED_GOOD = 4
/** Cap on registered photos: bounds memory (≤ 19 MB of vectors) and the time of one check. */
export const MAX_GOOD = 8
/** On the page the default threshold reads 50, as for the prepared samples. */
export const DISPLAY_AT = 50

export interface Rect {
  x: number
  y: number
  width: number
  height: number
}

/** Centred crop so that long side / short side ≤ MAX_ASPECT. */
export function cropFor(width: number, height: number): Rect {
  if (width > height * MAX_ASPECT) {
    const w = Math.floor(height * MAX_ASPECT + 0.5)
    return { x: Math.floor((width - w) / 2), y: 0, width: w, height }
  }
  if (height > width * MAX_ASPECT) {
    const h = Math.floor(width * MAX_ASPECT + 0.5)
    return { x: 0, y: Math.floor((height - h) / 2), width, height: h }
  }
  return { x: 0, y: 0, width, height }
}

/** [gw, gh] patch grid: the shorter side becomes SHORT_SIDE px; both sides are multiples of 14 (pipeline's grid_for). */
export function gridFor(width: number, height: number): [number, number] {
  const s = SHORT_SIDE / Math.min(width, height)
  return [Math.max(1, Math.floor((width * s) / PATCH + 0.5)), Math.max(1, Math.floor((height * s) / PATCH + 0.5))]
}

/** Model output [1 + n, dim] → L2-normalised patch tokens [n, dim] (token 0, [CLS], is dropped). */
export function patchTokens(hidden: Float32Array, n: number, dim = DIM): Float32Array {
  if (hidden.length !== (n + 1) * dim) throw new Error(`unexpected model output: ${hidden.length} values for ${n} patches`)
  const out = new Float32Array(n * dim)
  for (let i = 0; i < n; i++) {
    const src = (i + 1) * dim
    let ss = 0
    for (let c = 0; c < dim; c++) ss += hidden[src + c]! * hidden[src + c]!
    const inv = ss > 0 ? 1 / Math.sqrt(ss) : 0
    for (let c = 0; c < dim; c++) out[i * dim + c] = hidden[src + c]! * inv
  }
  return out
}

/**
 * Best similarity of every row of `query` [n, dim] to any row of `bank` [m, dim], and the
 * reverse. Plain-loop reference of what `patch-search.onnx` computes in the runtime; used
 * by the tests, not by the page (too slow for the main thread).
 */
export function bestSimilarity(query: Float32Array, bank: Float32Array, dim = DIM): { queryBest: Float32Array; bankBest: Float32Array } {
  const n = query.length / dim
  const m = bank.length / dim
  const queryBest = new Float32Array(n).fill(-1)
  const bankBest = new Float32Array(m).fill(-1)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      let s = 0
      for (let c = 0; c < dim; c++) s += query[i * dim + c]! * bank[j * dim + c]!
      if (s > queryBest[i]!) queryBest[i] = s
      if (s > bankBest[j]!) bankBest[j] = s
    }
  }
  return { queryBest, bankBest }
}

/** Per patch: 1 − the best similarity over all the given photos, clamped at 0. Null when no photo is given. */
export function distances(bests: ReadonlyArray<Float32Array>): Float32Array | null {
  const first = bests[0]
  if (!first) return null
  const out = new Float32Array(first.length)
  for (let i = 0; i < out.length; i++) {
    let best = -1
    for (const b of bests) if (b[i]! > best) best = b[i]!
    out[i] = Math.max(0, 1 - best)
  }
  return out
}

/** Python's round(): halves go to the even neighbour. */
const roundHalfEven = (v: number) => {
  const f = Math.floor(v)
  const d = v - f
  return d > 0.5 || (d === 0.5 && f % 2 === 1) ? f + 1 : f
}

/** Image score: mean of the highest 1 % of patch distances (at least one patch). */
export function imageScore(dist: ArrayLike<number>): number {
  const sorted = Float64Array.from(dist).sort()
  const k = Math.max(1, roundHalfEven(sorted.length * TOP_FRAC))
  let sum = 0
  for (let i = sorted.length - k; i < sorted.length; i++) sum += sorted[i]!
  return sum / k
}

/** Default raw threshold from the leave-one-out scores of the registered photos; null with fewer than two. */
export function defaultThreshold(looScores: ReadonlyArray<number>): number | null {
  if (looScores.length < MIN_GOOD) return null
  return (THRESHOLD_FACTOR * looScores.reduce((a, b) => a + b, 0)) / looScores.length
}

/** Raw score → the page's scale, on which the default threshold reads 50. */
export function toDisplay(raw: number, thresholdRaw: number): number {
  return thresholdRaw > 0 ? (raw / thresholdRaw) * DISPLAY_AT : 0
}

/** Patch distances → the uint8 levels `paintHeat` takes (2 × display value, clipped). */
export function heatLevels(dist: ArrayLike<number>, thresholdRaw: number): Uint8Array {
  const out = new Uint8Array(dist.length)
  for (let i = 0; i < out.length; i++) out[i] = Math.min(255, Math.max(0, Math.round(2 * toDisplay(dist[i]!, thresholdRaw))))
  return out
}
