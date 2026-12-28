import { dot, row } from '@/lib/vec'
import type { Candidate } from './types'

/** Score of a candidate that a negative example ruled out. */
export const EXCLUDED = -1

/**
 * Similarity of every candidate to the user's examples.
 * Feature rows are L2-normalised, so the dot product is the cosine similarity.
 * score = best similarity to any positive. A candidate that is at least as close to a
 * negative example as to its best positive is excluded (nearest-example rule).
 */
export function scoreCandidates(features: Float32Array, dim: number, positives: number[], negatives: number[]): Float32Array {
  const n = features.length / dim
  const scores = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const f = row(features, dim, i)
    let pos = -Infinity
    for (const p of positives) pos = Math.max(pos, dot(f, row(features, dim, p)))
    let neg = -Infinity
    for (const q of negatives) neg = Math.max(neg, dot(f, row(features, dim, q)))
    scores[i] = positives.length === 0 ? 0 : neg >= pos ? EXCLUDED : pos
  }
  for (const p of positives) scores[p] = 1
  for (const q of negatives) scores[q] = EXCLUDED
  return scores
}

/**
 * Starting threshold after a tap: Otsu's method (the split that best separates two
 * groups) applied to the clearly positive similarities only. Features are mean-centred
 * per image, so unrelated objects sit around or below 0 and would otherwise dominate
 * the split; the result is clamped to the range where "same kind" was observed to live.
 */
const MIN_RELATED = 0.15
const CLAMP: readonly [number, number] = [0.4, 0.8]

export function suggestThreshold(scores: ArrayLike<number>, exclude: number[] = [], fallback = 0.5): number {
  const skip = new Set(exclude)
  const vals: number[] = []
  for (let i = 0; i < scores.length; i++) if (!skip.has(i) && scores[i]! > MIN_RELATED) vals.push(scores[i]!)
  if (vals.length < 4) return fallback
  vals.sort((a, b) => a - b)
  const total = vals.reduce((a, b) => a + b, 0)
  let best = -1
  let cut = fallback
  let sumLow = 0
  for (let k = 1; k < vals.length; k++) {
    sumLow += vals[k - 1]!
    if (vals[k] === vals[k - 1]) continue
    const w0 = k / vals.length
    const m0 = sumLow / k
    const m1 = (total - sumLow) / (vals.length - k)
    const between = w0 * (1 - w0) * (m0 - m1) ** 2
    if (between > best) {
      best = between
      cut = (vals[k - 1]! + vals[k]!) / 2
    }
  }
  return Math.min(CLAMP[1], Math.max(CLAMP[0], cut))
}

export function buildOverlapIndex(n: number, pairs: ReadonlyArray<readonly [number, number]>): number[][] {
  const adj: number[][] = Array.from({ length: n }, () => [])
  for (const [a, b] of pairs) {
    adj[a]?.push(b)
    adj[b]?.push(a)
  }
  return adj
}

export interface Selection {
  /** Selected candidate indices, best first. */
  indices: number[]
}

/**
 * Pick what counts as "the same thing": best score first, skipping any candidate that
 * overlaps one already taken (so an object is not counted again as its own part or as
 * the pile containing it). Positives are always kept. `topK` caps the count instead of
 * the threshold when given.
 */
export function selectCandidates(
  scores: ArrayLike<number>,
  overlaps: number[][],
  opts: { threshold: number; topK?: number; positives: number[] },
): Selection {
  const order = Array.from({ length: scores.length }, (_, i) => i).sort((a, b) => scores[b]! - scores[a]!)
  const taken = new Set<number>(opts.positives)
  const indices = [...opts.positives]
  for (const i of order) {
    if (taken.has(i)) continue
    const s = scores[i]!
    if (s <= EXCLUDED) break
    if (opts.topK !== undefined ? indices.length >= opts.topK : s < opts.threshold) break
    if (overlaps[i]!.some((j) => taken.has(j))) continue
    taken.add(i)
    indices.push(i)
  }
  return { indices }
}

export function pointInPolygon(x: number, y: number, poly: ArrayLike<number>): boolean {
  let inside = false
  const n = poly.length / 2
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[2 * i]!
    const yi = poly[2 * i + 1]!
    const xj = poly[2 * j]!
    const yj = poly[2 * j + 1]!
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

/** Candidates under a point, smallest (most specific) first. */
export function candidatesAt(x: number, y: number, candidates: Candidate[]): number[] {
  const hits: number[] = []
  candidates.forEach((c, i) => {
    const [bx, by, bw, bh] = c.bbox
    if (x < bx || y < by || x > bx + bw || y > by + bh) return
    if (c.polys.some((p) => pointInPolygon(x, y, p))) hits.push(i)
  })
  return hits.sort((a, b) => candidates[a]!.area - candidates[b]!.area)
}

/** Similarity → colour for the heat-map view (dark blue → cyan → white). */
export function heatColor(s: number): string {
  const t = Math.min(1, Math.max(0, s))
  const hue = 230 - 50 * t
  return `hsl(${hue} ${60 + 30 * t}% ${12 + 70 * t * t}%)`
}
