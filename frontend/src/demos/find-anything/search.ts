import { dot, row } from '@/lib/vec'
import type { Candidate, Query, QueryLang } from './types'

/* ------------------------------------------------------------------ scoring */

/**
 * Probability that a region shows the query rather than just "an object":
 *   p = exp(s·cos(r, q)) / (exp(s·cos(r, q)) + Σ_g exp(s·cos(r, g))) = sigmoid(s·cos − baseline_r)
 * where g runs over a few generic prompts and baseline_r = log Σ_g exp(s·cos(r, g)) is
 * precomputed per region and language. Vectors are L2-normalised, so dot = cosine.
 * Must stay identical to `match_probability` in pipelines/find-anything/fa_post.py.
 */
export function matchProbability(cosine: number, scale: number, baseline: number): number {
  return 1 / (1 + Math.exp(-(scale * cosine - baseline)))
}

/** Score (0..1) of every region for one query vector. `baselines` holds one value per region. */
export function scoreRegions(regions: Float32Array, dim: number, query: ArrayLike<number>, scale: number, baselines: ArrayLike<number>): Float32Array {
  const n = regions.length / dim
  const out = new Float32Array(n)
  for (let i = 0; i < n; i++) out[i] = matchProbability(dot(row(regions, dim, i), query), scale, baselines[i]!)
  return out
}

/** Baselines of one language inside the [2, numRegions] array (0 = ja, 1 = en). */
export function baselinesFor(baselines: Float32Array, numRegions: number, lang: QueryLang): Float32Array {
  const start = (lang === 'ja' ? 0 : 1) * numRegions
  return baselines.subarray(start, start + numRegions)
}

/** Query vector `q` of language `lang` inside the [2, numQueries, dim] array (0 = ja, 1 = en). */
export function queryVector(queryEmb: Float32Array, dim: number, numQueries: number, lang: QueryLang, q: number): Float32Array {
  const start = ((lang === 'ja' ? 0 : 1) * numQueries + q) * dim
  return queryEmb.subarray(start, start + dim)
}

export function buildOverlapIndex(n: number, pairs: ReadonlyArray<readonly [number, number]>): number[][] {
  const adj: number[][] = Array.from({ length: n }, () => [])
  for (const [a, b] of pairs) {
    adj[a]?.push(b)
    adj[b]?.push(a)
  }
  return adj
}

/**
 * Regions that match: score ≥ threshold, best first, skipping any region that overlaps
 * one already taken — so an object is not listed again as its own part or as the group
 * that contains it.
 */
export function rankMatches(scores: ArrayLike<number>, overlaps: number[][], threshold: number): number[] {
  const order = Array.from({ length: scores.length }, (_, i) => i).sort((a, b) => scores[b]! - scores[a]! || a - b)
  const taken = new Set<number>()
  const out: number[] = []
  for (const i of order) {
    if (scores[i]! < threshold) break
    if (overlaps[i]?.some((j) => taken.has(j))) continue
    taken.add(i)
    out.push(i)
  }
  return out
}

/** Index and score of the best region (for the honest "closest was only …" message). */
export function bestRegion(scores: ArrayLike<number>): { index: number; score: number } {
  let index = -1
  let score = -Infinity
  for (let i = 0; i < scores.length; i++)
    if (scores[i]! > score) {
      score = scores[i]!
      index = i
    }
  return { index, score }
}

/** Reverse lookup: the queries that describe one region best, best first. */
export function topQueriesForRegion(
  regions: Float32Array,
  queryEmb: Float32Array,
  dim: number,
  numQueries: number,
  lang: QueryLang,
  region: number,
  scale: number,
  baseline: number,
  k = 3,
): Array<{ query: number; score: number }> {
  const r = row(regions, dim, region)
  const all = Array.from({ length: numQueries }, (_, q) => ({
    query: q,
    score: matchProbability(dot(r, queryVector(queryEmb, dim, numQueries, lang, q)), scale, baseline),
  }))
  return all.sort((a, b) => b.score - a.score || a.query - b.query).slice(0, k)
}

/* ------------------------------------------------------------------ query list filtering */

/** Katakana → hiragana (ァ..ヶ). */
export function kataToHira(s: string): string {
  return s.replace(/[\u30a1-\u30f6]/g, (ch) => String.fromCharCode(ch.charCodeAt(0) - 0x60))
}

/**
 * Search-box normalisation: NFKC (full-width → half-width, half-width kana → full-width),
 * lower-case, katakana → hiragana, whitespace removed.
 * Mirrors `normalize_query_text` in pipelines/find-anything/fa_post.py.
 */
export function normalizeText(s: string): string {
  return kataToHira(s.normalize('NFKC').toLowerCase()).replace(/\s+/g, '')
}

/**
 * Filter the precomputed queries by what was typed. This is a plain text filter over the
 * list — it does not run a model. Matches Japanese, English and the kana reading whatever
 * the UI language; prefix matches come first, otherwise the original order is kept.
 */
export function filterQueries(queries: Query[], typed: string): number[] {
  const needle = normalizeText(typed)
  const all = queries.map((_, i) => i)
  if (!needle) return all
  const rank = (q: Query) => {
    let best = Infinity
    for (const field of [q.ja, q.en, q.yomi ?? '']) {
      const at = normalizeText(field).indexOf(needle)
      if (at === 0) best = 0
      else if (at > 0) best = Math.min(best, 1)
    }
    return best
  }
  const ranks = queries.map(rank)
  return all.filter((i) => ranks[i]! < Infinity).sort((a, b) => ranks[a]! - ranks[b]! || a - b)
}

/* ------------------------------------------------------------------ hit testing */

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

/* ------------------------------------------------------------------ semantic map */

export interface MapFrame {
  width: number
  height: number
  pad: number
}

/** Map coordinates (≈ [-1.15, 1.15], y up) → canvas pixels. */
export function mapToCanvas(p: readonly [number, number], f: MapFrame): [number, number] {
  const half = Math.min(f.width, f.height) / 2 - f.pad
  return [f.width / 2 + (p[0] / 1.15) * half, f.height / 2 - (p[1] / 1.15) * half]
}

/** Nearest map point to a canvas position, or -1 when none lies within `radius` pixels. */
export function nearestMapPoint(x: number, y: number, points: ReadonlyArray<readonly [number, number]>, f: MapFrame, radius: number): number {
  let best = -1
  let bestD = radius * radius
  points.forEach((p, i) => {
    const [px, py] = mapToCanvas(p, f)
    const d = (px - x) ** 2 + (py - y) ** 2
    if (d <= bestD) {
      bestD = d
      best = i
    }
  })
  return best
}

/** Score (0..1) → colour for the heat-map view and the map (dark blue → cyan → white). */
export function heatColor(s: number): string {
  const t = Math.min(1, Math.max(0, s))
  const hue = 230 - 50 * t
  return `hsl(${hue} ${60 + 30 * t}% ${12 + 70 * t * t}%)`
}
