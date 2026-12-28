import { describe, expect, it } from 'vitest'
import fixture from './fixtures/scoring.json'
import {
  baselinesFor,
  bestRegion,
  buildOverlapIndex,
  candidatesAt,
  filterQueries,
  kataToHira,
  mapToCanvas,
  matchProbability,
  nearestMapPoint,
  normalizeText,
  queryVector,
  rankMatches,
  scoreRegions,
  topQueriesForRegion,
} from './search'
import { candidatesFileSchema, queriesFileSchema, sampleDataSchema, type Candidate, type Query } from './types'

const dim = fixture.regions[0]!.length
const regions = new Float32Array(fixture.regions.flat())

describe('scoring (parity with pipelines/find-anything/fa_post.py)', () => {
  it('reproduces the Python fixture for every region × query', () => {
    fixture.queries.forEach((q, qi) => {
      const scores = scoreRegions(regions, dim, new Float32Array(q), fixture.scale, fixture.baseline)
      fixture.regions.forEach((r, ri) => {
        const cos = r.reduce((s, v, k) => s + v * q[k]!, 0)
        expect(matchProbability(cos, fixture.scale, fixture.baseline[ri]!)).toBeCloseTo(fixture.probability[ri]![qi]!, 5)
        expect(scores[ri]).toBeCloseTo(fixture.probability[ri]![qi]!, 4)
      })
    })
  })
  it('the baseline is the log-sum-exp of the generic-prompt logits', () => {
    fixture.regions.forEach((r, ri) => {
      const logits = fixture.generic.map((g) => fixture.scale * r.reduce((s, v, k) => s + v * g[k]!, 0))
      expect(Math.log(logits.reduce((s, l) => s + Math.exp(l), 0))).toBeCloseTo(fixture.baseline[ri]!, 4)
    })
  })
  it('sigmoid(scale·cos − baseline): 0.5 when the query ties with the generic prompts', () => {
    expect(matchProbability(0.5, 10, 5)).toBeCloseTo(0.5)
    expect(matchProbability(1, 10, 5)).toBeCloseTo(1 / (1 + Math.exp(-5)))
    expect(matchProbability(0.2, 10, 5)).toBeLessThan(0.05)
  })
  it('a higher baseline (a region that attracts any text) lowers the score', () => {
    expect(matchProbability(0.6, 10, 7)).toBeLessThan(matchProbability(0.6, 10, 5))
  })
  it('picks the query vector and the baselines of the requested language', () => {
    // [2 languages, 2 queries, dim 2]
    const emb = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8])
    expect(Array.from(queryVector(emb, 2, 2, 'ja', 1))).toEqual([3, 4])
    expect(Array.from(queryVector(emb, 2, 2, 'en', 0))).toEqual([5, 6])
    expect(Array.from(queryVector(emb, 2, 2, 'en', 1))).toEqual([7, 8])
    const base = new Float32Array([1, 2, 3, 10, 20, 30])
    expect(Array.from(baselinesFor(base, 3, 'ja'))).toEqual([1, 2, 3])
    expect(Array.from(baselinesFor(base, 3, 'en'))).toEqual([10, 20, 30])
  })
})

describe('rankMatches', () => {
  const scores = [0.9, 0.8, 0.7, 0.2, 0.6]
  it('returns regions at or above the threshold, best first', () => {
    expect(rankMatches(scores, buildOverlapIndex(5, []), 0.6)).toEqual([0, 1, 2, 4])
    expect(rankMatches(scores, buildOverlapIndex(5, []), 0.95)).toEqual([])
  })
  it('keeps only the best of overlapping regions (object vs. its part)', () => {
    // 1 is a part of 0; 4 overlaps 2
    const ov = buildOverlapIndex(5, [
      [0, 1],
      [2, 4],
    ])
    expect(rankMatches(scores, ov, 0.5)).toEqual([0, 2])
  })
  it('a suppressed region does not suppress others', () => {
    // 1 overlaps 0 (taken) and 2; 2 must survive because 1 was never taken
    const ov = buildOverlapIndex(3, [
      [0, 1],
      [1, 2],
    ])
    expect(rankMatches([0.9, 0.8, 0.7], ov, 0.5)).toEqual([0, 2])
  })
  it('ties keep index order; lowering the threshold never removes a match', () => {
    expect(rankMatches([0.5, 0.5, 0.5], buildOverlapIndex(3, []), 0.5)).toEqual([0, 1, 2])
    const ov = buildOverlapIndex(5, [[0, 1]])
    const hi = rankMatches(scores, ov, 0.7)
    const lo = rankMatches(scores, ov, 0.1)
    for (const i of hi) expect(lo).toContain(i)
  })
  it('bestRegion reports the top score even when nothing passes', () => {
    expect(bestRegion([0.1, 0.3, 0.2])).toEqual({ index: 1, score: 0.3 })
    expect(bestRegion([]).index).toBe(-1)
  })
})

describe('topQueriesForRegion', () => {
  it('lists the best-matching queries of one region', () => {
    // 2 regions, 3 queries, dim 2; language axis duplicated
    const reg = new Float32Array([1, 0, 0, 1])
    const q = [1, 0, 0, 1, Math.SQRT1_2, Math.SQRT1_2]
    const emb = new Float32Array([...q, ...q])
    const top = topQueriesForRegion(reg, emb, 2, 3, 'ja', 0, 10, 5, 2)
    expect(top.map((t) => t.query)).toEqual([0, 2])
    expect(top[0]!.score).toBeGreaterThan(top[1]!.score)
    expect(topQueriesForRegion(reg, emb, 2, 3, 'en', 1, 10, 5, 1)[0]!.query).toBe(1)
  })
})

const Q = (id: string, ja: string, en: string, yomi?: string, group: 'present' | 'absent' = 'present'): Query => ({
  id,
  ja,
  en,
  ...(yomi ? { yomi } : {}),
  group,
  map: { ja: [0, 0], en: [0, 0] },
})
const QUERIES = [Q('keyboard', 'キーボード', 'keyboard'), Q('clock', '時計', 'clock', 'とけい'), Q('fire', '消火器', 'fire extinguisher', 'しょうかき'), Q('cat', '猫', 'cat', 'ねこ', 'absent'), Q('key', '鍵', 'Key', 'かぎ')]

describe('query filtering (a text filter, not a model)', () => {
  it('normalises width, case, kana and spaces', () => {
    expect(kataToHira('キーボード')).toBe('きーぼーど')
    expect(normalizeText(' Fire  Extinguisher ')).toBe('fireextinguisher')
    expect(normalizeText('ＭＯＵＳＥ')).toBe('mouse')
    expect(normalizeText('ﾏｸﾞｶｯﾌﾟ')).toBe('まぐかっぷ')
  })
  it('empty input keeps every query in order', () => {
    expect(filterQueries(QUERIES, '  ')).toEqual([0, 1, 2, 3, 4])
  })
  it('matches Japanese, kana reading and English regardless of UI language', () => {
    expect(filterQueries(QUERIES, 'きーぼ')).toEqual([0])
    expect(filterQueries(QUERIES, 'ｷｰﾎﾞｰﾄﾞ')).toEqual([0])
    expect(filterQueries(QUERIES, 'とけ')).toEqual([1])
    expect(filterQueries(QUERIES, '消火')).toEqual([2])
    expect(filterQueries(QUERIES, 'EXTING')).toEqual([2])
    expect(filterQueries(QUERIES, 'ネコ')).toEqual([3])
  })
  it('prefix matches come before inner matches', () => {
    // "key" is a prefix of "keyboard" and "Key"; no inner-only match here
    expect(filterQueries(QUERIES, 'key')).toEqual([0, 4])
    // "c": prefix of clock / cat, inner in "fire extinguisher"? no → only prefix ones
    expect(filterQueries(QUERIES, 'c')).toEqual([1, 3])
    // "e": inner in several English words, prefix of none except "extinguisher" (not a prefix of the field)
    expect(filterQueries(QUERIES, 'board')).toEqual([0])
  })
  it('returns nothing for a word that is not in the list', () => {
    expect(filterQueries(QUERIES, 'ドローン')).toEqual([])
    expect(filterQueries(QUERIES, 'umbrella')).toEqual([])
  })
})

describe('hit testing and map geometry', () => {
  const square = (x: number, y: number, s: number): Candidate => ({ bbox: [x, y, s, s], area: s * s, score: 1, polys: [[x, y, x + s, y, x + s, y + s, x, y + s]], map: [0, 0] })
  it('returns candidates under a point, smallest first', () => {
    const cands = [square(0, 0, 100), square(10, 10, 20), square(200, 200, 10)]
    expect(candidatesAt(15, 15, cands)).toEqual([1, 0])
    expect(candidatesAt(60, 60, cands)).toEqual([0])
    expect(candidatesAt(150, 150, cands)).toEqual([])
  })
  it('maps [-1.15, 1.15] to the padded canvas with y up, and finds the nearest point', () => {
    const f = { width: 300, height: 200, pad: 10 }
    expect(mapToCanvas([0, 0], f)).toEqual([150, 100])
    expect(mapToCanvas([1.15, 1.15], f)).toEqual([240, 10])
    const pts: Array<[number, number]> = [
      [0, 0],
      [1, 0],
      [-1, -1],
    ]
    const [x, y] = mapToCanvas(pts[1]!, f)
    expect(nearestMapPoint(x + 3, y - 2, pts, f, 20)).toBe(1)
    expect(nearestMapPoint(5, 5, pts, f, 10)).toBe(-1)
  })
})

describe('file schemas', () => {
  it('accept the published shapes and reject malformed files', () => {
    expect(candidatesFileSchema.safeParse({ candidates: [{ bbox: [0, 0, 1, 1], area: 1, score: 0.9, polys: [[0, 0, 1, 0, 1, 1]], map: [0.1, -0.2] }], overlaps: [[0, 0]] }).success).toBe(true)
    expect(candidatesFileSchema.safeParse({ candidates: [{ bbox: [0, 0, 1], area: 1, score: 0.9, polys: [], map: [0, 0] }], overlaps: [] }).success).toBe(false)
    expect(queriesFileSchema.safeParse({ queries: [QUERIES[1]] }).success).toBe(true)
    expect(queriesFileSchema.safeParse({ queries: [] }).success).toBe(false)
    expect(queriesFileSchema.safeParse({ queries: [{ ...QUERIES[0], group: 'maybe' }] }).success).toBe(false)
    const data = { numCandidates: 3, numQueries: 2, dim: 8, languages: ['ja', 'en'], calibration: { kind: 'generic-baseline', scale: 100, defaultThreshold: 0.8 } }
    expect(sampleDataSchema.safeParse({ ...data, textEncoder: { vocab: 1 } }).success).toBe(true)
    expect(sampleDataSchema.safeParse({ ...data, languages: ['en', 'ja'] }).success).toBe(false)
    expect(sampleDataSchema.safeParse({ ...data, calibration: { kind: 'sigmoid', scale: 100, defaultThreshold: 0.8 } }).success).toBe(false)
  })
})
