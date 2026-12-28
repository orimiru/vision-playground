import { describe, expect, it } from 'vitest'
import { buildOverlapIndex, candidatesAt, EXCLUDED, pointInPolygon, scoreCandidates, selectCandidates, suggestThreshold } from './scoring'
import type { Candidate } from './types'

// 2-D unit vectors: 0,1,2 point "east" (a cluster), 3,4 point "north", 5 in between
const deg = (d: number) => [Math.cos((d * Math.PI) / 180), Math.sin((d * Math.PI) / 180)]
const F = new Float32Array([...deg(0), ...deg(5), ...deg(-8), ...deg(90), ...deg(84), ...deg(45)])

describe('scoreCandidates', () => {
  it('is cosine similarity to the positive example', () => {
    const s = scoreCandidates(F, 2, [0], [])
    expect(s[0]).toBe(1)
    expect(s[1]).toBeCloseTo(Math.cos((5 * Math.PI) / 180))
    expect(s[3]).toBeCloseTo(0)
    expect(s[5]).toBeCloseTo(Math.SQRT1_2)
  })
  it('takes the best of several positives', () => {
    const s = scoreCandidates(F, 2, [0, 3], [])
    expect(s[4]).toBeCloseTo(Math.cos((6 * Math.PI) / 180))
    expect(s[1]).toBeCloseTo(Math.cos((5 * Math.PI) / 180))
  })
  it('excludes candidates closer to a negative than to any positive', () => {
    const s = scoreCandidates(F, 2, [0], [3])
    expect(s[3]).toBe(EXCLUDED)
    expect(s[4]).toBe(EXCLUDED) // 84° is nearer to the 90° negative
    expect(s[1]).toBeGreaterThan(0.9)
    expect(s[5]).toBe(EXCLUDED) // 45°: tie → excluded
  })
  it('scores nothing before the first tap', () => {
    expect(Array.from(scoreCandidates(F, 2, [], []))).toEqual([0, 0, 0, 0, 0, 0])
  })
})

describe('suggestThreshold', () => {
  it('splits a bimodal distribution between the modes', () => {
    const scores = [1, 0.93, 0.9, 0.88, 0.91, 0.3, 0.25, 0.35, 0.28, 0.31]
    const t = suggestThreshold(scores, [0])
    expect(t).toBeGreaterThan(0.35)
    expect(t).toBeLessThan(0.88)
  })
  it('ignores the mass of unrelated (near-zero or negative) candidates and stays in a sane range', () => {
    const unrelated = Array.from({ length: 80 }, (_, i) => -0.3 + (i % 9) * 0.05)
    const t = suggestThreshold([1, 0.9, 0.8, 0.7, 0.62, 0.5, 0.45, 0.4, 0.3, ...unrelated], [0])
    expect(t).toBeGreaterThanOrEqual(0.4)
    expect(t).toBeLessThanOrEqual(0.8)
    expect(suggestThreshold([1, 0.99, 0.98, 0.97, 0.96, 0.95], [0])).toBeLessThanOrEqual(0.8)
  })
  it('falls back when there is too little data', () => {
    expect(suggestThreshold([1, 0.5], [0], 0.5)).toBe(0.5)
  })
})

describe('selectCandidates', () => {
  const scores = [1, 0.9, 0.85, 0.2, 0.8, 0.5]
  it('counts everything at or above the threshold', () => {
    const none = buildOverlapIndex(6, [])
    expect(selectCandidates(scores, none, { threshold: 0.8, positives: [0] }).indices).toEqual([0, 1, 2, 4])
    expect(selectCandidates(scores, none, { threshold: 0.95, positives: [0] }).indices).toEqual([0])
    expect(selectCandidates(scores, none, { threshold: 0.1, positives: [0] }).indices).toHaveLength(6)
  })
  it('does not count an object together with its overlapping part or group', () => {
    const adj = buildOverlapIndex(6, [[1, 2], [0, 4]])
    expect(selectCandidates(scores, adj, { threshold: 0.8, positives: [0] }).indices).toEqual([0, 1])
  })
  it('top-K ignores the threshold and still skips overlaps and excluded items', () => {
    const adj = buildOverlapIndex(6, [[1, 2]])
    expect(selectCandidates(scores, adj, { threshold: 0.99, topK: 4, positives: [0] }).indices).toEqual([0, 1, 4, 5])
    const s2 = [1, EXCLUDED, 0.4]
    expect(selectCandidates(s2, buildOverlapIndex(3, []), { threshold: 0, topK: 3, positives: [0] }).indices).toEqual([0, 2])
  })
})

describe('hit testing', () => {
  const square = [0, 0, 10, 0, 10, 10, 0, 10]
  it('point in polygon', () => {
    expect(pointInPolygon(5, 5, square)).toBe(true)
    expect(pointInPolygon(11, 5, square)).toBe(false)
    expect(pointInPolygon(5, 5, [0, 0, 10, 0, 0, 10])).toBe(false) // outside the triangle's hypotenuse
    expect(pointInPolygon(2, 2, [0, 0, 10, 0, 0, 10])).toBe(true)
  })
  it('returns the most specific candidate first', () => {
    const big: Candidate = { bbox: [0, 0, 100, 100], area: 10000, score: 1, polys: [[0, 0, 100, 0, 100, 100, 0, 100]] }
    const small: Candidate = { bbox: [40, 40, 20, 20], area: 400, score: 1, polys: [[40, 40, 60, 40, 60, 60, 40, 60]] }
    expect(candidatesAt(50, 50, [big, small])).toEqual([1, 0])
    expect(candidatesAt(10, 10, [big, small])).toEqual([0])
    expect(candidatesAt(200, 10, [big, small])).toEqual([])
  })
})
