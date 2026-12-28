import { describe, expect, it } from 'vitest'
import { boxIou, extractRegions, heatColor, inheritKinds, renderHeat } from './regions'
import type { OfflineRegion } from './types'

// The same 8x6 map and expectations are asserted in tests/test_change_detection.py, so the
// browser and the offline pipeline cannot drift apart silently.
const W = 8
const H = 6
// prettier-ignore
const MAP = Uint8Array.from([
    0,   0,   0,   0,   0,   0,   0,   0,
    0, 200, 220,   0,   0,   0,   0,   0,
    0, 210,   0,   0,   0,   0,  90,   0,
    0,   0, 120,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0, 255, 255, 255,
    0,   0,   0,   0,   0, 255, 255, 255,
])

describe('extractRegions', () => {
  it('labels 8-connected components, largest first, in image pixels', () => {
    const r = extractRegions(MAP, W, H, 100, 1, 2)
    expect(r.map((x) => x.bbox)).toEqual([
      [10, 8, 6, 4], // the 3x2 block
      [2, 2, 4, 6], // 200/220/210 joined diagonally with 120
    ])
    expect(r.map((x) => x.area)).toEqual([24, 16])
    expect(r[0]!.score).toBeCloseTo(1)
    expect(r[1]!.score).toBeCloseTo((200 + 220 + 210 + 120) / 4 / 255)
    expect(r[0]!.centroid).toEqual([13, 10])
  })

  it('uses value >= threshold', () => {
    expect(extractRegions(MAP, W, H, 90).length).toBe(3)
    expect(extractRegions(MAP, W, H, 91).length).toBe(2)
    expect(extractRegions(MAP, W, H, 256).length).toBe(0)
  })

  it('raising the threshold splits a region and min-area drops the crumbs', () => {
    // at 121 the diagonal bridge (120) is gone: the L of three stays, the block stays
    expect(extractRegions(MAP, W, H, 121).map((x) => x.area)).toEqual([6, 3])
    expect(extractRegions(MAP, W, H, 121, 4).map((x) => x.area)).toEqual([6])
  })

  it('rejects a map that does not match its size', () => {
    expect(() => extractRegions(new Uint8Array(10), W, H, 1)).toThrow(/expected 48/)
  })

  it('handles a full-size map quickly without recursion', () => {
    const big = new Uint8Array(512 * 384).fill(255)
    const t0 = performance.now()
    const r = extractRegions(big, 512, 384, 128, 1, 2)
    expect(r).toHaveLength(1)
    expect(r[0]!.bbox).toEqual([0, 0, 1024, 768])
    expect(performance.now() - t0).toBeLessThan(500)
  })
})

describe('boxIou', () => {
  it('is 1 for identical, 0 for disjoint, and the ratio in between', () => {
    expect(boxIou([0, 0, 10, 10], [0, 0, 10, 10])).toBe(1)
    expect(boxIou([0, 0, 10, 10], [20, 20, 5, 5])).toBe(0)
    expect(boxIou([0, 0, 10, 10], [5, 0, 10, 10])).toBeCloseTo(50 / 150)
    expect(boxIou([0, 0, 0, 0], [0, 0, 0, 0])).toBe(0)
  })
})

describe('inheritKinds', () => {
  const offline: OfflineRegion[] = [
    { id: 'f1', bbox: [0, 0, 20, 20], area: 400, score: 0.8, centroid: [10, 10], polygon: [], kind: 'removed' },
    { id: 'f2', bbox: [100, 100, 20, 20], area: 400, score: 0.8, centroid: [110, 110], polygon: [], kind: 'moved', pair: 'f3', role: 'from' },
  ]
  const live = (bbox: [number, number, number, number]) => ({ bbox, area: bbox[2] * bbox[3], score: 0.5, centroid: [0, 0] as [number, number] })

  it('takes the kind of the most-overlapping offline region', () => {
    const out = inheritKinds([live([2, 2, 16, 16]), live([95, 95, 30, 30])], offline)
    expect(out.map((r) => [r.kind, r.from])).toEqual([
      ['removed', 'f1'],
      ['moved', 'f2'],
    ])
  })

  it('falls back to "changed" when nothing was decided offline for that place', () => {
    const r = inheritKinds([live([50, 50, 10, 10])], offline)[0]!
    expect(r.kind).toBe('changed')
    expect(r.from).toBeUndefined()
  })
})

describe('heat overlay', () => {
  it('ramps from dark to bright and clamps', () => {
    expect(heatColor(-1)).toEqual(heatColor(0))
    expect(heatColor(2)).toEqual([252, 255, 164])
    const sum = (c: number[]) => c[0]! + c[1]! + c[2]!
    expect(sum(heatColor(0.9))).toBeGreaterThan(sum(heatColor(0.1)))
  })

  it('draws values at or above the threshold opaque and the rest faint', () => {
    const out = new Uint8ClampedArray(3 * 4)
    renderHeat(Uint8Array.from([0, 99, 100]), 100, out)
    expect(out[3]).toBe(0)
    expect(out[7]).toBeLessThan(120)
    expect(out[11]).toBe(215)
  })
})
