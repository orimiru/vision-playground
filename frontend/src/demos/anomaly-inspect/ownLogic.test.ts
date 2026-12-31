import { describe, expect, it } from 'vitest'
import fixture from './fixtures/ondevice-logic.json'
import metadata from './metadata'
import { bestSimilarity, cropFor, defaultThreshold, distances, gridFor, heatLevels, imageScore, MAX_ASPECT, patchTokens, toDisplay } from './ownLogic'

// Every expected number below was computed by fixtures/ondevice_ref.py (numpy), not by this code.
const dim = fixture.dim
const tokens = fixture.hidden.map((h, i) => patchTokens(Float32Array.from(h), fixture.patches[i]!, dim))
const close = (got: ArrayLike<number>, want: number[], digits = 5) => {
  expect(got.length).toBe(want.length)
  for (let i = 0; i < want.length; i++) expect(got[i]).toBeCloseTo(want[i]!, digits)
}

describe('on-device logic against the Python reference', () => {
  it('drops the first token and L2-normalises the rest', () => {
    close(tokens[0]!, fixture.tokens0)
    expect(() => patchTokens(new Float32Array(10), 3, dim)).toThrow(/unexpected model output/)
  })

  it('best similarity in both directions', () => {
    const { queryBest, bankBest } = bestSimilarity(tokens[0]!, tokens[1]!, dim)
    close(queryBest, fixture.pair01.aBest)
    close(bankBest, fixture.pair01.bBest)
  })

  it('patch distances and the image score of a photo against three registered photos', () => {
    const q = patchTokens(Float32Array.from(fixture.queryHidden), 20, dim)
    const dist = distances(tokens.map((t) => bestSimilarity(q, t, dim).queryBest))!
    close(dist, fixture.queryDistances)
    expect(imageScore(dist)).toBeCloseTo(fixture.queryScore, 6)
    expect(distances([])).toBeNull()
  })

  it('leave-one-out scores and the default threshold', () => {
    const loo = tokens.map((t, j) => imageScore(distances(tokens.filter((_, i) => i !== j).map((o) => bestSimilarity(t, o, dim).queryBest))!))
    close(loo, fixture.leaveOneOut)
    expect(defaultThreshold(loo)).toBeCloseTo(fixture.defaultThreshold, 6)
    expect(defaultThreshold([0.2])).toBeNull()
    expect(defaultThreshold([])).toBeNull()
  })

  it('image score = mean of the top 1 % (Python rounding of the count)', () => {
    for (const c of fixture.imageScore) {
      const d = Float64Array.from({ length: c.n }, (_, i) => (c.n === 1 ? 0 : i / (c.n - 1)) ** 2)
      expect(imageScore(d), `n=${c.n}`).toBeCloseTo(c.score, 9)
    }
    // order does not matter, and the input is not modified
    const d = [0.1, 0.9, 0.3]
    expect(imageScore(d)).toBeCloseTo(0.9, 12)
    expect(d).toEqual([0.1, 0.9, 0.3])
  })

  it('crop and patch grid for photo sizes', () => {
    for (const g of fixture.geometry) {
      const [w, h] = g.size as [number, number]
      const crop = cropFor(w, h)
      expect([crop.x, crop.y, crop.width, crop.height], `${w}×${h}`).toEqual(g.crop)
      expect(gridFor(crop.width, crop.height), `${w}×${h}`).toEqual(g.grid)
      expect(Math.max(crop.width, crop.height) / Math.min(crop.width, crop.height)).toBeLessThanOrEqual(MAX_ASPECT + 0.01)
      expect(Math.min(...gridFor(crop.width, crop.height))).toBe(32)
      expect(Math.max(...gridFor(crop.width, crop.height))).toBeLessThanOrEqual(48)
    }
  })
})

describe('display scale', () => {
  it('the default threshold reads 50 and heat levels are 2 × the display value', () => {
    expect(toDisplay(0.2, 0.2)).toBe(50)
    expect(toDisplay(0.3, 0.2)).toBeCloseTo(75, 9)
    expect(toDisplay(0.3, 0)).toBe(0)
    expect(Array.from(heatLevels([0, 0.1, 0.2, 0.4, 5], 0.2))).toEqual([0, 50, 100, 200, 255])
  })
})

describe('metadata', () => {
  it('declares the on-device mode next to the precomputed one', () => {
    expect(metadata.inferenceModes).toEqual(['precomputed', 'interactive', 'on-device'])
  })
})
