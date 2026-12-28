import { describe, expect, it } from 'vitest'
import { clamp, cosine, l2normalize, mean, norm, row } from './vec'

describe('vec', () => {
  it('cosine similarity', () => {
    expect(cosine([1, 0], [1, 0])).toBeCloseTo(1)
    expect(cosine([1, 0], [0, 1])).toBeCloseTo(0)
    expect(cosine([1, 2], [-1, -2])).toBeCloseTo(-1)
    expect(cosine([3, 4], [6, 8])).toBeCloseTo(1)
    expect(cosine([0, 0], [1, 1])).toBe(0)
  })
  it('normalizes without dividing by zero', () => {
    expect(norm(l2normalize(new Float32Array([3, 4])))).toBeCloseTo(1)
    expect(Array.from(l2normalize(new Float32Array([0, 0])))).toEqual([0, 0])
  })
  it('row views and mean', () => {
    const m = new Float32Array([1, 2, 3, 4, 5, 6])
    expect(Array.from(row(m, 3, 1))).toEqual([4, 5, 6])
    expect(Array.from(mean([row(m, 3, 0), row(m, 3, 1)], 3))).toEqual([2.5, 3.5, 4.5])
    expect(clamp(5, 0, 1)).toBe(1)
  })
})
