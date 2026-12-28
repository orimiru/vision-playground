import { describe, expect, it } from 'vitest'
import { sampleDataSchema } from './types'
import {
  boundingRadius,
  decodePoints,
  formatCount,
  frameDistance,
  isViewMode,
  lightDirection,
  orbitPosition,
  paintedFraction,
  reductionPercent,
  VIEW_MODES,
  viewModeConfig,
} from './viewer-logic'

describe('camera framing', () => {
  it('bounding sphere of a box', () => {
    const { center, radius } = boundingRadius([-0.5, -0.2, -0.1], [0.5, 0.2, 0.1])
    expect(center).toEqual([0, 0, 0])
    expect(radius).toBeCloseTo(Math.hypot(1, 0.4, 0.2) / 2)
  })

  it('fits the sphere exactly at margin 1 for a square viewport', () => {
    const d = frameDistance(1, 60, 1, 1)
    expect(d).toBeCloseTo(2) // sin(30°) = 0.5
  })

  it('moves back on a portrait viewport, not on a landscape one', () => {
    const square = frameDistance(1, 35, 1)
    expect(frameDistance(1, 35, 0.5)).toBeGreaterThan(square)
    expect(frameDistance(1, 35, 2)).toBeCloseTo(square)
  })

  it('scales with the object and the margin', () => {
    expect(frameDistance(2, 35, 1)).toBeCloseTo(2 * frameDistance(1, 35, 1))
    expect(frameDistance(1, 35, 1, 1.3)).toBeGreaterThan(frameDistance(1, 35, 1, 1.0))
  })

  it('orbit convention matches the pipeline (azimuth 0 = +z, 90 = +x, elevation up)', () => {
    const close = (a: number[], b: number[]) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i]!))
    close(orbitPosition([0, 0, 0], 2, 0, 0), [0, 0, 2])
    close(orbitPosition([0, 0, 0], 2, 90, 0), [2, 0, 0])
    close(orbitPosition([0, 0, 0], 2, 0, 90), [0, 2 * Math.sin((89 * Math.PI) / 180), 2 * Math.cos((89 * Math.PI) / 180)])
    close(orbitPosition([1, 1, 1], 2, 180, 0), [1, 1, -1])
  })

  it('light direction is a unit vector above the horizon', () => {
    for (const az of [0, 45, 200, 359]) {
      const d = lightDirection(az)
      expect(Math.hypot(...d)).toBeCloseTo(1)
      expect(d[1]).toBeCloseTo(Math.SQRT1_2)
    }
  })
})

describe('view modes', () => {
  it('every mode has a config; only the point view hides the mesh', () => {
    for (const m of VIEW_MODES) expect(viewModeConfig(m).object).toBe(m === 'points' ? 'points' : 'mesh')
  })

  it('maps modes to materials and lighting', () => {
    expect(viewModeConfig('textured')).toEqual({ object: 'mesh', material: 'textured', lit: true })
    expect(viewModeConfig('clay')).toEqual({ object: 'mesh', material: 'clay', lit: true })
    expect(viewModeConfig('wireframe')).toMatchObject({ material: 'wire', lit: false })
    expect(viewModeConfig('normals')).toMatchObject({ material: 'normal', lit: false })
  })

  it('guards strings', () => {
    expect(isViewMode('clay')).toBe(true)
    expect(isViewMode('xray')).toBe(false)
  })
})

describe('stats and data', () => {
  it('formats counts', () => {
    expect(formatCount(519280, 'ja')).toBe('519,280')
    expect(formatCount(26000, 'en')).toBe('26,000')
  })

  it('reduction percentage', () => {
    expect(reductionPercent(519280, 26000)).toBe(95)
    expect(reductionPercent(100, 100)).toBe(0)
    expect(reductionPercent(0, 10)).toBe(0)
  })

  it('decodes quantised points', () => {
    const p = decodePoints(new Int16Array([32767, -32767, 0, 16384]), 0.5)
    expect(p[0]).toBeCloseTo(0.5)
    expect(p[1]).toBeCloseTo(-0.5)
    expect(p[2]).toBe(0)
    expect(p[3]).toBeCloseTo(0.25, 4)
  })

  it('painted fraction counts pixels with any alpha', () => {
    const px = new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 200, 10, 10, 255, 0, 0, 0, 0])
    expect(paintedFraction(px)).toBe(0.25)
    expect(paintedFraction(new Uint8Array(0))).toBe(0)
  })

  it('validates manifest.data and rejects a wrong shape', () => {
    const stats = { vertices: 10, faces: 20, components: 1, boundaryEdges: 0 }
    const ok = {
      version: 1,
      stats: { raw: stats, cleaned: stats, reduced: stats },
      floaters: { components: 2, componentsKept: 1, facesRemoved: 12 },
      exportedVertices: 14,
      exportedFaces: 20,
      textureSize: 1024,
      pointCount: 100,
      pointHalfExtent: 0.5,
      inputView: { azimuthDeg: 65, elevationDeg: 10 },
      generation: { timingSec: { totalSec: 17.2 }, vramMb: { peakDeviceUsedMb: 10279 } },
    }
    expect(sampleDataSchema.parse(ok).exportedFaces).toBe(20)
    expect(sampleDataSchema.safeParse({ ...ok, pointCount: 0 }).success).toBe(false)
    expect(sampleDataSchema.safeParse({ ...ok, inputView: undefined }).success).toBe(false)
    expect(sampleDataSchema.safeParse(undefined).success).toBe(false)
  })
})
