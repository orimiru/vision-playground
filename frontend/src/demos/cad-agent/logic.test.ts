import { describe, expect, it } from 'vitest'
import bracket from '../../../public/demos/cad-agent/bracket/manifest.json'
import enclosure from '../../../public/demos/cad-agent/enclosure/manifest.json'
import hoseAdapter from '../../../public/demos/cad-agent/hose-adapter/manifest.json'
import partsTray from '../../../public/demos/cad-agent/parts-tray/manifest.json'
import en from './locales/en.json'
import ja from './locales/ja.json'
import {
  boundingRadius,
  clampStep,
  defaultValues,
  findVariant,
  formatBytes,
  formatGapPercent,
  formatMass,
  formatParameter,
  formatSize,
  formatVolumeCm3,
  frameDistance,
  nextStep,
  orbitPosition,
  paintedFraction,
  playStart,
  splitCommand,
} from './logic'
import metadata from './metadata'
import { sampleDataSchema } from './types'

describe('step replay', () => {
  it('advances one step at a time and stops after the last', () => {
    expect(nextStep(0, 3)).toBe(1)
    expect(nextStep(1, 3)).toBe(2)
    expect(nextStep(2, 3)).toBeNull()
    expect(nextStep(0, 1)).toBeNull()
  })
  it('starts from the first step when the replay is at its end, else continues', () => {
    expect(playStart(9, 10)).toBe(0)
    expect(playStart(3, 10)).toBe(3)
    expect(playStart(0, 1)).toBe(0)
  })
  it('clamps a step index into range', () => {
    expect(clampStep(-1, 5)).toBe(0)
    expect(clampStep(7, 5)).toBe(4)
    expect(clampStep(2.4, 5)).toBe(2)
    expect(clampStep(Number.NaN, 5)).toBe(0)
  })
})

describe('variants', () => {
  const variants = [
    { values: { L: 70, H: 24 }, mesh: 'a' },
    { values: { L: 90, H: 32 }, mesh: 'b' },
    { values: { L: 90, H: 44 }, mesh: 'c' },
  ]
  it('finds the variant with exactly the chosen values', () => {
    expect(findVariant(variants, { L: 90, H: 44 })?.mesh).toBe('c')
    expect(findVariant(variants, { H: 32, L: 90 })?.mesh).toBe('b')
  })
  it('returns undefined for a combination that was not precomputed', () => {
    expect(findVariant(variants, { L: 70, H: 44 })).toBeUndefined()
    expect(findVariant(variants, { L: 90 })).toBeUndefined()
  })
  it('collects the default value of every parameter', () => {
    expect(defaultValues([{ name: 'L', default: 90 }, { name: 'n', default: 3 }])).toEqual({ L: 90, n: 3 })
  })
})

describe('formatting', () => {
  it('formats parameters with and without a unit', () => {
    expect(formatParameter(90, 'mm')).toBe('90 mm')
    expect(formatParameter(3, '')).toBe('3')
  })
  it('formats sizes, volume, mass, gaps and file sizes', () => {
    expect(formatSize([90, 60, 48.4])).toBe('90 × 60 × 48.4')
    expect(formatSize([19.63, 17, 35])).toBe('19.6 × 17 × 35')
    expect(formatVolumeCm3(50592.47, 'en')).toBe('50.6')
    expect(formatVolumeCm3(3396.2, 'ja')).toBe('3.4')
    expect(formatMass(28.87, 'en')).toBe('28.9')
    expect(formatMass(122.2, 'ja')).toBe('122')
    expect(formatGapPercent(0.00012)).toBe('0.012')
    expect(formatGapPercent(1e-7)).toBe('<0.001')
    expect(formatBytes(315981)).toBe('316 KB')
    expect(formatBytes(1234567)).toBe('1.2 MB')
    expect(formatBytes(12)).toBe('1 KB')
  })
  it('splits a command into its name and parameters', () => {
    expect(splitCommand('solid.fillet {"radius":8,"name":"A B"}')).toEqual({ name: 'solid.fillet', params: '{"radius":8,"name":"A B"}' })
    expect(splitCommand('sketch.finish')).toEqual({ name: 'sketch.finish', params: '' })
  })
})

describe('camera', () => {
  it('bounds a box with a sphere', () => {
    const { center, radius } = boundingRadius([-1, -2, -2], [1, 2, 2])
    expect(center).toEqual([0, 0, 0])
    expect(radius).toBeCloseTo(3)
  })
  it('fits the sphere in the narrower direction', () => {
    const wide = frameDistance(1, 32, 2, 1)
    const tall = frameDistance(1, 32, 0.5, 1)
    expect(wide).toBeCloseTo(1 / Math.sin((16 * Math.PI) / 180))
    expect(tall).toBeGreaterThan(wide)
  })
  it('puts azimuth 0 on +z and positive azimuth towards +x, elevation up', () => {
    const p0 = orbitPosition([0, 0, 0], 2, 0, 0)
    expect(p0[0]).toBeCloseTo(0)
    expect(p0[2]).toBeCloseTo(2)
    const p90 = orbitPosition([1, 1, 1], 2, 90, 0)
    expect(p90[0]).toBeCloseTo(3)
    expect(p90[2]).toBeCloseTo(1)
    expect(orbitPosition([0, 0, 0], 2, 0, 30)[1]).toBeCloseTo(1)
  })
  it('counts painted pixels', () => {
    expect(paintedFraction(new Uint8Array([0, 0, 0, 0, 9, 9, 9, 255, 0, 0, 0, 1, 0, 0, 0, 0]))).toBe(0.5)
    expect(paintedFraction(new Uint8Array(0))).toBe(0)
  })
})

describe('locales and published data', () => {
  const keys = (o: unknown, prefix = ''): string[] =>
    o && typeof o === 'object' && !Array.isArray(o) ? Object.entries(o).flatMap(([k, v]) => keys(v, `${prefix}${k}.`)) : [prefix.slice(0, -1)]

  it('ja and en have the same keys and list lengths', () => {
    expect(keys(ja).sort()).toEqual(keys(en).sort())
    for (const k of ['howToUse', 'howItWorks', 'useCases', 'tech', 'limits'] as const) expect(ja[k].length).toBe(en[k].length)
  })
  it('never claims live generation, and says the result is a recording', () => {
    expect(en.ui.recordNote).toMatch(/during development/)
    expect(en.ui.recordNote).toMatch(/no AI is running here/)
    expect(ja.ui.recordNote).toMatch(/開発時/)
    expect(en.limits[0]).toMatch(/No AI is designing anything here and now/)
    expect(metadata.inferenceModes).toEqual(['precomputed', 'interactive'])
  })

  const published: Record<string, { data: unknown; assets: Record<string, { path: string }> }> = {
    enclosure,
    'hose-adapter': hoseAdapter,
    bracket,
    'parts-tray': partsTray,
  }
  it('covers every sample of the demo', () => {
    expect(Object.keys(published).sort()).toEqual([...(metadata.sampleOrder ?? [])].sort())
  })
  it.each(Object.keys(published))('published manifest of %s matches the schema and is self-consistent', (sample) => {
    const manifest = published[sample]!
    const data = sampleDataSchema.parse(manifest.data)
    // every mesh and download is a listed asset
    for (const s of data.steps) expect(manifest.assets[s.mesh]).toBeDefined()
    for (const v of data.variants) expect(manifest.assets[v.mesh]).toBeDefined()
    expect(manifest.assets[data.downloads.step.asset]?.path).toMatch(/\.step$/)
    expect(manifest.assets[data.downloads.threeMf.asset]?.path).toMatch(/\.3mf$/)
    // the full grid of parameter values exists, and the default one is the last step
    expect(data.variants.length).toBe(data.parameters.reduce((n, p) => n * p.values.length, 1))
    for (const p of data.parameters) expect(p.values).toContain(p.default)
    const def = findVariant(data.variants, defaultValues(data.parameters))
    expect(def?.mesh).toBe(data.steps.at(-1)?.mesh)
    // every published build passed the independent check
    for (const row of [...data.steps, ...data.variants]) {
      expect(row.check.closed).toBe(true)
      expect(row.check.volumeGap).toBeLessThan(5e-4)
    }
    // the material strings used by the page exist in both languages
    expect(Object.keys(ja.ui.materials)).toContain(data.material.name)
    expect(data.authoring.runs).toBeGreaterThanOrEqual(1 + data.authoring.corrections.length)
  })
})
