import { describe, expect, it } from 'vitest'
import { boxContains, formatTime, regionHitsPart, scoreRegions, scoreTaps, tapMargin } from './scoring'
import { matchesSchema, sampleDataSchema, truthSchema, type TruthItem } from './types'

const label = { ja: 'x', en: 'x' }
const TRUTH: TruthItem[] = [
  { id: 'cup', kind: 'removed', label, parts: [{ role: 'at', bbox: [100, 100, 40, 40], polygons: [] }] },
  {
    id: 'pen',
    kind: 'moved',
    label,
    parts: [
      { role: 'from', bbox: [300, 100, 20, 80], polygons: [] },
      { role: 'to', bbox: [500, 300, 80, 20], polygons: [] },
    ],
  },
  { id: 'lamp', kind: 'changed', label, parts: [{ role: 'at', bbox: [700, 500, 60, 60], polygons: [] }] },
]

describe('regionHitsPart (same rule as cd_postprocess.region_hits_part)', () => {
  it('accepts enough overlap', () => {
    expect(regionHitsPart([110, 110, 40, 40], [100, 100, 40, 40])).toBe(true) // IoU 900/2300
    expect(regionHitsPart([139, 139, 40, 40], [100, 100, 40, 40])).toBe(false) // touches a corner only
  })
  it('accepts a small box centred inside the truth box even with low IoU', () => {
    expect(regionHitsPart([115, 115, 10, 10], [100, 100, 40, 40])).toBe(true)
  })
  it('rejects a huge box that merely covers the truth box', () => {
    expect(regionHitsPart([0, 0, 240, 240], [100, 100, 40, 40])).toBe(false)
  })
})

describe('scoreRegions', () => {
  it('counts a moved object once and reports false alarms by index', () => {
    const s = scoreRegions(
      [
        [102, 98, 38, 44], // cup
        [300, 100, 20, 80], // pen (from)
        [500, 300, 80, 20], // pen (to)
        [900, 20, 30, 30], // nothing there
      ],
      TRUTH,
    )
    expect(s).toEqual({ items: 3, found: ['cup', 'pen'], missed: ['lamp'], falseAlarms: [3] })
  })
  it('no detections → everything missed, no false alarms', () => {
    expect(scoreRegions([], TRUTH)).toEqual({ items: 3, found: [], missed: ['cup', 'pen', 'lamp'], falseAlarms: [] })
  })
})

describe('scoreTaps', () => {
  it('a tap inside or within the margin of any part finds the item', () => {
    const s = scoreTaps(
      [
        [120, 120], // cup
        [590, 310], // 10 px right of pen "to" → within margin 12
        [10, 10], // miss
        [130, 130], // cup again: no double count, not a false alarm
      ],
      TRUTH,
      12,
    )
    expect(s.found).toEqual(['cup', 'pen'])
    expect(s.missed).toEqual(['lamp'])
    expect(s.falseAlarms).toEqual([2])
  })
  it('margin is finger-sized and scales with the image', () => {
    expect(tapMargin(200)).toBe(12)
    expect(tapMargin(1024)).toBeCloseTo(25.6)
  })
})

describe('helpers', () => {
  it('boxContains includes edges', () => {
    expect(boxContains([0, 0, 10, 10], 10, 10)).toBe(true)
    expect(boxContains([0, 0, 10, 10], 10.1, 10)).toBe(false)
    expect(boxContains([0, 0, 10, 10], 12, 5, 2)).toBe(true)
  })
  it('formatTime', () => {
    expect(formatTime(0)).toBe('0:00')
    expect(formatTime(59_999)).toBe('0:59')
    expect(formatTime(125_000)).toBe('2:05')
    expect(formatTime(-5)).toBe('0:00')
  })
})

describe('schemas', () => {
  const region = { id: 'f1', bbox: [0, 0, 4, 4], area: 16, score: 0.5, centroid: [2, 2], polygon: [[0, 0]], kind: 'added' }
  const method = { defaultThreshold: 96, minArea: 60, regions: [region], metrics: { anything: 1 } }
  const data = {
    imageSize: [1024, 768],
    mapSize: [512, 384],
    mapScale: 2,
    homographyAfterToBefore: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ],
    afterOutlineInBefore: [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ],
    registration: { keypointsBefore: 1, keypointsAfter: 1, matches: 1, inliers: 1, validFraction: 0.9, errorVsTruePx: { mean: 0.1 } },
    methods: { rgb: method, feature: method },
  }
  it('accept the pipeline output and ignore extra fields', () => {
    expect(sampleDataSchema.parse(data).methods.feature.regions[0]!.kind).toBe('added')
    expect(matchesSchema.parse({ columns: ['a'], pairs: [[1, 2, 3, 4, 1]] }).pairs).toHaveLength(1)
    expect(truthSchema.parse({ provenance: 'scripted-edit', note: 'n', changes: TRUTH }).changes).toHaveLength(3)
  })
  it('reject a wrong kind, a non-3x3 homography and an item without parts', () => {
    expect(() => sampleDataSchema.parse({ ...data, methods: { ...data.methods, rgb: { ...method, regions: [{ ...region, kind: 'vanished' }] } } })).toThrow()
    expect(() => sampleDataSchema.parse({ ...data, homographyAfterToBefore: [[1, 0, 0]] })).toThrow()
    expect(() => truthSchema.parse({ provenance: 'p', note: 'n', changes: [{ ...TRUTH[0], parts: [] }] })).toThrow()
  })
})
