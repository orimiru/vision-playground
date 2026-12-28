import { z } from 'zod'

const vec2 = z.tuple([z.number(), z.number()])
const localized = z.object({ ja: z.string(), en: z.string() })

export const referenceSchema = z.object({
  id: z.string(),
  kind: z.enum(['length', 'area']),
  label: localized,
  /** Exact image positions of the known corners (continuous image coordinates). */
  points: z.array(vec2).min(2),
  /** Millimetres, or mm² for kind "area". */
  trueValue: z.number().positive(),
  measuredValue: z.number(),
  errorPct: z.number(),
})

export const planarDataSchema = z.object({
  mode: z.literal('planar'),
  unit: z.literal('mm'),
  /** 3x3 row-major, image (x, y, 1) -> millimetres on the reference plane. */
  homography: z.array(z.number()).length(9),
  planePolygon: z.array(vec2).min(3),
  resolutionLimitMmPerPx: z.number(),
  marker: z.object({
    dictionary: z.string(),
    sizeMm: z.number(),
    detected: z.array(z.object({ id: z.number(), corners: z.array(vec2).length(4) })).min(1),
  }),
  calibration: z.object({ method: z.string(), views: z.number(), rmsPx: z.number() }),
  distortion: z.literal('removed'),
  topView: z.object({ pxPerMm: z.number().positive(), originMm: vec2, width: z.number().int(), height: z.number().int() }),
  references: z.array(referenceSchema),
})

export const rgbdDataSchema = z.object({
  mode: z.literal('rgbd'),
  /** Only measured sensor depth is supported; an estimate would need its own mode and label. */
  depthKind: z.literal('sensor'),
  sensor: z.string(),
  intrinsics: z.object({ fx: z.number().positive(), fy: z.number().positive(), cx: z.number(), cy: z.number() }),
  depth: z.object({
    width: z.number().int().positive(),
    height: z.number().int().positive(),
    unitsPerMetre: z.number().positive(),
    validFraction: z.number(),
    nearMm: z.number(),
    farMm: z.number(),
    colorStops: z.array(z.string()).min(2),
    windowRadius: z.number().int().nonnegative(),
    minValidFraction: z.number(),
  }),
  pointCloud: z.object({ count: z.number().int().positive(), stride: z.number().int() }),
  frame: z.object({ sequence: z.string(), rgbTimestamp: z.string(), depthTimestamp: z.string() }),
  references: z.array(referenceSchema),
})

export const sampleDataSchema = z.discriminatedUnion('mode', [planarDataSchema, rgbdDataSchema])

export type Reference = z.infer<typeof referenceSchema>
export type PlanarData = z.infer<typeof planarDataSchema>
export type RgbdData = z.infer<typeof rgbdDataSchema>
export type SampleData = z.infer<typeof sampleDataSchema>
