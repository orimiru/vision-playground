import { z } from 'zod'

const estSchema = z.object({ cx: z.number(), cy: z.number(), l: z.number().positive(), w: z.number().positive(), yaw: z.number(), top: z.number() })

export const segmentSchema = z.object({
  id: z.number().int(),
  /** Flat [x0, y0, x1, y1, ...] outline in pixels of the published image (from the segmentation model). */
  polygon: z.array(z.number()).min(6),
  /** Size and position from geometry (metres, container frame). */
  est: estSchema,
  /** The true box, when this region is the free top of exactly one box. */
  truth: z.object({ l: z.number(), w: z.number(), top: z.number() }).optional(),
})

export const sampleDataSchema = z.object({
  container: z.object({
    kind: z.enum(['truck', 'cage', 'pallet']),
    length: z.number().positive(),
    width: z.number().positive(),
    /** Usable load height above the floor, metres. */
    limit: z.number().positive(),
    /** Height-map cell size, metres. */
    cell: z.number().positive(),
  }),
  grid: z.object({ nx: z.number().int().positive(), ny: z.number().int().positive() }),
  floorThreshold: z.number().positive(),
  /** 3x4 row-major: container metres -> pixels of the published image. */
  projection: z.array(z.number()).length(12),
  pixelHeight: z.object({ width: z.number().int().positive(), height: z.number().int().positive(), noData: z.number().int() }),
  estimate: z.object({ volumeFill: z.number(), floorFill: z.number(), seenFraction: z.number() }),
  truth: z.object({
    volumeFill: z.number(),
    floorFill: z.number(),
    boxVolume: z.number(),
    capacity: z.number().positive(),
    boxCount: z.number().int(),
    /** Rows [cx, cy, yaw, l, w, z0, z1]. */
    boxes: z.array(z.array(z.number()).length(7)),
  }),
  segments: z.array(segmentSchema),
  cameras: z.array(
    z.object({ name: z.string(), role: z.enum(['overview', 'measure']), position: z.array(z.number()).length(3), references: z.number().int(), floorRmsMm: z.number() }),
  ),
  sensor: z.object({
    depthWidth: z.number().int(),
    depthHeight: z.number().int(),
    axialSigmaA: z.number(),
    axialSigmaB: z.number(),
    axialSigmaZ0: z.number(),
    edgeDropProbability: z.number(),
  }),
  evaluation: z.object({ scenes: z.number().int(), meanAbsErrorPt: z.number(), maxAbsErrorPt: z.number(), biasPt: z.number() }),
})

export type Segment = z.infer<typeof segmentSchema>
export type SampleData = z.infer<typeof sampleDataSchema>
