import { z } from 'zod'

const bbox = z.tuple([z.number(), z.number(), z.number(), z.number()])
const point = z.tuple([z.number(), z.number()])
const size = z.tuple([z.number().int().positive(), z.number().int().positive()])

export const kindSchema = z.enum(['added', 'removed', 'moved', 'changed'])
export type Kind = z.infer<typeof kindSchema>

export const methodSchema = z.enum(['rgb', 'feature'])
export type Method = z.infer<typeof methodSchema>

/** A region the offline pipeline extracted at the default threshold. Boxes are [x, y, w, h] in before-photo pixels. */
const regionSchema = z.object({
  id: z.string(),
  bbox,
  area: z.number(),
  score: z.number(),
  centroid: point,
  polygon: z.array(point),
  kind: kindSchema,
  /** id of the other half of a moved object */
  pair: z.string().optional(),
  role: z.enum(['from', 'to']).optional(),
})

const methodDataSchema = z.object({
  defaultThreshold: z.number().int().min(0).max(255),
  /** minimum region area, in map pixels */
  minArea: z.number().int().positive(),
  regions: z.array(regionSchema),
})

export const sampleDataSchema = z.object({
  imageSize: size,
  mapSize: size,
  /** image pixels per map pixel */
  mapScale: z.number().positive(),
  /** row-major 3x3, after-photo pixel → before-photo pixel */
  homographyAfterToBefore: z.array(z.array(z.number()).length(3)).length(3),
  /** outline of the after photo in the before frame, clockwise from its top-left corner */
  afterOutlineInBefore: z.array(point).length(4),
  registration: z.object({
    keypointsBefore: z.number(),
    keypointsAfter: z.number(),
    matches: z.number(),
    inliers: z.number(),
    validFraction: z.number(),
  }),
  methods: z.object({ rgb: methodDataSchema, feature: methodDataSchema }),
})

/** The answer key. Written by the script that edited the photos — never by a model. */
export const truthSchema = z.object({
  provenance: z.string(),
  note: z.string(),
  changes: z.array(
    z.object({
      id: z.string(),
      kind: kindSchema,
      label: z.object({ ja: z.string(), en: z.string() }),
      parts: z.array(z.object({ role: z.enum(['at', 'from', 'to']), bbox, polygons: z.array(z.array(point)) })).min(1),
    }),
  ),
})

/** Rows: [xAfter, yAfter, xBefore, yBefore, inlier(0|1)]; after coords are in the unaligned after photo. */
export const matchesSchema = z.object({ pairs: z.array(z.tuple([z.number(), z.number(), z.number(), z.number(), z.number()])) })

export type SampleData = z.infer<typeof sampleDataSchema>
export type OfflineRegion = z.infer<typeof regionSchema>
export type Truth = z.infer<typeof truthSchema>
export type TruthItem = Truth['changes'][number]
export type Box = z.infer<typeof bbox>
