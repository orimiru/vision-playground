import { z } from 'zod'

export const candidateSchema = z.object({
  /** [x, y, width, height] in image pixels, origin top-left. */
  bbox: z.tuple([z.number(), z.number(), z.number(), z.number()]),
  area: z.number(),
  score: z.number(),
  /** Outer contours, each a flat [x0, y0, x1, y1, ...] in image pixels. */
  polys: z.array(z.array(z.number())),
})

export const candidatesFileSchema = z.object({
  candidates: z.array(candidateSchema),
  /** Index pairs where one mask mostly covers the other (object/part/group). */
  overlaps: z.array(z.tuple([z.number(), z.number()])),
})

export const sampleDataSchema = z.object({ numCandidates: z.number(), featureDim: z.number() })

export type Candidate = z.infer<typeof candidateSchema>
