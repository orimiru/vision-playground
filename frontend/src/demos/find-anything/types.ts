import { z } from 'zod'

const point = z.tuple([z.number(), z.number()])

export const candidateSchema = z.object({
  /** [x, y, width, height] in image pixels, origin top-left. */
  bbox: z.tuple([z.number(), z.number(), z.number(), z.number()]),
  area: z.number(),
  /** SAM predicted IoU — quality of the region, not a search score. */
  score: z.number(),
  /** Outer contours, each a flat [x0, y0, x1, y1, ...] in image pixels. */
  polys: z.array(z.array(z.number())),
  /** Position on the 2-D semantic map, roughly within [-1, 1]. */
  map: point,
})

export const candidatesFileSchema = z.object({
  candidates: z.array(candidateSchema),
  /** Index pairs where one mask mostly covers the other (object/part/group). */
  overlaps: z.array(point),
})

export const querySchema = z.object({
  id: z.string(),
  ja: z.string(),
  en: z.string(),
  /** Hiragana reading, so a kanji word can be found by typing kana. */
  yomi: z.string().optional(),
  /** Manual label of the curated list: is the thing visible in the photo? */
  group: z.enum(['present', 'absent']),
  map: z.object({ ja: point, en: point }),
})

export const queriesFileSchema = z.object({ queries: z.array(querySchema).min(1) })

export const sampleDataSchema = z.object({
  numCandidates: z.number().int().positive(),
  numQueries: z.number().int().positive(),
  dim: z.number().int().positive(),
  /** Order of the language axis of the query-embedding array. */
  languages: z.tuple([z.literal('ja'), z.literal('en')]),
  /**
   * p = sigmoid(scale · dot(region, query) − baseline[language][region]):
   * a softmax of the query against generic prompts ("an object", …).
   */
  calibration: z.object({
    kind: z.literal('generic-baseline'),
    scale: z.number().positive(),
    defaultThreshold: z.number().min(0).max(1),
  }),
})

export type Candidate = z.infer<typeof candidateSchema>
export type Query = z.infer<typeof querySchema>
export type Calibration = z.infer<typeof sampleDataSchema>['calibration']
export type QueryLang = 'ja' | 'en'
