import { z } from 'zod'

const localized = z.object({ ja: z.string(), en: z.string() })

export const itemSchema = z.object({
  /** Manifest asset key of the photo. */
  file: z.string(),
  /** True when the dataset labels this product as defective. */
  defect: z.boolean(),
  /** Anomaly score on the display scale (default threshold = 50). */
  score: z.number(),
  types: z.array(localized),
  /** Defect outlines from the dataset: polygons, flat [x0, y0, x1, y1, ...] in image pixels. */
  truth: z.array(z.array(z.number())),
  sourceFile: z.string(),
})

export const itemsFileSchema = z.object({
  items: z.array(itemSchema),
  /** Every test image of the category, published or not. */
  all: z.object({ scores: z.array(z.number()), defect: z.array(z.boolean()) }),
})

export const sampleDataSchema = z.object({
  trainGood: z.number(),
  memoryImages: z.number(),
  calibrationImages: z.number(),
  memoryPatches: z.number(),
  testGood: z.number(),
  testDefect: z.number(),
  imageAuroc: z.number(),
  pixelAuroc: z.number(),
  defaultThreshold: z.number(),
  /** [gridWidth, gridHeight] of the heat maps. */
  grid: z.tuple([z.number().int().positive(), z.number().int().positive()]),
  thumb: z.object({ width: z.number(), height: z.number(), columns: z.number().int().positive() }),
  attribution: z.string(),
})

export type Item = z.infer<typeof itemSchema>
export type SampleData = z.infer<typeof sampleDataSchema>
