import { z } from 'zod'

const unit = z.number().min(0).max(1)

/** manifest.data of a Product Studio sample (see conventions.notes in the manifest). */
export const sampleDataSchema = z.object({
  /** Pixel size of cutout.webp. */
  cutout: z.object({ width: z.number().int().positive(), height: z.number().int().positive() }),
  /** [x, y, width, height] of the cut-out rectangle in original.webp pixels. */
  bbox: z.tuple([z.number(), z.number(), z.number().positive(), z.number().positive()]),
  /** Lowest opaque point per vertical band, as a fraction of the cut-out height; null = empty band. */
  contact: z.array(unit.nullable()).min(1),
  /** [left, right] fractions of the cut-out width that touch the ground. */
  footprint: z.tuple([unit, unit]).nullable(),
  /** Convex hull, fractions of the cut-out width/height. */
  hull: z.array(z.tuple([unit, unit])),
})

export type SampleData = z.infer<typeof sampleDataSchema>
