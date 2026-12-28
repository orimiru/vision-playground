import { z } from 'zod'

const localized = z.object({ ja: z.string(), en: z.string() })

export const roomObjectSchema = z.object({
  id: z.string(),
  category: z.string(),
  label: localized,
  /** Detector confidence, 0–1. */
  score: z.number(),
  /** Detector box [x, y, width, height] in image pixels. */
  box: z.tuple([z.number(), z.number(), z.number(), z.number()]),
  area: z.number(),
  shadowArea: z.number(),
  /** Object mask outlines, each a flat [x0, y0, x1, y1, ...] in image pixels. */
  polys: z.array(z.array(z.number())),
  /** Outlines of the repainted region (object + shadow, dilated). */
  removalPolys: z.array(z.array(z.number())),
  /** RGBA patch (inpainted with only this object removed), top-left corner at (x, y). */
  patch: z.object({ asset: z.string(), x: z.number(), y: z.number(), width: z.number(), height: z.number() }),
  /** Ids of objects standing on this one (transitive). Removing this object removes them too. */
  carries: z.array(z.string()),
  /** Ids of objects whose repaint regions touch this one. */
  neighbors: z.array(z.string()),
  /** Ids of neighbouring objects standing behind this one. */
  behind: z.array(z.string()),
  /** True when the detector's category was corrected by hand. */
  labelCorrected: z.boolean(),
  inpainting: z.object({ method: z.enum(['lama', 'sdxl', 'sdxl+lama']) }),
})

export const objectsFileSchema = z
  .object({ objects: z.array(roomObjectSchema).min(1), order: z.array(z.string()) })
  .refine((f) => {
    const ids = new Set(f.objects.map((o) => o.id))
    return ids.size === f.objects.length && f.order.length === ids.size && f.order.every((id) => ids.has(id)) && f.objects.every((o) => [...o.neighbors, ...o.behind, ...o.carries].every((n) => ids.has(n) && n !== o.id))
  }, 'order, neighbors, behind and carries must refer to the listed objects')

export const sampleDataSchema = z.object({
  numObjects: z.number(),
  notPublished: z.array(z.string()),
  composition: z.literal('front-aware-v3'),
})

export type RoomObject = z.infer<typeof roomObjectSchema>
