import { z } from 'zod'

const meshStats = z.object({
  vertices: z.number().int().nonnegative(),
  faces: z.number().int().nonnegative(),
  components: z.number().int().nonnegative(),
  boundaryEdges: z.number().int().nonnegative(),
})

/** manifest.data written by pipelines/image-to-3d/pipeline.py. */
export const sampleDataSchema = z.object({
  version: z.literal(1),
  /** raw = as decoded by the model, cleaned = floaters removed, reduced = after decimation. */
  stats: z.object({ raw: meshStats, cleaned: meshStats, reduced: meshStats }),
  floaters: z.object({ components: z.number().int(), componentsKept: z.number().int(), facesRemoved: z.number().int() }),
  /** Vertex / triangle counts of model.glb (UV seams duplicate some vertices). */
  exportedVertices: z.number().int().positive(),
  exportedFaces: z.number().int().positive(),
  textureSize: z.number().int().positive(),
  pointCount: z.number().int().positive(),
  /** points.i16 value / 32767 * pointHalfExtent = coordinate in the mesh frame. */
  pointHalfExtent: z.number().positive(),
  /** Estimated orbit position that matches the photo; used for the initial camera. */
  inputView: z.object({ azimuthDeg: z.number(), elevationDeg: z.number() }),
  generation: z.object({
    timingSec: z.object({ totalSec: z.number() }),
    vramMb: z.object({ peakDeviceUsedMb: z.number() }),
  }),
})

export type SampleData = z.infer<typeof sampleDataSchema>
