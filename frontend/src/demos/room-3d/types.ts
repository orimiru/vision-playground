import { z } from 'zod'

const vec3 = z.tuple([z.number(), z.number(), z.number()])
const quat = z.tuple([z.number(), z.number(), z.number(), z.number()])

/** manifest.data written by pipelines/room-3d/pipeline.py. Frames and units: docs/demos/room-3d.md. */
export const sampleDataSchema = z.object({
  version: z.literal(1),
  splats: z.object({
    count: z.number().int().positive(),
    boundsMin: vec3,
    boundsMax: vec3,
    logScaleMin: z.number(),
    logScaleMax: z.number(),
  }),
  /** Field of view of the capture camera; the viewer uses the same so photo and 3D line up. */
  camera: z.object({ fovYDeg: z.number().positive(), aspect: z.number().positive() }),
  /** One three.js camera pose per keyframe, in capture order (viewer frame, metres). */
  cameras: z.array(z.object({ p: vec3, q: quat, heldOut: z.boolean() })).min(2),
  /** Photos shown in the strip; `camera` indexes `cameras`. */
  photos: z.array(z.object({ asset: z.string(), camera: z.number().int().nonnegative() })).min(1),
  /** Camera index the viewer opens on (one of the strip photos). */
  startCamera: z.number().int().nonnegative(),
  capture: z.object({
    sequenceFrames: z.number().int(),
    keyframes: z.number().int(),
    photosUsed: z.number().int(),
    photosHeldOut: z.number().int(),
    durationSec: z.number(),
    pathLengthM: z.number(),
  }),
  extentM: z.object({ width: z.number(), depth: z.number(), height: z.number() }),
  quality: z.object({ heldOutPsnrDb: z.number(), heldOutSsim: z.number(), heldOutDepthErrorCm: z.number() }),
  fitting: z.object({ iterations: z.number().int(), timingSec: z.object({ train: z.number(), total: z.number() }) }),
})

export type SampleData = z.infer<typeof sampleDataSchema>
