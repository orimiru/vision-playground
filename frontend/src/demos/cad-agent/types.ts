import { z } from 'zod'

const text = z.object({ ja: z.string(), en: z.string() })
const check = z.object({
  /** Volume of the exported triangle mesh, computed without the CAD kernel. */
  meshVolumeMm3: z.number(),
  /** |kernel − mesh| / larger. */
  volumeGap: z.number().nonnegative(),
  closed: z.boolean(),
})

const step = z.object({
  label: text,
  /** The exact commands of this step, one string each: `solid.fillet {"radius":8,…}`. */
  commands: z.array(z.string()).min(1),
  /** Key in manifest.assets of the model after this step. */
  mesh: z.string(),
  bodies: z.number().int().positive(),
  faces: z.number().int().positive(),
  /** Bounding box size in the CAD frame: x, y, z (z up). */
  sizeMm: z.tuple([z.number(), z.number(), z.number()]),
  volumeMm3: z.number().positive(),
  vertices: z.number().int().positive(),
  triangles: z.number().int().positive(),
  check,
})

const parameter = z.object({
  name: z.string(),
  label: text,
  /** "mm", or "" for a count. */
  unit: z.string(),
  default: z.number(),
  values: z.array(z.number()).min(1),
})

const variant = z.object({
  values: z.record(z.string(), z.number()),
  mesh: z.string(),
  /** Bounding box size in the CAD frame: x, y, z (z up). */
  sizeMm: z.tuple([z.number(), z.number(), z.number()]),
  volumeMm3: z.number().positive(),
  massG: z.number().positive(),
  bodies: z.number().int().positive(),
  faces: z.number().int().positive(),
  vertices: z.number().int().positive(),
  triangles: z.number().int().positive(),
  check,
})

const vec3 = z.tuple([z.number(), z.number(), z.number()])

/** manifest.data written by pipelines/cad-agent/pipeline.py. */
export const sampleDataSchema = z.object({
  version: z.literal(1),
  request: text,
  authoring: z.object({
    agent: z.string(),
    when: z.literal('development'),
    /** Runs of the command script while it was being written. */
    runs: z.number().int().positive(),
    /** Runs the CAD refused. */
    refused: z.number().int().nonnegative(),
    corrections: z.array(text),
  }),
  tool: z.object({ name: z.string(), version: z.string() }),
  material: z.object({ name: z.string(), densityGPerCm3: z.number().positive() }),
  steps: z.array(step).min(1),
  parameters: z.array(parameter).min(1),
  variants: z.array(variant).min(1),
  downloads: z.object({
    step: z.object({ asset: z.string(), roundTripVolumeGap: z.number() }),
    threeMf: z.object({ asset: z.string(), triangles: z.number().int(), volumeGap: z.number() }),
  }),
  /** Bounding box (GLB frame, y up) of every step and variant together. */
  frame: z.object({ min: vec3, max: vec3 }),
  view: z.object({ azimuthDeg: z.number(), elevationDeg: z.number() }),
  /** Shown under the measurements when the layout needs explaining (e.g. a lid drawn lifted off). */
  layoutNote: text.optional(),
})

export type SampleData = z.infer<typeof sampleDataSchema>
export type Variant = SampleData['variants'][number]
export type Parameter = SampleData['parameters'][number]
