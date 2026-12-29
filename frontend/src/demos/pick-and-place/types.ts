import { z } from 'zod'

const vec3 = z.tuple([z.number(), z.number(), z.number()])
const stepName = z.enum(['see', 'locate', 'grasp', 'move', 'place', 'done'])

const body = z.discriminatedUnion('kind', [
  z.object({ name: z.string(), kind: z.literal('link') }),
  z.object({
    name: z.string(),
    kind: z.literal('object'),
    shape: z.enum(['box', 'cylinder']),
    /** x, y, z extent in the object's own frame (m); a cylinder's diameter is size[0]. */
    size: vec3,
    /** sRGB 0..1 */
    color: vec3,
    colorName: z.string(),
    /** id of the detection that corresponds to this object, if vision found it */
    detection: z.number().int().nullable(),
  }),
])

const detection = z.object({
  id: z.number().int(),
  center: vec3,
  /** length ≥ width (top face), height above the table — metres */
  size: vec3,
  yaw: z.number(),
  shape: z.enum(['box', 'cylinder']),
  color: z.string(),
  rgb: z.tuple([z.number(), z.number(), z.number()]),
  bbox: z.tuple([z.number(), z.number(), z.number(), z.number()]),
  corners: z.array(vec3).length(4),
  class: z.string(),
  bin: z.string().nullable(),
})

const grasp = z.object({ position: vec3, yaw: z.number(), opening: z.number(), feasible: z.boolean() })
const errorStat = z.object({ mean: z.number(), max: z.number() })

/** manifest.data written by pipelines/pick-and-place/pipeline.py. World: metres, z up. */
export const sampleDataSchema = z.object({
  version: z.literal(1),
  robot: z.object({ name: z.string(), url: z.string(), commit: z.string(), license: z.string(), licenseUrl: z.string(), notice: z.string() }),
  simulator: z.object({ name: z.string(), physics: z.string(), physicsHz: z.number(), rendering: z.string() }),
  bodies: z.array(body).min(1),
  frameCount: z.number().int().positive(),
  duration: z.number().positive(),
  pointScale: z.number().positive(),
  pointCount: z.number().int().positive(),
  scene: z.object({
    table: z.object({ center: vec3, size: vec3 }),
    bins: z.array(z.object({ name: z.string(), slabs: z.array(z.object({ center: vec3, size: vec3 })) })),
    workspace: z.tuple([z.number(), z.number(), z.number(), z.number()]),
  }),
  camera: z.object({
    k: z.array(vec3).length(3),
    camToWorld: z.array(z.tuple([z.number(), z.number(), z.number(), z.number()])).length(4),
    width: z.number().int().positive(),
    height: z.number().int().positive(),
  }),
  rule: z.object({ by: z.enum(['color', 'size', 'shape']), bins: z.record(z.string(), z.string()), threshold: z.number().optional() }),
  detections: z.array(detection),
  grasps: z.array(grasp),
  order: z.array(z.number().int()),
  steps: z.array(z.object({ step: stepName, object: z.number().int().nullable(), t0: z.number(), t1: z.number() })).min(1),
  results: z.object({
    attempted: z.number().int(),
    detected: z.number().int(),
    objects: z.number().int(),
    placedCorrectly: z.number().int(),
    classifiedCorrectly: z.number().int(),
    positionErrorMm: errorStat,
    sizeErrorMm: errorStat,
    yawErrorDeg: errorStat.nullable(),
  }),
  ownCodeTimingMs: z.object({ perception: z.number(), planning: z.number() }),
})

export type SampleData = z.infer<typeof sampleDataSchema>
export type Detection = z.infer<typeof detection>
export type Grasp = z.infer<typeof grasp>
export type Step = SampleData['steps'][number]
export type StepName = z.infer<typeof stepName>
export type Body = z.infer<typeof body>
