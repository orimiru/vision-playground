import { z } from 'zod'

const vec3 = z.tuple([z.number(), z.number(), z.number()])
const pose7 = z.array(z.number()).length(7)

export const outcomeSchema = z.enum(['success', 'wrong-tray', 'dropped', 'missed', 'holding'])

const link = z.object({
  name: z.string(),
  /** index into links, −1 = world */
  parent: z.number().int(),
  /** joint frame in the parent link frame: x y z, quaternion x y z w */
  origin: pose7,
  type: z.enum(['revolute', 'prismatic', 'fixed']),
  axis: vec3,
  /** index into the 9 recorded joint values, −1 if fixed */
  dof: z.number().int(),
})

const stats = {
  episodes: z.number().int().positive(),
  success: z.number().int().nonnegative(),
  outcomes: z.record(z.string(), z.number().int()),
  interval95: z.tuple([z.number(), z.number()]),
}

const group = z.discriminatedUnion('kind', [
  z.object({ id: z.string(), kind: z.literal('demo'), episodes: z.number().int().positive() }),
  z.object({ id: z.string(), kind: z.literal('expert'), ...stats }),
  z.object({ id: z.string(), kind: z.literal('policy'), demos: z.number().int().positive(), trainFrames: z.number().int().positive(), ...stats }),
])

const episode = z.object({
  group: z.string(),
  seed: z.number().int(),
  color: z.enum(['red', 'blue']),
  outcome: outcomeSchema,
  /** first frame in recordings.i16 */
  offset: z.number().int().nonnegative(),
  frames: z.number().int().positive(),
  /** where the cube started (world x, y) */
  start: z.tuple([z.number(), z.number()]),
})

export const sampleDataSchema = z.object({
  version: z.literal(1),
  robot: z.object({ name: z.string(), url: z.string(), commit: z.string(), license: z.string(), licenseUrl: z.string(), notice: z.string() }),
  simulator: z.object({ name: z.string(), physics: z.string(), physicsHz: z.number(), rendering: z.string() }),
  scene: z.object({
    table: z.object({ center: vec3, size: vec3 }),
    trays: z.array(z.object({ name: z.string(), color: vec3, slabs: z.array(z.object({ center: vec3, size: vec3 })) })),
    cube: z.object({ size: z.number().positive(), colors: z.record(z.string(), vec3) }),
    pickArea: z.tuple([z.number(), z.number(), z.number(), z.number()]),
    rule: z.record(z.string(), z.string()),
  }),
  camera: z.object({
    k: z.array(vec3).length(3),
    camToWorld: z.array(z.tuple([z.number(), z.number(), z.number(), z.number()])).length(4),
    width: z.number().int().positive(),
    height: z.number().int().positive(),
  }),
  links: z.array(link).min(1),
  fkCheck: z.object({ q: z.array(z.number()).length(9), poses: z.array(pose7) }),
  recording: z.object({
    fps: z.number().positive(),
    stride: z.literal(16),
    frameCount: z.number().int().positive(),
    armScale: z.number().positive(),
    fingerScale: z.number().positive(),
    positionScale: z.number().positive(),
    quaternionScale: z.number().positive(),
  }),
  groups: z.array(group).min(1),
  episodes: z.array(episode).min(1),
  policy: z.object({
    controlHz: z.number(),
    chunk: z.number().int(),
    imageSize: z.tuple([z.number().int(), z.number().int()]),
    demonstrationsCollected: z.number().int(),
    demonstrationsSuccessful: z.number().int(),
    steps: z.number().int(),
    batch: z.number().int(),
    parameters: z.number().int(),
  }),
})

export type SampleData = z.infer<typeof sampleDataSchema>
export type Link = z.infer<typeof link>
export type Group = z.infer<typeof group>
export type PolicyGroup = Extract<Group, { kind: 'policy' }>
export type ExpertGroup = Extract<Group, { kind: 'expert' }>
export type Episode = z.infer<typeof episode>
export type Outcome = z.infer<typeof outcomeSchema>
export type Recording = SampleData['recording']
