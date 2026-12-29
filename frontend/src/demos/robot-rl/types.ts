import { z } from 'zod'

const vec3 = z.tuple([z.number(), z.number(), z.number()])
const quat = z.tuple([z.number(), z.number(), z.number(), z.number()])

const link = z.object({
  name: z.string(),
  parent: z.string().nullable(),
  /** the link frame in its parent's frame before the joint moves: metres, quaternion x y z w */
  position: vec3,
  quaternion: quat,
  type: z.enum(['fixed', 'revolute', 'prismatic']),
  axis: vec3,
  /** index of this joint's value in a recorded frame; null for fixed joints */
  channel: z.number().int().nullable(),
})

const stage = z.object({
  iteration: z.number().int(),
  envSteps: z.number(),
  /** all evaluation episodes at this checkpoint */
  successes: z.number().int(),
  episodes: z.number().int().positive(),
  medianFinalDistanceCm: z.number(),
  /** per published episode */
  shownSuccess: z.array(z.boolean()),
  shownFinalDistanceCm: z.array(z.number()),
})

/** manifest.data written by pipelines/robot-rl/pipeline.py. World: metres, z up, origin at the robot base. */
export const sampleDataSchema = z.object({
  version: z.literal(1),
  robot: z.object({ name: z.string(), url: z.string(), commit: z.string(), license: z.string(), licenseUrl: z.string(), notice: z.string() }),
  simulator: z.object({ name: z.string(), physics: z.string(), physicsHz: z.number(), policyHz: z.number() }),
  task: z.object({
    cubeSize: z.number().positive(),
    successRadius: z.number().positive(),
    successHoldSeconds: z.number(),
    episodeSeconds: z.number().positive(),
    table: z.object({ center: vec3, size: vec3 }),
  }),
  kinematics: z.object({ links: z.array(link).min(1) }),
  recording: z.object({
    fps: z.number().positive(),
    frameCount: z.number().int().positive(),
    channels: z.number().int().positive(),
    scales: z.array(z.number()),
    cubeChannel: z.number().int(),
  }),
  stages: z.array(stage).min(2),
  episodes: z.array(z.object({ evalIndex: z.number().int(), cubeStart: vec3, target: vec3 })).min(1),
  /** the first `grid` published episodes are shown together */
  grid: z.number().int().positive(),
  /** one episode the final policy failed (failure.i16), if any was found */
  failure: z
    .object({ from: z.enum(['test', 'stress']), target: vec3, finalDistanceCm: z.number(), closestDistanceCm: z.number() })
    .nullable(),
  /** the final policy on further random starts */
  stress: z.object({ episodes: z.number().int().positive(), successes: z.number().int(), medianFinalDistanceCm: z.number() }),
  curve: z.object({ iteration: z.array(z.number()), envSteps: z.array(z.number()), successRate: z.array(z.number()) }),
  training: z.object({
    algorithm: z.string(),
    library: z.string(),
    parallelEnvs: z.number().int(),
    stepsPerIteration: z.number().int(),
    iterations: z.number().int(),
    totalEnvSteps: z.number(),
    simulatedHours: z.number(),
    network: z.string(),
    parameters: z.number().int(),
    observations: z.number().int(),
    actions: z.number().int(),
  }),
  evaluation: z.object({ episodes: z.number().int(), successes: z.number().int() }),
})

export type SampleData = z.infer<typeof sampleDataSchema>
export type Link = z.infer<typeof link>
export type Stage = z.infer<typeof stage>
