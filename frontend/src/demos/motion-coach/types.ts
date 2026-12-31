import { z } from 'zod'
import { EXERCISES } from './logic/analysis'

/** `manifest.data` of a Motion Coach sample: how to read the precomputed pose track. */
export const sampleDataSchema = z.object({
  /** Which movement the clip shows: selects the metric, the thresholds and the wording. */
  exercise: z.enum(EXERCISES),
  view: z.enum(['side', 'front']),
  fps: z.number().positive(),
  frameCount: z.number().int().positive(),
  durationSec: z.number().positive(),
  /** Frame the poster image shows, so the skeleton can be drawn on it before the video plays. */
  posterFrame: z.number().int().nonnegative(),
  keypoints: z.array(z.string()).length(17),
  coordScale: z.number().positive(),
  scoreScale: z.number().positive(),
  faceBlurred: z.boolean(),
})

export type SampleData = z.infer<typeof sampleDataSchema>
