import { z } from 'zod'

/** `manifest.data` of a Motion Coach sample: the clip only — no pose data is stored. */
export const sampleDataSchema = z.object({
  /** Which exercise the clip shows, to pick a sensible default graph. */
  suggest: z.enum(['squat', 'armRaise']),
  durationSec: z.number().nullable().optional(),
  fps: z.number().optional(),
})

export type SampleData = z.infer<typeof sampleDataSchema>
