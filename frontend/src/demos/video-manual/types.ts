import { z } from 'zod'

const localized = z.object({ ja: z.string().min(1), en: z.string().min(1) })

export const stepSchema = z.object({
  /** 1-based. */
  index: z.number().int().positive(),
  /** Seconds from the start of the video; the step covers [start, end). */
  start: z.number().nonnegative(),
  end: z.number().positive(),
  title: localized,
  instruction: localized,
  /** Key of the keyframe image in manifest.assets. */
  keyframe: z.string().min(1),
  /** Seconds; seeking here shows exactly the keyframe. */
  keyframeTime: z.number().nonnegative(),
})

export const stepsFileSchema = z
  .object({
    fps: z.number().positive(),
    frameCount: z.number().int().positive(),
    duration: z.number().positive(),
    task: localized,
    steps: z.array(stepSchema).min(1),
  })
  .superRefine((doc, ctx) => {
    let prev = 0
    doc.steps.forEach((s, i) => {
      if (s.index !== i + 1) ctx.addIssue({ code: 'custom', message: `step ${i}: index must be ${i + 1}` })
      if (Math.abs(s.start - prev) > 1e-6) ctx.addIssue({ code: 'custom', message: `step ${s.index}: not contiguous` })
      if (s.end <= s.start) ctx.addIssue({ code: 'custom', message: `step ${s.index}: end before start` })
      if (s.keyframeTime < s.start || s.keyframeTime >= s.end) ctx.addIssue({ code: 'custom', message: `step ${s.index}: keyframe outside step` })
      prev = s.end
    })
    if (Math.abs(prev - doc.duration) > 1e-6) ctx.addIssue({ code: 'custom', message: 'steps do not cover the video' })
  })

export const signalFileSchema = z
  .object({
    /** Seconds between samples; value k belongs to time k·dt. */
    dt: z.number().positive(),
    change: z.array(z.number()).min(2),
    motion: z.array(z.number()),
    threshold: z.number(),
    boundaries: z.array(z.object({ time: z.number(), strength: z.number(), forced: z.boolean() })),
  })
  .refine((s) => s.motion.length === s.change.length, 'motion and change differ in length')

export type Step = z.infer<typeof stepSchema>
export type StepsFile = z.infer<typeof stepsFileSchema>
export type SignalFile = z.infer<typeof signalFileSchema>
export type Lang = 'ja' | 'en'
