import { z } from 'zod'

const localized = z.object({ ja: z.string().min(1), en: z.string().min(1) })
const localizedOptional = z.object({ ja: z.string(), en: z.string() })
const localizedList = z.object({ ja: z.array(z.string().min(1)), en: z.array(z.string().min(1)) })
/** A reviewer's judgement of one generated step against a reference procedure (not model output). */
export const verdictSchema = z.enum(['right', 'partly', 'wrong'])

export const stepSchema = z.object({
  /** 1-based. */
  index: z.number().int().positive(),
  /** Seconds from the start of the video; the step covers [start, end). */
  start: z.number().nonnegative(),
  end: z.number().positive(),
  title: localized,
  instruction: localized,
  /** Tools and parts handled in the step (may be empty). */
  tools: localizedList,
  /** What the worker should see when the step is done; empty when the frames do not show it. */
  check: localizedOptional,
  /** Present only when the text was reviewed. */
  review: verdictSchema.optional(),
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
    /** Counts of the reviewer's verdicts; absent when this text has not been reviewed. */
    review: z
      .object({ right: z.number().int().nonnegative(), partly: z.number().int().nonnegative(), wrong: z.number().int().nonnegative(), reviewedOn: z.string(), method: z.string() })
      .optional(),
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
    if (doc.review && doc.review.right + doc.review.partly + doc.review.wrong !== doc.steps.length) ctx.addIssue({ code: 'custom', message: 'review counts do not add up to the number of steps' })
    if (doc.review && doc.steps.some((s) => !s.review)) ctx.addIssue({ code: 'custom', message: 'review counts without per-step verdicts' })
  })

/** What the model noted for each window of a few seconds while "watching" the video. */
export const notesFileSchema = z.object({
  framesPerNote: z.number().int().positive(),
  notes: z.array(z.object({ start: z.number().nonnegative(), end: z.number().positive(), text: localized })).min(1),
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
export type NotesFile = z.infer<typeof notesFileSchema>
export type Verdict = z.infer<typeof verdictSchema>
export type SignalFile = z.infer<typeof signalFileSchema>
export type Lang = 'ja' | 'en'
