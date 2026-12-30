import type { Lang, Step } from './types'

/** Index (0-based) of the step playing at time t. Steps are contiguous half-open [start, end). */
export function currentStepIndex(steps: readonly Pick<Step, 'start' | 'end'>[], t: number): number {
  if (steps.length === 0) return -1
  if (!(t > 0)) return 0
  let lo = 0
  let hi = steps.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (t < steps[mid]!.end) hi = mid
    else lo = mid + 1
  }
  return lo
}

export interface Segment {
  /** Percent of the bar. */
  left: number
  width: number
}

/** Timeline segments proportional to step duration; together they fill exactly 100 %. */
export function timelineLayout(steps: readonly Pick<Step, 'start' | 'end'>[], duration: number): Segment[] {
  if (!(duration > 0)) return steps.map(() => ({ left: 0, width: 0 }))
  return steps.map((s) => ({ left: (s.start / duration) * 100, width: ((s.end - s.start) / duration) * 100 }))
}

/** Time for a horizontal position on the timeline (fraction 0–1 of its width), clamped inside the video. */
export function timeAtFraction(fraction: number, duration: number): number {
  const f = Math.min(1, Math.max(0, Number.isFinite(fraction) ? fraction : 0))
  return Math.min(f * duration, Math.max(0, duration - 0.05))
}

/** Where to seek so that a step is the current one: a hair after its start, never past its end. */
export function seekTimeForStep(step: Pick<Step, 'start' | 'end'>): number {
  return Math.min(step.start + 0.02, (step.start + step.end) / 2)
}

/** m:ss, rounded down — a player clock. */
export function formatClock(seconds: number): string {
  const s = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

/** A duration for people: "8 s" / "8秒", "1 min 5 s" / "1分5秒". Rounded to whole seconds, at least 1. */
export function formatDuration(seconds: number, lang: Lang): string {
  const s = Math.max(1, Math.round(Number.isFinite(seconds) ? seconds : 0))
  const m = Math.floor(s / 60)
  const r = s % 60
  if (lang === 'ja') return m ? `${m}分${r ? `${r}秒` : ''}` : `${r}秒`
  return m ? `${m} min${r ? ` ${r} s` : ''}` : `${r} s`
}

export interface StepText {
  title: string
  instruction: string
  /** "What to see when done" — may be empty. */
  check: string
}

/** Text shown for a step: the person's edit if there is one, otherwise the model output. */
export function resolveText(step: Step, lang: Lang, edit: StepText | undefined): StepText & { edited: boolean } {
  const original = { title: step.title[lang], instruction: step.instruction[lang], check: step.check[lang] }
  if (!edit) return { ...original, edited: false }
  const title = edit.title.trim() || original.title
  const instruction = edit.instruction.trim() || original.instruction
  const check = edit.check.trim() // the check may be deleted on purpose
  return { title, instruction, check, edited: title !== original.title || instruction !== original.instruction || check !== original.check }
}

/**
 * Make arbitrary (user-edited) text safe to drop into Markdown as plain inline text:
 * line breaks collapse to spaces, and every character Markdown or inline HTML could
 * interpret is backslash-escaped, so "# not a heading", "<b>", "[x](y)" or "1. " stay literal.
 */
export function escapeMarkdown(text: string): string {
  return text
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/[\\`*_{}[\]()#+\-.!|<>~&]/g, '\\$&')
}

export interface ManualStep extends StepText {
  index: number
  start: number
  end: number
  edited: boolean
  tools: readonly string[]
  /** Image URL or data URI of the keyframe. */
  image?: string
}

export interface ManualLabels {
  step: string
  time: string
  edited: string
  aiNotice: string
  source: string
  totalTime: string
  tools: string
  check: string
  /** Quality statement (reviewer's counts), already plain text; '' to omit. */
  quality: string
}

export interface ManualDoc {
  title: string
  lang: Lang
  duration: number
  steps: ManualStep[]
  /** Attribution line for the source video (already plain text). */
  source: string
  labels: ManualLabels
}

/**
 * The manual as one self-contained Markdown file. Keyframes are embedded as data URIs
 * through reference-style images, so the readable text stays at the top and the long
 * base64 definitions sit at the end of the file.
 */
export function buildMarkdown(doc: ManualDoc): string {
  const L = doc.labels
  const out: string[] = [`# ${escapeMarkdown(doc.title)}`, '', `> ${escapeMarkdown(L.aiNotice)}`, '']
  out.push(`- ${escapeMarkdown(L.totalTime)}: ${escapeMarkdown(formatDuration(doc.duration, doc.lang))}`)
  out.push(`- ${escapeMarkdown(L.source)}: ${escapeMarkdown(doc.source)}`)
  if (L.quality) out.push(`- ${escapeMarkdown(L.quality)}`)
  out.push('')
  const refs: string[] = []
  for (const s of doc.steps) {
    const mark = s.edited ? ` *(${escapeMarkdown(L.edited)})*` : ''
    out.push(`## ${escapeMarkdown(L.step)} ${s.index}: ${escapeMarkdown(s.title)}${mark}`, '')
    if (s.image) {
      out.push(`![${escapeMarkdown(L.step)} ${s.index}][step-${s.index}]`, '')
      refs.push(`[step-${s.index}]: ${s.image}`)
    }
    out.push(escapeMarkdown(s.instruction), '')
    if (s.tools.length) out.push(`- **${escapeMarkdown(L.tools)}**: ${s.tools.map(escapeMarkdown).join(doc.lang === 'ja' ? '、' : ', ')}`)
    if (s.check) out.push(`- **${escapeMarkdown(L.check)}**: ${escapeMarkdown(s.check)}`)
    if (s.tools.length || s.check) out.push('')
    out.push(`*${escapeMarkdown(L.time)}: ${formatClock(s.start)}–${formatClock(s.end)} (${escapeMarkdown(formatDuration(s.end - s.start, doc.lang))})*`, '')
  }
  if (refs.length) out.push(...refs, '')
  return out.join('\n')
}

/** Base64 of raw bytes (chunked: String.fromCharCode has an argument limit). */
export function bytesToBase64(bytes: Uint8Array): string {
  let bin = ''
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return btoa(bin)
}

/** File name for the exported manual, safe on every OS. */
export function manualFilename(sampleId: string, lang: Lang): string {
  return `manual-${sampleId.replace(/[^a-z0-9-]/gi, '')}-${lang}.md`
}

/** Points of an SVG polyline for a series sampled every dt seconds. */
export function seriesPoints(values: readonly number[], dt: number, duration: number, max: number, width: number, height: number): string {
  const top = max > 0 ? max : 1
  return values
    .map((v, k) => `${((Math.min(k * dt, duration) / duration) * width).toFixed(1)},${(height - (Math.min(Math.max(v, 0), top) / top) * height).toFixed(1)}`)
    .join(' ')
}

/** Index of the observation note covering time t (notes are contiguous windows); -1 when there are none. */
export function currentNoteIndex(notes: readonly { start: number; end: number }[], t: number): number {
  if (notes.length === 0) return -1
  const i = notes.findIndex((n) => t < n.end)
  return i === -1 ? notes.length - 1 : i
}
