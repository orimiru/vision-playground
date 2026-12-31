import { describe, expect, it } from 'vitest'
import {
  buildMarkdown,
  bytesToBase64,
  currentNoteIndex,
  currentStepIndex,
  escapeMarkdown,
  formatClock,
  formatDuration,
  manualFilename,
  resolveText,
  seekTimeForStep,
  seriesPoints,
  timeAtFraction,
  timelineLayout,
  type ManualDoc,
} from './logic'
import { notesFileSchema, signalFileSchema, stepsFileSchema, type Step } from './types'

const step = (index: number, start: number, end: number): Step => ({
  index,
  start,
  end,
  title: { ja: `見出し${index}`, en: `Title ${index}` },
  instruction: { ja: `説明${index}します。`, en: `Do thing ${index}.` },
  tools: { ja: ['ドライバー'], en: ['screwdriver'] },
  check: { ja: `確認${index}。`, en: `Check ${index}.` },
  keyframe: `keyframe-0${index}`,
  keyframeTime: (start + end) / 2,
})
const STEPS = [step(1, 0, 4.25), step(2, 4.25, 10), step(3, 10, 12.5)]

describe('currentStepIndex', () => {
  it('uses half-open [start, end) ranges', () => {
    expect(currentStepIndex(STEPS, 0)).toBe(0)
    expect(currentStepIndex(STEPS, 4.249)).toBe(0)
    expect(currentStepIndex(STEPS, 4.25)).toBe(1)
    expect(currentStepIndex(STEPS, 9.99)).toBe(1)
    expect(currentStepIndex(STEPS, 10)).toBe(2)
  })
  it('clamps outside the video and survives bad input', () => {
    expect(currentStepIndex(STEPS, -3)).toBe(0)
    expect(currentStepIndex(STEPS, 12.5)).toBe(2)
    expect(currentStepIndex(STEPS, 999)).toBe(2)
    expect(currentStepIndex(STEPS, Number.NaN)).toBe(0)
    expect(currentStepIndex([], 1)).toBe(-1)
  })
  it('seekTimeForStep lands inside the step', () => {
    for (const [i, s] of STEPS.entries()) expect(currentStepIndex(STEPS, seekTimeForStep(s))).toBe(i)
    expect(seekTimeForStep({ start: 1, end: 1.01 })).toBeCloseTo(1.005)
  })
})

describe('timeline', () => {
  it('segments are proportional and fill the bar', () => {
    const l = timelineLayout(STEPS, 12.5)
    expect(l[0]).toEqual({ left: 0, width: 34 })
    expect(l[1]!.left).toBeCloseTo(34)
    expect(l[1]!.width).toBeCloseTo(46)
    expect(l.reduce((a, s) => a + s.width, 0)).toBeCloseTo(100)
    expect(timelineLayout(STEPS, 0).every((s) => s.width === 0)).toBe(true)
  })
  it('maps a tap position to a time inside the video', () => {
    expect(timeAtFraction(0.5, 60)).toBe(30)
    expect(timeAtFraction(-1, 60)).toBe(0)
    expect(timeAtFraction(2, 60)).toBeCloseTo(59.95)
    expect(timeAtFraction(Number.NaN, 60)).toBe(0)
  })
  it('series points span the chart', () => {
    expect(seriesPoints([0, 1, 0.5], 1, 2, 1, 100, 10)).toBe('0.0,10.0 50.0,0.0 100.0,5.0')
    expect(seriesPoints([5], 1, 2, 0, 100, 10)).toBe('0.0,0.0') // max 0 → no division by zero, clamped
  })
})

describe('formatting', () => {
  it('clock', () => {
    expect(formatClock(0)).toBe('0:00')
    expect(formatClock(9.99)).toBe('0:09')
    expect(formatClock(75.2)).toBe('1:15')
    expect(formatClock(-1)).toBe('0:00')
    expect(formatClock(Number.NaN)).toBe('0:00')
  })
  it('durations in both languages', () => {
    expect(formatDuration(7.6, 'en')).toBe('8 s')
    expect(formatDuration(7.6, 'ja')).toBe('8秒')
    expect(formatDuration(65, 'en')).toBe('1 min 5 s')
    expect(formatDuration(65, 'ja')).toBe('1分5秒')
    expect(formatDuration(120, 'en')).toBe('2 min')
    expect(formatDuration(120, 'ja')).toBe('2分')
    expect(formatDuration(0.2, 'en')).toBe('1 s') // never "0 s" for a real step
  })
  it('file name', () => {
    expect(manualFilename('syphon-coffee', 'ja')).toBe('manual-syphon-coffee-ja.md')
    expect(manualFilename('../x y', 'en')).toBe('manual-xy-en.md')
  })
  it('base64', () => {
    expect(bytesToBase64(new Uint8Array([72, 105, 33]))).toBe('SGkh')
    const big = new Uint8Array(100_000).fill(65)
    expect(atob(bytesToBase64(big)).length).toBe(100_000)
  })
})

describe('resolveText', () => {
  const original = { title: 'Title 1', instruction: 'Do thing 1.', check: 'Check 1.' }
  it('returns model output when there is no edit', () => {
    expect(resolveText(STEPS[0]!, 'en', undefined)).toEqual({ ...original, edited: false })
    expect(resolveText(STEPS[0]!, 'ja', undefined).title).toBe('見出し1')
    expect(resolveText(STEPS[0]!, 'ja', undefined).check).toBe('確認1。')
  })
  it('marks a real change as edited, and an unchanged or emptied title/instruction as not', () => {
    expect(resolveText(STEPS[0]!, 'en', { ...original, title: 'New' })).toEqual({ ...original, title: 'New', edited: true })
    expect(resolveText(STEPS[0]!, 'en', { ...original }).edited).toBe(false)
    expect(resolveText(STEPS[0]!, 'en', { title: '   ', instruction: '', check: 'Check 1.' })).toEqual({ ...original, edited: false })
  })
  it('lets a person change or delete the check', () => {
    expect(resolveText(STEPS[0]!, 'en', { ...original, check: 'Cover sits flush.' })).toEqual({ ...original, check: 'Cover sits flush.', edited: true })
    expect(resolveText(STEPS[0]!, 'en', { ...original, check: '  ' })).toEqual({ ...original, check: '', edited: true })
  })
})

describe('currentNoteIndex', () => {
  const notes = [
    { start: 0, end: 4 },
    { start: 4, end: 8 },
    { start: 8, end: 10 },
  ]
  it('finds the window covering a time and clamps at the ends', () => {
    expect(currentNoteIndex(notes, 0)).toBe(0)
    expect(currentNoteIndex(notes, 3.99)).toBe(0)
    expect(currentNoteIndex(notes, 4)).toBe(1)
    expect(currentNoteIndex(notes, 99)).toBe(2)
    expect(currentNoteIndex([], 1)).toBe(-1)
  })
})

describe('escapeMarkdown', () => {
  it('neutralises markdown and html syntax', () => {
    expect(escapeMarkdown('# not a heading')).toBe('\\# not a heading')
    expect(escapeMarkdown('1. item')).toBe('1\\. item')
    expect(escapeMarkdown('[x](http://e.vil)')).toBe('\\[x\\]\\(http://e\\.vil\\)')
    expect(escapeMarkdown('<script>alert(1)</script>')).toBe('\\<script\\>alert\\(1\\)\\</script\\>')
    expect(escapeMarkdown('a*b_c`d|e~f&amp;')).toBe('a\\*b\\_c\\`d\\|e\\~f\\&amp;')
    expect(escapeMarkdown('back\\slash')).toBe('back\\\\slash')
  })
  it('collapses line breaks so text cannot start a new block', () => {
    expect(escapeMarkdown('line one\n\n## injected\r\n- item')).toBe('line one \\#\\# injected \\- item')
  })
  it('leaves Japanese text alone', () => {
    expect(escapeMarkdown('お湯を注ぎます。')).toBe('お湯を注ぎます。')
  })
})

describe('buildMarkdown', () => {
  const doc: ManualDoc = {
    title: 'Brewing coffee',
    lang: 'en',
    duration: 12.5,
    source: 'Video by Someone — CC BY 3.0 — https://example.org/v',
    labels: { step: 'Step', time: 'Time', edited: 'Edited by a person', aiNotice: 'AI draft. Review before use.', source: 'Source video', totalTime: 'Total time', tools: 'Tools and parts', check: 'Check', quality: 'Our check: 1 of 2 steps right.' },
    steps: [
      { index: 1, start: 0, end: 4.25, title: 'Pour water', instruction: 'Pour the water.', check: 'Water covers the *mark*.', tools: ['kettle', 'cup'], edited: false, image: 'data:image/webp;base64,AAAA' },
      { index: 2, start: 4.25, end: 12.5, title: 'Stir *well*', instruction: 'Stir.\n# Title', check: '', tools: [], edited: true, image: 'data:image/webp;base64,BBBB' },
    ],
  }
  const md = buildMarkdown(doc)
  it('has title, notice, source and one section per step', () => {
    expect(md.startsWith('# Brewing coffee\n\n> AI draft\\. Review before use\\.\n')).toBe(true)
    expect(md).toContain('- Total time: 13 s')
    expect(md).toContain('- Source video: Video by Someone — CC BY 3\\.0 — https://example\\.org/v')
    expect(md).toContain('## Step 1: Pour water\n')
    expect(md.match(/^## /gm)).toHaveLength(2)
    expect(md).toContain('*Time: 0:00–0:04 (4 s)*')
  })
  it('marks edited steps and escapes user text', () => {
    expect(md).toContain('## Step 2: Stir \\*well\\* *(Edited by a person)*')
    expect(md).toContain('Stir\\. \\# Title')
    expect(md.match(/^# /gm)).toHaveLength(1) // the injected heading stayed text
    expect(md).not.toContain('## Step 1: Pour water *(')
  })
  it('embeds keyframes as reference-style data URIs at the end', () => {
    expect(md).toContain('![Step 1][step-1]')
    expect(md).toContain('[step-1]: data:image/webp;base64,AAAA')
    expect(md.indexOf('[step-2]: data:')).toBeGreaterThan(md.indexOf('Stir\\.'))
  })
  it('lists tools, the check and the quality statement; omits empty ones', () => {
    expect(md).toContain('- Our check: 1 of 2 steps right\\.')
    expect(md).toContain('- **Tools and parts**: kettle, cup')
    expect(md).toContain('- **Check**: Water covers the \\*mark\\*\\.')
    expect(md.match(/\*\*Check\*\*/g)).toHaveLength(1)
    expect(md.match(/\*\*Tools and parts\*\*/g)).toHaveLength(1)
    expect(buildMarkdown({ ...doc, labels: { ...doc.labels, quality: '' } })).not.toContain('Our check')
  })
  it('works without images and in Japanese', () => {
    const ja = buildMarkdown({ ...doc, lang: 'ja', steps: doc.steps.map((s) => ({ ...s, image: undefined })) })
    expect(ja).not.toContain('data:')
    expect(ja).toContain('(4秒)')
    expect(ja).toContain('kettle、cup')
  })
})

describe('schemas', () => {
  const file = { fps: 30, frameCount: 375, duration: 12.5, task: { ja: '作業', en: 'Task' }, steps: STEPS }
  it('accepts a valid steps file', () => {
    expect(stepsFileSchema.parse(file).steps).toHaveLength(3)
  })
  it('rejects gaps, wrong order, empty text and uncovered video', () => {
    expect(stepsFileSchema.safeParse({ ...file, steps: [STEPS[0], STEPS[2]] }).success).toBe(false)
    expect(stepsFileSchema.safeParse({ ...file, duration: 20 }).success).toBe(false)
    expect(stepsFileSchema.safeParse({ ...file, steps: [] }).success).toBe(false)
    expect(stepsFileSchema.safeParse({ ...file, steps: [{ ...STEPS[0], title: { ja: '', en: 'x' } }, STEPS[1], STEPS[2]] }).success).toBe(false)
    expect(stepsFileSchema.safeParse({ ...file, steps: [{ ...STEPS[0], keyframeTime: 5 }, STEPS[1], STEPS[2]] }).success).toBe(false)
  })
  it('accepts review verdicts only when they are complete and add up', () => {
    const reviewed = STEPS.map((s, i) => ({ ...s, review: i === 0 ? 'right' : 'partly' }))
    const review = { right: 1, partly: 2, wrong: 0, reviewedOn: '2026-12-31', method: 'compared with a reference procedure' }
    expect(stepsFileSchema.safeParse({ ...file, steps: reviewed, review }).success).toBe(true)
    expect(stepsFileSchema.safeParse({ ...file, steps: reviewed, review: { ...review, right: 2 } }).success).toBe(false)
    expect(stepsFileSchema.safeParse({ ...file, review }).success).toBe(false) // counts without per-step verdicts
    expect(stepsFileSchema.safeParse({ ...file, steps: [{ ...STEPS[0], review: 'fine' }, STEPS[1], STEPS[2]] }).success).toBe(false)
  })
  it('requires tools and check fields (check may be empty)', () => {
    const { tools: _t, ...noTools } = STEPS[0]!
    expect(stepsFileSchema.safeParse({ ...file, steps: [noTools, STEPS[1], STEPS[2]] }).success).toBe(false)
    expect(stepsFileSchema.safeParse({ ...file, steps: [{ ...STEPS[0], check: { ja: '', en: '' }, tools: { ja: [], en: [] } }, STEPS[1], STEPS[2]] }).success).toBe(true)
  })
  it('checks the notes file', () => {
    const notes = { framesPerNote: 5, notes: [{ start: 0, end: 4, text: { ja: '手がカバーを外している。', en: 'The hands lift the cover.' } }] }
    expect(notesFileSchema.safeParse(notes).success).toBe(true)
    expect(notesFileSchema.safeParse({ ...notes, notes: [] }).success).toBe(false)
  })
  it('checks the signal file', () => {
    const sig = { dt: 0.5, change: [0, 0.1, 0.4], motion: [0, 0.01, 0.02], threshold: 0.2, boundaries: [{ time: 0.75, strength: 0.4, forced: false }] }
    expect(signalFileSchema.safeParse(sig).success).toBe(true)
    expect(signalFileSchema.safeParse({ ...sig, motion: [0] }).success).toBe(false)
  })
})
