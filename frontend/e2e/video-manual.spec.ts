import { readFile } from 'node:fs/promises'
import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/video-manual'

// The demo is held back from the published site (`unlisted: true` in its metadata), so its
// page does not exist in the build. These tests run again as soon as that line is removed.
const UNLISTED = /^\s*unlisted:\s*true\b/m.test(await readFile(new URL('../src/demos/video-manual/metadata.ts', import.meta.url), 'utf8'))
test.skip(UNLISTED, 'video-manual is unlisted')
const FIRST = 'laptop-service'
const SECOND = 'gel-loading'

type L<T = string> = { ja: T; en: T }
interface StepsFile {
  duration: number
  task: L
  review?: { right: number; partly: number; wrong: number }
  steps: Array<{ index: number; start: number; end: number; keyframeTime: number; title: L; instruction: L; tools: L<string[]>; check: L; review?: 'right' | 'partly' | 'wrong' }>
}
interface NotesFile {
  framesPerNote: number
  notes: Array<{ start: number; end: number; text: L }>
}

async function loadSteps(page: Page, sample: string): Promise<StepsFile> {
  const url = new URL(`./demos/video-manual/${sample}/steps.json`, new URL('/vision-playground/', page.url()))
  return (await (await page.request.get(url.href)).json()) as StepsFile
}

async function loadNotes(page: Page, sample: string): Promise<NotesFile> {
  const url = new URL(`./demos/video-manual/${sample}/notes.json`, new URL('/vision-playground/', page.url()))
  return (await (await page.request.get(url.href)).json()) as NotesFile
}

const videoTime = (page: Page) => page.getByTestId('vm-video').evaluate((v: HTMLVideoElement) => v.currentTime)

async function downloadMarkdown(page: Page): Promise<{ name: string; text: string }> {
  const [download] = await Promise.all([page.waitForEvent('download'), page.getByTestId('vm-export-md').click()])
  return { name: download.suggestedFilename(), text: await readFile(await download.path(), 'utf8') }
}

test('loads the video, the AI-written steps and the honest labels', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Video to Manual' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  const data = await loadSteps(page, FIRST)
  await expect(page.getByTestId('vm-count')).toHaveText(String(data.steps.length))
  await expect(page.getByTestId('vm-task')).toHaveText(data.task.ja)
  await expect(page.getByTestId('vm-title-1')).toHaveText(data.steps[0]!.title.ja)
  await expect(page.getByTestId('vm-ai-note')).toContainText('AIが生成した下書き')
  // what the model was given, and how good the result is — stated on the page
  await expect(page.getByTestId('vm-inputs')).toContainText('音声も字幕も使っていません')
  if (data.review) {
    await expect(page.getByTestId('vm-quality')).toContainText(`${data.steps.length}手順のうち、正しい ${data.review.right}・一部正しい ${data.review.partly}・誤り ${data.review.wrong}`)
    expect(data.review.right + data.review.partly + data.review.wrong).toBe(data.steps.length)
  } else {
    await expect(page.getByTestId('vm-quality')).toContainText('まだ人による照合をしていません')
  }
  await expect(page.getByTestId('vm-boundary')).toHaveCount(data.steps.length - 1)
  await expect(page.getByTestId('vm-key-1')).toBeVisible()
  // iPhone Safari requirements: inline, muted, no autoplay
  const video = page.getByTestId('vm-video')
  await expect(video).toHaveJSProperty('muted', true)
  await expect(video).toHaveJSProperty('playsInline', true)
  await expect(video).toHaveJSProperty('paused', true)
  await expect(video).toHaveAttribute('preload', 'metadata')
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

test('each step shows its tools, check point and the reviewer\'s verdict', async ({ page }) => {
  await page.goto(DEMO)
  const data = await loadSteps(page, FIRST)
  for (const s of data.steps) {
    const tools = page.getByTestId(`vm-tools-${s.index}`)
    if (s.tools.ja.length) await expect(tools.locator('span')).toHaveText(s.tools.ja)
    else await expect(tools).toHaveCount(0)
    const check = page.getByTestId(`vm-check-${s.index}`)
    if (s.check.ja) await expect(check).toContainText(s.check.ja)
    else await expect(check).toHaveCount(0)
    const badge = page.getByTestId(`vm-review-${s.index}`)
    if (s.review === 'wrong') await expect(badge).toHaveText('当方の確認：誤り')
    else if (s.review === 'partly') await expect(badge).toHaveText('当方の確認：一部正しい')
    else await expect(badge).toHaveCount(0)
  }
})

test('the observation notes are the model output per window and seek the video', async ({ page }) => {
  await page.goto(DEMO)
  const notes = await loadNotes(page, FIRST)
  const list = page.getByTestId('vm-notes')
  await expect(list.locator('li')).toHaveCount(notes.notes.length)
  const k = Math.min(notes.notes.length, 5)
  const note = notes.notes[k - 1]!
  await expect(page.getByTestId(`vm-note-${k}`)).toContainText(note.text.ja)
  await page.getByTestId(`vm-note-${k}`).click()
  await expect(page.getByTestId(`vm-note-${k}`)).toHaveAttribute('aria-current', 'true')
  await expect.poll(() => videoTime(page)).toBeGreaterThanOrEqual(note.start)
  expect(await videoTime(page)).toBeLessThan(note.end)
  const box = (await page.getByTestId(`vm-note-${k}`).boundingBox())!
  expect(box.height).toBeGreaterThanOrEqual(44)
  await page.goto(`${DEMO}?lang=en`)
  await expect(page.getByTestId('vm-note-1')).toContainText(notes.notes[0]!.text.en)
})

test('tapping a step seeks the video; timeline, gallery and chart seek too', async ({ page }) => {
  await page.goto(DEMO)
  const data = await loadSteps(page, FIRST)
  const s3 = data.steps[2]!
  await expect(page.getByTestId('vm-step-1')).toHaveAttribute('aria-current', 'step')

  await page.getByTestId('vm-step-go-3').click()
  await expect(page.getByTestId('vm-step-3')).toHaveAttribute('aria-current', 'step')
  await expect(page.getByTestId('vm-step-1')).not.toHaveAttribute('aria-current', 'step')
  await expect(page.getByTestId('vm-seg-3')).toHaveAttribute('aria-current', 'step')
  await expect.poll(() => videoTime(page)).toBeGreaterThanOrEqual(s3.start)
  expect(await videoTime(page)).toBeLessThan(s3.start + 0.5)

  // timeline: tap in the middle of segment 2
  const s2 = data.steps[1]!
  await page.getByTestId('vm-seg-2').click()
  await expect(page.getByTestId('vm-step-2')).toHaveAttribute('aria-current', 'step')
  await expect.poll(() => videoTime(page)).toBeGreaterThan(s2.start)
  expect(await videoTime(page)).toBeLessThan(s2.end)

  // gallery: jumps to exactly the keyframe
  const last = data.steps.at(-1)!
  await page.getByTestId(`vm-key-${last.index}`).click()
  await expect(page.getByTestId(`vm-step-${last.index}`)).toHaveAttribute('aria-current', 'step')
  await expect.poll(async () => Math.abs((await videoTime(page)) - last.keyframeTime)).toBeLessThan(0.1)

  // chart: tap at 10 % of the width → first step again
  const chart = page.getByTestId('vm-signal')
  await chart.scrollIntoViewIfNeeded()
  const box = (await chart.boundingBox())!
  const target = data.duration * 0.02
  await page.mouse.click(box.x + box.width * 0.02, box.y + box.height / 2)
  await expect.poll(async () => Math.abs((await videoTime(page)) - target)).toBeLessThan(1)
  await expect(page.getByTestId('vm-root')).toHaveAttribute('data-current-step', '1')
})

test('the highlighted step follows playback and seeking on the video itself', async ({ page }) => {
  await page.goto(DEMO)
  const data = await loadSteps(page, FIRST)
  const video = page.getByTestId('vm-video')
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1)

  // seek with the native control (currentTime), not through our buttons
  const s2 = data.steps[1]!
  await video.evaluate((v: HTMLVideoElement, t) => {
    v.currentTime = t
  }, s2.start + 0.2)
  await expect(page.getByTestId('vm-step-2')).toHaveAttribute('aria-current', 'step')

  // play across the boundary into step 3 (muted video may play without a gesture)
  const s3 = data.steps[2]!
  await video.evaluate((v: HTMLVideoElement, t) => {
    v.currentTime = t
    return v.play()
  }, s3.start - 0.6)
  await expect(page.getByTestId('vm-step-3')).toHaveAttribute('aria-current', 'step', { timeout: 15_000 })
  expect(await videoTime(page)).toBeGreaterThanOrEqual(s3.start)
  await video.evaluate((v: HTMLVideoElement) => v.pause())
  const playhead = await page.getByTestId('vm-playhead').evaluate((el: HTMLElement) => parseFloat(el.style.left))
  expect(playhead).toBeGreaterThan((s3.start / data.duration) * 100 - 0.5)
})

test('edit a step → marked as edited → Markdown export contains it; reset restores the AI text', async ({ page }) => {
  await page.goto(DEMO)
  const data = await loadSteps(page, FIRST)
  const original = data.steps[1]!.title.ja
  await expect(page.getByTestId('reset')).toBeDisabled()

  await page.getByTestId('vm-edit-2').click()
  await page.getByTestId('vm-input-title-2').fill('# 手で直した *見出し*')
  await page.getByTestId('vm-input-instruction-2').fill('一行目\n[リンク](http://example.com) <b>太字</b>')
  await page.getByTestId('vm-input-check-2').fill('カバーが *浮いていない* こと')
  await page.getByTestId('vm-edit-2').click()
  await expect(page.getByTestId('vm-title-2')).toHaveText('# 手で直した *見出し*')
  await expect(page.getByTestId('vm-edited-2')).toContainText('人が修正')
  await expect(page.getByTestId('vm-check-2')).toContainText('カバーが *浮いていない* こと')
  await expect(page.getByTestId('vm-review-2')).toHaveCount(0) // a corrected step no longer carries our verdict
  await expect(page.getByTestId('vm-edited-1')).toHaveCount(0)

  const { name, text } = await downloadMarkdown(page)
  expect(name).toBe(`manual-${FIRST}-ja.md`)
  expect(text.startsWith(`# `)).toBe(true)
  expect(text).toContain('AIが動画の画像だけを見て生成した下書き')
  expect(text).toContain('音声・字幕は不使用')
  // user text is escaped: still exactly one H1 and one H2 per step
  expect(text.match(/^# /gm)).toHaveLength(1)
  expect(text.match(/^## /gm)).toHaveLength(data.steps.length)
  expect(text).toContain('## 手順 2: \\# 手で直した \\*見出し\\* *(人が修正)*')
  expect(text).toContain('一行目 \\[リンク\\]\\(http://example\\.com\\) \\<b\\>太字\\</b\\>')
  expect(text.match(/\*\(人が修正\)\*/g)).toHaveLength(1) // only the edited step is marked
  expect(text).toContain('- **確認**: カバーが \\*浮いていない\\* こと')
  const withTools = data.steps.filter((s) => s.tools.ja.length).length
  expect((text.match(/^- \*\*道具・部品\*\*: /gm) ?? []).length).toBe(withTools)
  if (data.review) expect(text).toContain(`${data.steps.length}手順のうち、正しい ${data.review.right}`)
  // keyframes are embedded, attribution is present
  expect(text.match(/^\[step-\d+\]: data:image\/webp;base64,[A-Za-z0-9+/=]{500,}$/gm)).toHaveLength(data.steps.length)
  expect(text).toContain('LaptopMedia')
  expect(text).toContain('CC BY 3\\.0')

  await page.getByTestId('reset').click()
  await expect(page.getByTestId('vm-title-2')).toHaveText(original)
  await expect(page.getByTestId('vm-edited-2')).toHaveCount(0)
  await expect(page.getByTestId('reset')).toBeDisabled()
})

test('a single step can be restored; the export follows the UI language', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en`)
  const data = await loadSteps(page, FIRST)
  await expect(page.getByTestId('vm-title-1')).toHaveText(data.steps[0]!.title.en)
  await page.getByTestId('vm-edit-1').click()
  await page.getByTestId('vm-input-title-1').fill('Checked by me')
  await expect(page.getByTestId('vm-edited-1')).toContainText('Edited by a person')
  await page.getByTestId('vm-restore-1').click()
  await expect(page.getByTestId('vm-title-1')).toHaveText(data.steps[0]!.title.en)
  await expect(page.getByTestId('vm-edited-1')).toHaveCount(0)

  const { name, text } = await downloadMarkdown(page)
  expect(name).toBe(`manual-${FIRST}-en.md`)
  expect(text).toContain('## Step 1: ')
  expect(text).toContain('Check it before using it as a work instruction')
  expect(text).toContain('no audio, no subtitles')
  expect(text).not.toContain('Edited by a person')
})

test('print / PDF uses the browser print dialog and a dedicated print layout', async ({ page }) => {
  await page.addInitScript(() => {
    ;(window as unknown as { __printed: number }).__printed = 0
    window.print = () => {
      ;(window as unknown as { __printed: number }).__printed += 1
    }
  })
  await page.goto(DEMO)
  const data = await loadSteps(page, FIRST)
  await expect(page.getByTestId('vm-print')).toBeHidden()
  await page.getByTestId('vm-export-print').click()
  expect(await page.evaluate(() => (window as unknown as { __printed: number }).__printed)).toBe(1)

  await page.emulateMedia({ media: 'print' })
  const sheet = page.getByTestId('vm-print')
  await expect(sheet).toBeVisible()
  await expect(sheet.locator('h2')).toHaveCount(data.steps.length)
  await expect(sheet).toContainText('AIが動画の画像だけを見て生成した下書き')
  await expect(sheet).toContainText('LaptopMedia')
  const first = data.steps.find((s) => s.check.ja)
  if (first) await expect(sheet).toContainText(first.check.ja)
  await expect(page.getByTestId('vm-video')).toBeHidden()
  await expect(page.getByRole('banner')).toBeHidden()
})

test('sample switching loads another video and resets edits', async ({ page }) => {
  await page.goto(DEMO)
  await page.getByTestId('vm-edit-1').click()
  await page.getByTestId('vm-input-title-1').fill('編集した見出し')
  await page.getByTestId(`sample-${SECOND}`).click()
  await expect(page).toHaveURL(new RegExp(`sample=${SECOND}`))
  const data = await loadSteps(page, SECOND)
  await expect(page.getByTestId('vm-task')).toHaveText(data.task.ja)
  await expect(page.getByTestId('vm-title-1')).toHaveText(data.steps[0]!.title.ja)
  await expect(page.getByTestId('vm-count')).toHaveText(String(data.steps.length))
  await expect(page.getByTestId('vm-video')).toHaveAttribute('src', new RegExp(`${SECOND}/video\\.mp4$`))
  await page.getByTestId('vm-step-go-2').click()
  await expect.poll(() => videoTime(page)).toBeGreaterThanOrEqual(data.steps[1]!.start)
  await page.reload()
  await expect(page.getByTestId(`sample-${SECOND}`)).toHaveAttribute('aria-checked', 'true')
})

test('a failed asset request shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route(`**/video-manual/${FIRST}/steps.json`, (route) => (fail ? route.abort() : route.continue()))
  await page.goto(DEMO)
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした')
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await expect(page.getByTestId('vm-step-1')).toBeVisible()
})

test('a malformed steps file is rejected instead of rendered', async ({ page }) => {
  await page.route(`**/video-manual/${FIRST}/steps.json`, (route) => route.fulfill({ json: { fps: 25, frameCount: 10, duration: 5, task: { ja: 'x', en: 'x' }, steps: [] } }))
  await page.goto(DEMO)
  await expect(page.getByRole('alert')).toBeVisible()
  await expect(page.getByTestId('vm-step-1')).toHaveCount(0)
})

// Visual review helper: SHOTS=1 E2E_PORT=4185 make e2e ARGS="video-manual -g screenshots"
test('screenshots for review', async ({ page }, info) => {
  test.skip(!process.env.SHOTS, 'set SHOTS=1 to capture screenshots')
  const [w, h] = info.project.name.startsWith('mobile') ? [390, 844] : [1440, 900]
  await page.setViewportSize({ width: w, height: h })
  for (const lang of ['ja', 'en']) {
    await page.goto(`${DEMO}?lang=${lang}`)
    await page.getByTestId('vm-step-go-2').click()
    await page.waitForLoadState('networkidle')
    await page.waitForTimeout(800)
    await page.screenshot({ path: `../outputs/video-manual/shot-${info.project.name}-${lang}-${w}x${h}.png`, fullPage: true })
  }
  await page.getByTestId('vm-edit-2').click()
  await page.getByTestId('vm-input-title-2').fill('Checked and rewritten by a person')
  await page.getByTestId('vm-step-go-2').scrollIntoViewIfNeeded()
  await page.screenshot({ path: `../outputs/video-manual/shot-${info.project.name}-editing-${w}x${h}.png` })
  await page.emulateMedia({ media: 'print' })
  await page.screenshot({ path: `../outputs/video-manual/shot-${info.project.name}-print-${w}x${h}.png`, fullPage: true })
})
