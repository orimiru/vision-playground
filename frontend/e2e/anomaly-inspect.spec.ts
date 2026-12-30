import { mkdirSync, readFileSync } from 'node:fs'
import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/anomaly-inspect'
const FIRST = 'chewinggum'

interface ItemsFile {
  items: Array<{ file: string; defect: boolean; score: number; truth: number[][] }>
  all: { scores: number[]; defect: boolean[] }
}

async function load(page: Page, sample: string) {
  const base = new URL(`./demos/anomaly-inspect/${sample}/`, new URL('/vision-playground/', page.url()))
  const manifest = await (await page.request.get(new URL('manifest.json', base).href)).json()
  const file = (await (await page.request.get(new URL('items.json', base).href)).json()) as ItemsFile
  return { manifest, file }
}

const count = (file: ItemsFile, threshold: number) => {
  const t = { caught: 0, missed: 0, falseAlarm: 0, passed: 0 }
  file.all.scores.forEach((s, i) => t[file.all.defect[i] ? (s >= threshold ? 'caught' : 'missed') : s >= threshold ? 'falseAlarm' : 'passed']++)
  return t
}

/** Number of heat-canvas pixels that are not fully transparent. */
const paintedPixels = (page: Page) =>
  page.getByTestId('heat').evaluate((el) => {
    const c = el as HTMLCanvasElement
    const d = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data
    let n = 0
    for (let i = 3; i < d.length; i += 4) if (d[i]! > 0) n++
    return n
  })

test('loads: training photos, a flagged defect with a heat map, totals over the whole test set', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: '良品だけで学ぶ外観検査' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  const { manifest, file } = await load(page, FIRST)

  await expect(page.getByTestId('training')).toContainText(`良品 ${manifest.data.trainGood} 枚だけ`)
  await expect(page.getByTestId('training').locator('img')).toHaveJSProperty('complete', true)

  // the first photo shown is the clearest caught defect
  await expect(page.getByTestId('verdict')).toHaveText('不良の疑い')
  await expect(page.getByTestId('truth-label')).toHaveText('不良')
  await expect(page.getByTestId('outcome')).toHaveAttribute('data-outcome', 'caught')
  await expect.poll(() => paintedPixels(page)).toBeGreaterThan(200)

  const t = count(file, 50)
  expect(t.caught + t.missed).toBe(manifest.data.testDefect)
  await expect(page.getByTestId('tally-caught')).toHaveText(String(t.caught))
  await expect(page.getByTestId('tally-missed')).toHaveText(String(t.missed))
  await expect(page.getByTestId('tally-false')).toHaveText(String(t.falseAlarm))
  await expect(page.getByTestId('tally-passed')).toHaveText(String(t.passed))
  await expect(page.getByTestId('metrics')).toContainText(manifest.data.imageAuroc.toFixed(3))
  await expect(page.getByTestId('score-plot').locator('circle')).toHaveCount(file.all.scores.length)
  await expect(page.getByTestId('attribution')).toContainText('CC BY 4.0')
  await expect(page.getByRole('option')).toHaveCount(file.items.length)
})

test('selecting a photo changes the image, the verdict and the heat map; views switch', async ({ page }) => {
  await page.goto(DEMO)
  const { file } = await load(page, FIRST)
  const sorted = [...file.items].sort((a, b) => b.score - a.score)
  const last = sorted.length - 1
  expect(sorted[last]!.defect).toBe(false)

  const before = await page.getByTestId('photo').getAttribute('src')
  const hot = await paintedPixels(page)
  await page.getByTestId(`item-${last}`).click()
  await expect(page.getByTestId(`item-${last}`)).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByTestId('verdict')).toHaveText('良品')
  await expect(page.getByTestId('truth-label')).toHaveText('良品')
  await expect(page.getByTestId('outcome')).toHaveAttribute('data-outcome', 'passed')
  await expect(page.getByTestId('score')).toHaveText(String(Math.round(sorted[last]!.score)))
  expect(await page.getByTestId('photo').getAttribute('src')).not.toBe(before)
  await expect.poll(() => paintedPixels(page)).toBeLessThan(hot)

  // a defect: the answer view draws the dataset's outline, photo-only clears the heat map
  const k = sorted.findIndex((it) => it.defect && it.truth.length > 0)
  await page.getByTestId(`item-${k}`).click()
  await expect(page.getByTestId('truth').locator('path')).toHaveCount(0)
  await page.getByRole('radio', { name: '正解を重ねる' }).click()
  await expect(page.getByTestId('truth').locator('path')).toHaveAttribute('d', /^M/)
  await expect(page.getByTestId('answer-note')).toBeVisible()
  await page.getByRole('radio', { name: '写真だけ' }).click()
  await expect.poll(() => paintedPixels(page)).toBe(0)
  await page.getByRole('radio', { name: 'AIの注目' }).click()
  await expect.poll(() => paintedPixels(page)).toBeGreaterThan(0)
})

test('the threshold slider re-judges the photo, the list and the totals; reset restores the default', async ({ page }) => {
  await page.goto(DEMO)
  const { manifest, file } = await load(page, FIRST)
  const slider = page.getByRole('slider')
  await expect(slider).toHaveValue('50')
  await expect(page.getByTestId('reset')).toBeDisabled()

  // everything is flagged at 0: no misses, every good product is a false alarm
  await slider.fill('0')
  await expect(page.getByTestId('tally-missed')).toHaveText('0')
  await expect(page.getByTestId('tally-caught')).toHaveText(String(manifest.data.testDefect))
  await expect(page.getByTestId('tally-false')).toHaveText(String(manifest.data.testGood))
  await expect(page.locator('[data-outcome="falseAlarm"][role="option"]')).toHaveCount(file.items.filter((it) => !it.defect).length)

  // at 100 only the strongest defects remain; the numbers match an independent count
  await slider.fill('100')
  const t = count(file, 100)
  await expect(page.getByTestId('tally-caught')).toHaveText(String(t.caught))
  await expect(page.getByTestId('tally-missed')).toHaveText(String(t.missed))
  await expect(page.getByTestId('tally-false')).toHaveText(String(t.falseAlarm))

  // the selected photo's verdict follows the threshold
  const sorted = [...file.items].sort((a, b) => b.score - a.score)
  const k = sorted.findIndex((it) => it.defect && it.score >= 50 && it.score < 100)
  expect(k).toBeGreaterThanOrEqual(0)
  await page.getByTestId(`item-${k}`).click()
  await expect(page.getByTestId('verdict')).toHaveText('良品')
  await expect(page.getByTestId('outcome')).toHaveAttribute('data-outcome', 'missed')
  await page.getByTestId('reset').click()
  await expect(slider).toHaveValue('50')
  await expect(page.getByTestId('verdict')).toHaveText('不良の疑い')
  await expect(page.getByTestId('outcome')).toHaveAttribute('data-outcome', 'caught')
})

test('sample switching loads another product and survives reload', async ({ page }) => {
  await page.goto(DEMO)
  await page.getByTestId('sample-pcb4').click()
  await expect(page).toHaveURL(/sample=pcb4/)
  await expect(page.getByTestId('sample-pcb4')).toHaveAttribute('aria-checked', 'true')
  const { manifest, file } = await load(page, 'pcb4')
  await expect(page.getByTestId('training')).toContainText(`良品 ${manifest.data.trainGood} 枚だけ`)
  await expect(page.getByTestId('tally-caught')).toHaveText(String(count(file, 50).caught))
  await expect(page.getByTestId('photo')).toHaveAttribute('src', /anomaly-inspect\/pcb4\//)
  await page.reload()
  await expect(page.getByTestId('sample-pcb4')).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('verdict')).toHaveText('不良の疑い')
})

test('a product with many misses says so', async ({ page }) => {
  await page.goto(`${DEMO}?sample=cashew`)
  const { manifest, file } = await load(page, 'cashew')
  const t = count(file, 50)
  await expect(page.getByTestId('tally-missed')).toHaveText(String(t.missed))
  if (t.missed >= 0.15 * manifest.data.testDefect) await expect(page.getByTestId('hard-note')).toBeVisible()
  else await expect(page.getByTestId('hard-note')).toHaveCount(0)
  await expect(page.locator('[data-outcome="missed"][role="option"]').first()).toBeVisible()
})

test('a failed asset request shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route(`**/anomaly-inspect/${FIRST}/heat.u8`, (route) => (fail ? route.abort() : route.continue()))
  await page.goto(DEMO)
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした')
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await expect(page.getByTestId('verdict')).toHaveText('不良の疑い')
})

test('english strings and provenance are shown', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en`)
  await expect(page.getByRole('heading', { level: 1, name: 'Inspection that learns from good products only' })).toBeVisible()
  await expect(page.getByTestId('verdict')).toHaveText('Suspected defect')
  await page.getByText('Data & models').click()
  await expect(page.getByTestId('provenance')).toContainText('Actual model output')
  await expect(page.getByTestId('provenance')).toContainText('facebook/dinov2-base')
  await expect(page.getByTestId('provenance')).toContainText('CC BY 4.0')
})

test('no horizontal overflow and tap targets are at least 44 px', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByTestId('verdict')).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(0)
  for (const loc of [page.getByTestId('item-0'), page.getByRole('radio', { name: '正解を重ねる' }), page.getByTestId('reset')]) {
    const box = (await loc.boundingBox())!
    expect(box.height).toBeGreaterThanOrEqual(44)
    expect(box.width).toBeGreaterThanOrEqual(44)
  }
})

// --- "Try it with your own photos" (On-device AI) ---------------------------------------------
// The photos used are the demo's own published samples (VisA, CC BY 4.0, already on the site).
// The expected scores come from the Python reference (src/demos/anomaly-inspect/fixtures/
// make_ondevice_fixtures.py): the same model file on onnxruntime CPU, the same preprocessing.

interface RefCheck {
  file: string
  path: string
  defect: boolean
  raw: number
}
interface RefSample {
  registered: Array<{ file: string; path: string; loo: number }>
  thresholdRaw: number
  grid: [number, number]
  checks: RefCheck[]
  auroc: number
}
const REF = JSON.parse(readFileSync(new URL('../src/demos/anomaly-inspect/fixtures/ondevice-reference.json', import.meta.url), 'utf8')) as { samples: Record<string, RefSample> }
const SAMPLES_DIR = new URL('../public/demos/anomaly-inspect/', import.meta.url)
const SHOTS = new URL('../../outputs/anomaly-inspect/ondevice/', import.meta.url)
const MODEL = '**/models/dinov2-small-int8.onnx'
/**
 * Browser score vs Python reference, relative. The int8 model is sensitive to tiny numeric
 * differences (another WebP decoder, WebAssembly instead of native kernels): measured in Python,
 * ±1 grey level of pixel noise moves a photo's score by 2–4 % (median), 6–10 % (90th percentile)
 * and up to 22 %, while the default threshold (a mean over the registered photos) moves ≤ 1.4 %.
 */
const SCORE_TOLERANCE = 0.25
const THRESHOLD_TOLERANCE = 0.06
/** Typical (median) difference over a set of photos must stay well below the per-photo bound. */
const MEDIAN_TOLERANCE = 0.08
const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)]!

const photoOf = (sample: string, path: string) => ({ name: `${sample}-${path}`, mimeType: 'image/webp', buffer: readFileSync(new URL(`${sample}/${path}`, SAMPLES_DIR)) })

async function openOwn(page: Page, sample = FIRST) {
  await page.goto(`${DEMO}?sample=${sample}`)
  await expect(page.getByTestId('verdict')).toBeVisible()
  await page.getByTestId('own-toggle').click()
  await expect(page.getByTestId('ondevice-load')).toBeVisible()
}

async function loadOnDevice(page: Page, sample = FIRST) {
  await openOwn(page, sample)
  await page.getByTestId('ondevice-load').click()
  await expect(page.getByTestId('own-register')).toBeVisible({ timeout: 90_000 })
}

type Upload = { name: string; mimeType: string; buffer: Buffer }

/** Register good photos (one multi-file selection) and wait until all of them are learned. */
async function registerGood(page: Page, files: Upload[], expectCount: number) {
  await page.getByTestId('own-register').getByTestId('photo-file').setInputFiles(files)
  await expect(page.getByTestId('own-count')).toHaveAttribute('data-count', String(expectCount), { timeout: 120_000 })
  await expect(page.getByTestId('own-progress')).toHaveCount(0, { timeout: 120_000 })
}

/** Check one photo; resolves with the raw score, the raw default threshold and the timings once the new result is shown. */
async function checkPhoto(page: Page, file: Upload) {
  const result = page.getByTestId('own-result')
  const before = (await result.count()) ? await result.getAttribute('data-seq') : null
  await page.getByTestId('own-check').getByTestId('photo-file').setInputFiles(file)
  await expect(result).toHaveAttribute('data-seq', /\d+/, { timeout: 90_000 })
  await expect.poll(() => result.getAttribute('data-seq'), { timeout: 90_000 }).not.toBe(before)
  await expect(page.getByTestId('own-progress')).toHaveCount(0)
  return {
    raw: Number(await result.getAttribute('data-raw')),
    thresholdRaw: Number(await result.getAttribute('data-threshold-raw')),
    grid: await result.getAttribute('data-grid'),
    size: await result.getAttribute('data-size'),
    ms: Number(await result.getAttribute('data-ms')),
  }
}

const ownPainted = (page: Page) =>
  page.getByTestId('own-heat').evaluate((el) => {
    const c = el as HTMLCanvasElement
    const d = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data
    let n = 0
    for (let i = 3; i < d.length; i += 4) if (d[i]! > 0) n++
    return n / (c.width * c.height)
  })

const looOf = (page: Page) => page.getByTestId('own-good').evaluateAll((els) => els.map((e) => Number(e.getAttribute('data-loo'))))

const rel = (got: number, want: number) => Math.abs(got - want) / want

const auroc = (rows: Array<{ raw: number; defect: boolean }>) => {
  const pos = rows.filter((r) => r.defect)
  const neg = rows.filter((r) => !r.defect)
  let s = 0
  for (const p of pos) for (const n of neg) s += p.raw > n.raw ? 1 : p.raw === n.raw ? 0.5 : 0
  return s / (pos.length * neg.length)
}

async function shot(page: Page, name: string) {
  if (!process.env.AI_SHOTS) return
  mkdirSync(SHOTS, { recursive: true })
  // the sticky header would cover the top of the element
  await page.addStyleTag({ content: 'header { display: none !important }' })
  await page.getByTestId('own-result').screenshot({ path: new URL(name, SHOTS).pathname })
}

/** A photo of the demo re-encoded in the page: optionally enlarged, optionally stored sideways. */
async function reencode(page: Page, sample: string, path: string, opts: { width?: number; sideways?: boolean }): Promise<Buffer> {
  const b64 = await page.evaluate(
    async ([url, width, sideways]) => {
      const img = new Image()
      img.src = url
      await img.decode()
      const k = width ? width / img.naturalWidth : 1
      const w = Math.round(img.naturalWidth * k)
      const h = Math.round(img.naturalHeight * k)
      const c = document.createElement('canvas')
      c.width = sideways ? h : w
      c.height = sideways ? w : h
      const ctx = c.getContext('2d')!
      if (sideways) {
        // stored turned 90° counter-clockwise; EXIF orientation 6 turns it back
        ctx.translate(0, w)
        ctx.rotate(-Math.PI / 2)
      }
      ctx.drawImage(img, 0, 0, w, h)
      const blob = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/jpeg', 0.95))
      const buf = new Uint8Array(await blob!.arrayBuffer())
      let s = ''
      for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode(...buf.subarray(i, i + 0x8000))
      return btoa(s)
    },
    [`/vision-playground/demos/anomaly-inspect/${sample}/${path}`, opts.width ?? 0, opts.sideways ?? false] as const,
  )
  return Buffer.from(b64, 'base64')
}

/** Insert an EXIF segment that only says "orientation = n" right after the JPEG start marker. */
function withExifOrientation(jpeg: Buffer, orientation: number): Buffer {
  expect(jpeg.subarray(0, 2).toString('hex')).toBe('ffd8')
  const tiff = Buffer.from([0x4d, 0x4d, 0x00, 0x2a, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, orientation, 0, 0, 0, 0, 0, 0])
  const payload = Buffer.concat([Buffer.from('Exif\0\0', 'latin1'), tiff])
  const app1 = Buffer.concat([Buffer.from([0xff, 0xe1, (payload.length + 2) >> 8, (payload.length + 2) & 0xff]), payload])
  return Buffer.concat([jpeg.subarray(0, 2), app1, jpeg.subarray(2)])
}

test.describe('your own photos (on-device)', () => {
  test('the panel is honest before anything is loaded, and loads nothing by itself', async ({ page }) => {
    const heavy: string[] = []
    page.context().on('request', (r) => {
      if (/\.wasm(\?|$)|\.onnx(\?|$)|\/worker-/.test(r.url())) heavy.push(r.url())
    })
    await page.goto(DEMO)
    await expect(page.getByTestId('verdict')).toBeVisible()
    await expect(page.getByTestId('mode-on-device').first()).toBeVisible()
    const panel = page.getByTestId('own-panel')
    await expect(panel.getByTestId('mode-on-device')).toBeVisible()
    await expect(page.getByTestId('own-caveats')).toHaveCount(0)
    await page.getByTestId('own-toggle').click()
    await expect(panel).toContainText('アップロードも保存もされません')
    await expect(panel).toContainText('24 MB')
    await expect(panel).toContainText('合計 39 MB')
    const caveats = page.getByTestId('own-caveats')
    await expect(caveats).toContainText('4 枚以上')
    await expect(caveats).toContainText('ずっと小さいモデル')
    await expect(caveats).toContainText('用意済みの結果だけ')
    await expect(caveats).toContainText('よく見逃します')
    await expect(caveats).toContainText('おおよその初期値')
    // never "defective", never a verdict
    await expect(panel).not.toContainText('不良')
    await expect(panel).not.toContainText('合格')
    const button = page.getByTestId('ondevice-load')
    await expect(button).toContainText('39 MB')
    expect((await button.boundingBox())!.height).toBeGreaterThanOrEqual(44)
    expect((await page.getByTestId('own-toggle').boundingBox())!.height).toBeGreaterThanOrEqual(44)
    await expect(page.getByTestId('own-register')).toHaveCount(0)
    await page.waitForTimeout(300)
    expect(heavy).toEqual([])
    // the prepared sample is untouched
    await expect(page.getByTestId('verdict')).toHaveText('不良の疑い')
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  })

  test('scores computed in the browser agree with the Python reference; changed items score higher than good ones', async ({ page }, info) => {
    test.setTimeout(240_000)
    const ref = REF.samples[FIRST]!
    await loadOnDevice(page)
    // fewer than two good photos: nothing can be checked yet
    await expect(page.getByTestId('own-need-more')).toBeVisible()
    await expect(page.getByTestId('own-check').getByTestId('photo-file')).toHaveCount(0)
    const t0 = Date.now()
    await registerGood(page, ref.registered.map((r) => photoOf(FIRST, r.path)), 4)
    const registerMs = Date.now() - t0
    await expect(page.getByTestId('own-need-more')).toHaveCount(0)
    const loo = await looOf(page)
    ref.registered.forEach((r, i) => expect(rel(loo[i]!, r.loo), `leave-one-out ${r.file}`).toBeLessThan(SCORE_TOLERANCE))

    const defects = ref.checks.filter((c) => c.defect)
    const goods = ref.checks.filter((c) => !c.defect)
    // the clearest, a middle and the weakest published defect; three good photos
    const picks = [defects[0]!, defects[5]!, defects[defects.length - 1]!, goods[0]!, goods[3]!, goods[goods.length - 1]!]
    const rows: string[] = []
    const got: Array<{ raw: number; defect: boolean; ref: number }> = []
    for (const c of picks) {
      const r = await checkPhoto(page, photoOf(FIRST, c.path))
      got.push({ raw: r.raw, defect: c.defect, ref: c.raw })
      rows.push(`${info.project.name} ${c.file} ${c.defect ? 'defect' : 'good  '} browser=${r.raw.toFixed(4)} python=${c.raw.toFixed(4)} diff=${(rel(r.raw, c.raw) * 100).toFixed(1)}% check=${r.ms} ms`)
      expect(r.grid).toBe(ref.grid.join('x'))
      expect(rel(r.thresholdRaw, ref.thresholdRaw), 'default threshold').toBeLessThan(THRESHOLD_TOLERANCE)
      expect(rel(r.raw, c.raw), `${c.file} score`).toBeLessThan(SCORE_TOLERANCE)
      const above = c.raw >= ref.thresholdRaw * 1.4 ? 'true' : c.raw <= ref.thresholdRaw * 0.7 ? 'false' : null
      if (above) await expect(page.getByTestId('own-reading')).toHaveAttribute('data-above', above)
      if (c === picks[0]) {
        await expect(page.getByTestId('own-reading')).toHaveText('しきい値以上：違う場所があります')
        await expect.poll(() => ownPainted(page)).toBeGreaterThan(0.005)
        await expect(page.getByTestId('own-banner').getByTestId('mode-on-device')).toBeVisible()
        await shot(page, `${info.project.name}-${FIRST}-${c.file}.png`)
      }
    }
    expect(median(got.map((g) => rel(g.raw, g.ref)))).toBeLessThan(MEDIAN_TOLERANCE)
    // defective photos score higher than good ones: on average, and pair by pair wherever the reference separates them clearly
    const mean = (d: boolean) => got.filter((g) => g.defect === d).reduce((x, g) => x + g.raw, 0) / 3
    expect(mean(true)).toBeGreaterThan(mean(false) * 1.5)
    let pairs = 0
    for (const d of got.filter((g) => g.defect))
      for (const g of got.filter((x) => !x.defect))
        if (d.ref > g.ref * 1.5) {
          pairs++
          expect(d.raw).toBeGreaterThan(g.raw)
        }
    expect(pairs).toBeGreaterThanOrEqual(6)
    console.log(`\n${rows.join('\n')}\n${info.project.name} register 4 photos: ${registerMs} ms | ${await page.getByTestId('ondevice-diag').textContent()}`)

    if (process.env.AI_SHOTS) await page.getByTestId('own-panel').screenshot({ path: new URL(`${info.project.name}-panel.png`, SHOTS).pathname })

    // threshold: the same heat colouring as the samples — lower paints more, reset returns to 50
    const at50 = await ownPainted(page)
    await page.getByLabel('しきい値（おおよその初期値: 50）').fill('20')
    await expect.poll(() => ownPainted(page)).toBeGreaterThan(at50)
    await expect(page.getByTestId('own-reading')).toHaveAttribute('data-above', 'true')
    await page.getByLabel('しきい値（おおよその初期値: 50）').fill('100')
    await expect(page.getByTestId('own-reading')).toHaveAttribute('data-above', 'false')
    await page.getByTestId('own-threshold-reset').click()
    await expect.poll(() => ownPainted(page)).toBeCloseTo(at50, 5)
    await page.getByRole('radio', { name: '写真だけ' }).last().click()
    await expect.poll(() => ownPainted(page)).toBe(0)
    // the prepared sample above still works while the model is loaded
    await page.getByTestId('item-3').click()
    await expect(page.getByTestId('score')).toBeVisible()
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  })

  // Opt-in (≈ 2–4 min, 96 model runs): AI_SWEEP=1, add AI_SHOTS=1 for a screenshot of every result in outputs/anomaly-inspect/ondevice/.
  test('all four products, every published photo: ranking agrees with the reference (opt-in sweep, desktop Chromium)', async ({ page }, info) => {
    test.skip(!process.env.AI_SWEEP || info.project.name !== 'desktop-chromium', 'set AI_SWEEP=1; the agreement test above runs in all four browsers')
    test.setTimeout(600_000)
    const lines: string[] = []
    for (const [sample, ref] of Object.entries(REF.samples)) {
      await loadOnDevice(page, sample)
      await registerGood(page, ref.registered.map((r) => photoOf(sample, r.path)), 4)
      const got: Array<{ raw: number; defect: boolean }> = []
      const diffs: number[] = []
      for (const c of ref.checks) {
        const r = await checkPhoto(page, photoOf(sample, c.path))
        got.push({ raw: r.raw, defect: c.defect })
        diffs.push(rel(r.raw, c.raw))
        expect(rel(r.raw, c.raw), `${sample} ${c.file}`).toBeLessThan(SCORE_TOLERANCE)
        expect(rel(r.thresholdRaw, ref.thresholdRaw), `${sample} default threshold`).toBeLessThan(THRESHOLD_TOLERANCE)
        await shot(page, `sweep-${sample}-${c.file}-${c.defect ? 'defect' : 'good'}.png`)
      }
      const a = auroc(got)
      lines.push(`${sample}: AUROC browser ${a.toFixed(4)} / python ${ref.auroc.toFixed(4)} over ${got.length} photos; score difference median ${(median(diffs) * 100).toFixed(1)}%, worst ${(Math.max(...diffs) * 100).toFixed(1)}%`)
      expect(median(diffs)).toBeLessThan(MEDIAN_TOLERANCE)
      expect(Math.abs(a - ref.auroc)).toBeLessThanOrEqual(0.06)
      const mean = (d: boolean) => got.filter((g) => g.defect === d).reduce((x, g) => x + g.raw, 0) / got.filter((g) => g.defect === d).length
      expect(mean(true)).toBeGreaterThan(mean(false))
    }
    console.log(`\n${lines.join('\n')}`)
  })

  test('registered photos can be removed and reset; at most eight are kept; one unreadable file does not stop the others', async ({ page }, info) => {
    test.setTimeout(240_000)
    const ref = REF.samples[FIRST]!
    const goods = [...ref.registered.map((r) => r.path), ...ref.checks.filter((c) => !c.defect).map((c) => c.path)]
    const defect = ref.checks.find((c) => c.defect)!
    await loadOnDevice(page)
    // one good photo, something that is not an image, another good photo — in one selection
    await registerGood(page, [photoOf(FIRST, goods[0]!), { name: 'broken.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('this is not a jpeg') }, photoOf(FIRST, goods[1]!)], 2)
    const failure = page.getByTestId('own-failure')
    await expect(failure).toHaveAttribute('data-kind', 'photo')
    await expect(failure).toContainText('開けない写真がありました')
    await expect(page.getByTestId('ondevice-diag')).toContainText('photo:')
    const two = await checkPhoto(page, photoOf(FIRST, defect.path))
    await expect(failure).toHaveCount(0)

    // seven more in one go: only six fit
    const t0 = Date.now()
    await registerGood(page, goods.slice(2, 9).map((p) => photoOf(FIRST, p)), 8)
    const registerMs = Date.now() - t0
    await expect(page.getByTestId('own-skipped')).toContainText('1 枚は追加しませんでした')
    await expect(page.getByTestId('own-full')).toBeVisible()
    await expect(page.getByTestId('own-register').getByTestId('photo-file')).toHaveCount(0)
    await expect(page.getByTestId('ondevice-diag')).toContainText('memory: 8 photos')
    // the shown result was updated for the larger memory without choosing the photo again
    const result = page.getByTestId('own-result')
    const eight = Number(await result.getAttribute('data-raw'))
    expect(eight).toBeLessThanOrEqual(two.raw + 1e-6) // more good photos can only bring every patch closer
    expect(Number(await result.getAttribute('data-threshold-raw'))).not.toBeCloseTo(two.thresholdRaw, 6)
    const again = await checkPhoto(page, photoOf(FIRST, defect.path))
    expect(again.raw).toBeCloseTo(eight, 5)
    console.log(`\n${info.project.name} register 6 more photos (3rd–8th): ${registerMs} ms; check against 8 photos: ${again.ms} ms (model + search) | ${await page.getByTestId('ondevice-diag').textContent()}`)

    // remove: tap targets are 44 px; the result follows
    const remove = page.getByTestId('own-remove')
    const box = (await remove.first().boundingBox())!
    expect(Math.min(box.width, box.height)).toBeGreaterThanOrEqual(44)
    for (let n = 7; n >= 2; n--) {
      await remove.last().click()
      await expect(page.getByTestId('own-count')).toHaveAttribute('data-count', String(n))
    }
    await expect.poll(async () => Number(await result.getAttribute('data-raw'))).toBeCloseTo(two.raw, 5)
    expect(Number(await result.getAttribute('data-threshold-raw'))).toBeCloseTo(two.thresholdRaw, 6)
    await remove.last().click()
    await expect(page.getByTestId('own-need-more')).toBeVisible()
    await expect(page.getByTestId('own-stale')).toBeVisible()
    await expect(page.getByTestId('own-score')).toHaveCount(0)
    await expect(page.getByTestId('own-check').getByTestId('photo-file')).toHaveCount(0)
    await page.getByTestId('own-reset').click()
    await expect(page.getByTestId('own-count')).toHaveAttribute('data-count', '0')
    await expect(page.getByTestId('own-result')).toHaveCount(0)
    await expect(page.getByTestId('own-goods')).toHaveCount(0)
    // and it can be used again
    await registerGood(page, [photoOf(FIRST, goods[0]!), photoOf(FIRST, goods[1]!)], 2)
    const fresh = await checkPhoto(page, photoOf(FIRST, defect.path))
    expect(fresh.raw).toBeCloseTo(two.raw, 5)
  })

  test('a sideways (EXIF) photo is turned upright and a large photo is reduced before the model sees it', async ({ page }) => {
    test.setTimeout(180_000)
    const ref = REF.samples[FIRST]!
    const defect = ref.checks.find((c) => c.defect)!
    await loadOnDevice(page)
    await registerGood(page, ref.registered.slice(0, 2).map((r) => photoOf(FIRST, r.path)), 2)
    const upright = await checkPhoto(page, { name: 'upright.jpg', mimeType: 'image/jpeg', buffer: await reencode(page, FIRST, defect.path, {}) })
    expect(upright.size).toBe('512x427')
    const sideways = withExifOrientation(await reencode(page, FIRST, defect.path, { sideways: true }), 6)
    const turned = await checkPhoto(page, { name: 'sideways.jpg', mimeType: 'image/jpeg', buffer: sideways })
    await expect(page.getByTestId('ondevice-diag')).toContainText('photo: 512×427→512×427')
    expect(turned.size).toBe('512x427')
    expect(turned.grid).toBe(upright.grid)
    expect(rel(turned.raw, upright.raw)).toBeLessThan(0.05)
    // without the EXIF tag the same bytes are a portrait photo
    const raw = await checkPhoto(page, { name: 'no-exif.jpg', mimeType: 'image/jpeg', buffer: await reencode(page, FIRST, defect.path, { sideways: true }) })
    expect(raw.size).toBe('427x512')
    expect(raw.grid).toBe('32x38')

    // a 13-megapixel photo: only a ≤ 1024 px working copy exists
    const large = await checkPhoto(page, { name: 'large.jpg', mimeType: 'image/jpeg', buffer: await reencode(page, FIRST, defect.path, { width: 4000 }) })
    await expect(page.getByTestId('ondevice-diag')).toContainText('photo: 4000×3336→1024×854')
    expect(large.size).toBe('1024x854')
    expect(large.grid).toBe(upright.grid)
    expect(rel(large.raw, upright.raw)).toBeLessThan(0.15)
    await expect.poll(() => ownPainted(page)).toBeGreaterThan(0.005)

    // a panorama is centre-cropped to 3 : 2 (48 × 32 patches at most)
    const wide = await page.evaluate(async () => {
      const c = document.createElement('canvas')
      c.width = 1600
      c.height = 500
      const ctx = c.getContext('2d')!
      ctx.fillStyle = '#777'
      ctx.fillRect(0, 0, c.width, c.height)
      ctx.fillStyle = '#c22'
      ctx.fillRect(700, 150, 200, 200)
      const blob = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/png'))
      return Array.from(new Uint8Array(await blob!.arrayBuffer()))
    })
    const pano = await checkPhoto(page, { name: 'wide.png', mimeType: 'image/png', buffer: Buffer.from(wide) })
    expect(pano.grid).toBe('48x32')
    expect(pano.size).toBe('480x320')
  })

  test('a missing model file is reported, can be retried, and leaves the samples working', async ({ page }) => {
    test.setTimeout(120_000)
    let fail = true
    await page.route(MODEL, (route) => (fail ? route.fulfill({ status: 404, body: 'not found' }) : route.continue()))
    await openOwn(page)
    await page.getByTestId('ondevice-load').click()
    const error = page.getByTestId('ondevice-error')
    await expect(error).toHaveAttribute('data-kind', 'notFound', { timeout: 30_000 })
    await expect(error).toContainText('見つかりませんでした')
    await expect(page.getByTestId('ondevice-diag')).toContainText('http 404')
    await expect(page.getByTestId('own-register')).toHaveCount(0)
    // the precomputed samples still work
    await page.getByTestId('item-5').click()
    await expect(page.getByTestId('item-5')).toHaveAttribute('aria-selected', 'true')
    await expect(page.getByTestId('score')).toBeVisible()
    fail = false
    await page.getByTestId('ondevice-load').click()
    await expect(page.getByTestId('own-register')).toBeVisible({ timeout: 90_000 })
  })

  test('a host answering with its HTML page instead of the model is refused', async ({ page }) => {
    await page.route(MODEL, (route) => route.fulfill({ status: 200, contentType: 'text/html', body: '<!doctype html><title>404</title>' }))
    await openOwn(page)
    await page.getByTestId('ondevice-load').click()
    await expect(page.getByTestId('ondevice-error')).toHaveAttribute('data-kind', 'notFound', { timeout: 30_000 })
  })

  test('a corrupted model file is refused before it reaches the runtime', async ({ page }) => {
    test.setTimeout(90_000)
    await page.route(MODEL, async (route) => {
      const res = await route.fetch()
      const body = await res.body()
      body[1000] = body[1000]! ^ 0xff
      await route.fulfill({ response: res, body })
    })
    await openOwn(page)
    await page.getByTestId('ondevice-load').click()
    const error = page.getByTestId('ondevice-error')
    await expect(error).toHaveAttribute('data-kind', 'integrity', { timeout: 60_000 })
    await expect(page.getByTestId('ondevice-diag')).toContainText('sha256')
    await expect(page.getByTestId('verdict')).toBeVisible()
  })

  test('a stalled download times out with its own message', async ({ page }) => {
    test.setTimeout(90_000)
    // never answer: no byte arrives
    await page.route(MODEL, () => undefined)
    await openOwn(page)
    await page.getByTestId('ondevice-load').click()
    await expect(page.getByTestId('ondevice-progress')).toBeVisible()
    const error = page.getByTestId('ondevice-error')
    await expect(error).toHaveAttribute('data-kind', 'stalled', { timeout: 40_000 })
    await expect(error).toContainText('時間がかかっています')
    await expect(page.getByTestId('ondevice-load')).toBeVisible()
  })

  test('english strings for the on-device mode', async ({ page }) => {
    await page.goto(`${DEMO}?lang=en`)
    await expect(page.getByTestId('verdict')).toBeVisible()
    await page.getByTestId('own-toggle').click()
    const panel = page.getByTestId('own-panel')
    await expect(panel).toContainText('Try it with your own photos')
    await expect(panel).toContainText('not uploaded and not stored')
    await expect(panel).toContainText('39 MB in total')
    await expect(page.getByTestId('own-caveats')).toContainText('belong to the prepared results only')
    await expect(page.getByTestId('own-caveats')).toContainText('not as a pass/fail judgement')
    await expect(page.getByTestId('ondevice-load')).toHaveText('Load the AI model (39 MB)')
    await expect(panel).not.toContainText(/defective|defect\b/i)
  })
})
