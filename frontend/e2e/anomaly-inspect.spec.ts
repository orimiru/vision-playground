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
