import { mkdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/load-rate'
const PUBLIC = resolve(import.meta.dirname, '../public/demos/load-rate')
const SHOTS = resolve(import.meta.dirname, '../../outputs/load-rate')

interface Manifest {
  conventions: { imageWidth: number; imageHeight: number }
  data: {
    estimate: { volumeFill: number; floorFill: number }
    truth: { volumeFill: number }
    segments: Array<{ polygon: number[]; est: { l: number; w: number }; truth?: { l: number; w: number } }>
  }
}
const manifest = (sample: string) => JSON.parse(readFileSync(resolve(PUBLIC, sample, 'manifest.json'), 'utf8')) as Manifest

const num = async (page: Page, id: string) => Number((await page.getByTestId(id).textContent())!.replace('−', '-'))

/** Share of overlay pixels that carry any colour. */
const overlayCoverage = (page: Page) =>
  page.getByTestId('overlay').evaluate((c: HTMLCanvasElement) => {
    const d = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data
    let n = 0
    for (let i = 3; i < d.length; i += 4) if (d[i]! > 0) n++
    return n / (d.length / 4)
  })

/** Tap the image stage at image-pixel coordinates. */
async function tapImage(page: Page, x: number, y: number, width: number, height: number) {
  const stage = page.getByTestId('image-stage')
  await stage.scrollIntoViewIfNeeded()
  const box = (await stage.boundingBox())!
  await page.mouse.click(box.x + (x / width) * box.width, box.y + (y / height) * box.height)
}

function centroid(poly: number[]): [number, number] {
  let x = 0
  let y = 0
  for (let i = 0; i < poly.length; i += 2) {
    x += poly[i]!
    y += poly[i + 1]!
  }
  return [x / (poly.length / 2), y / (poly.length / 2)]
}

test('shows the measured fill rate next to the truth; mode and sliders recompute it', async ({ page }) => {
  const m = manifest('truck-mid')
  await page.goto(`${DEMO}?sample=truck-mid`)
  await expect(page.getByRole('heading', { level: 1, name: 'Load Rate' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  await expect(page.getByTestId('mode-on-device')).toHaveCount(0)

  // the number on screen is computed in the browser from the height map and matches the pipeline's
  await expect(page.getByTestId('fill-value')).toHaveText((m.data.estimate.volumeFill * 100).toFixed(1))
  const est = await num(page, 'fill-value')
  const truth = await num(page, 'truth-value')
  expect(Math.abs(truth - m.data.truth.volumeFill * 100)).toBeLessThan(0.25) // truth map on the grid vs exact box volume
  expect(await num(page, 'error-value')).toBeCloseTo(est - truth, 0)
  expect(Math.abs(est - truth)).toBeLessThan(4)
  await expect(page.getByTestId('accuracy')).toContainText('場面で検証')
  await expect(page.getByTestId('hint')).toContainText('シミュレーション')

  // lowering the usable height raises the fill rate and shrinks the free volume
  const free0 = parseFloat((await page.getByTestId('free-value').textContent())!)
  const slider = page.getByRole('slider')
  await slider.fill('1')
  expect(await num(page, 'fill-value')).toBeGreaterThan(est + 5)
  expect(parseFloat((await page.getByTestId('free-value').textContent())!)).toBeLessThan(free0)
  expect(Math.abs((await num(page, 'fill-value')) - (await num(page, 'truth-value')))).toBeLessThan(6)

  // floor-area mode: a different number, its own slider, and it moves the right way
  await page.getByRole('radio', { name: '床面積', exact: true }).click()
  await expect(page.getByTestId('fill-value')).toHaveText((m.data.estimate.floorFill * 100).toFixed(1))
  await expect(page.getByTestId('boxes-value')).toHaveCount(0)
  const floor = await num(page, 'fill-value')
  await page.getByRole('slider').fill('0.5')
  expect(await num(page, 'fill-value')).toBeLessThanOrEqual(floor)

  await page.getByTestId('reset').click()
  await expect(page.getByTestId('fill-value')).toHaveText((m.data.estimate.volumeFill * 100).toFixed(1))
  await expect(page.getByTestId('reset')).toBeDisabled()
})

test('photo: height colouring can be switched off; tapping a box shows its size against the truth', async ({ page }) => {
  const m = manifest('truck-mid')
  const { imageWidth: w, imageHeight: h } = m.conventions
  await page.goto(`${DEMO}?sample=truck-mid`)
  await expect(page.getByTestId('overlay')).toBeVisible()
  await expect.poll(() => overlayCoverage(page)).toBeGreaterThan(0.05)
  await page.getByTestId('tint-toggle').click()
  await expect.poll(() => overlayCoverage(page)).toBe(0)
  await page.getByTestId('tint-toggle').click()
  await expect.poll(() => overlayCoverage(page)).toBeGreaterThan(0.05)
  await expect(page.getByTestId('photo-svg').locator('line')).toHaveCount(12)

  // a box with a known true size, tapped at the centroid of its region
  const index = m.data.segments.findIndex((s) => s.truth)
  expect(index).toBeGreaterThanOrEqual(0)
  const s = m.data.segments[index]!
  const [cx, cy] = centroid(s.polygon)
  await tapImage(page, cx, cy, w, h)
  await expect(page.getByTestId('carton')).toBeVisible()
  await expect(page.getByTestId('selected-outline')).toHaveCount(1)
  const shown = await page.getByTestId('carton').textContent()
  expect(shown).toContain('正解')
  // estimate and truth agree within a few centimetres (cells are 2–2.5 cm)
  const sizes = (await page.getByTestId('carton-est').textContent())!.match(/\d+/g)!.map(Number)
  const truths = (await page.getByTestId('carton-truth').textContent())!.match(/\d+/g)!.map(Number)
  expect(Math.abs(sizes[0]! - truths[0]!)).toBeLessThanOrEqual(8)
  expect(Math.abs(sizes[1]! - truths[1]!)).toBeLessThanOrEqual(8)

  // tapping the ground outside every region deselects
  await tapImage(page, w * 0.04, h * 0.05, w, h)
  await expect(page.getByTestId('carton')).toHaveCount(0)
})

test('top view and 3D view', async ({ page }) => {
  await page.goto(`${DEMO}?sample=pallet-low`)
  await page.getByRole('radio', { name: '上から', exact: true }).click()
  const map = page.getByTestId('heightmap')
  await expect(map).toHaveAttribute('data-layer', 'estimate')
  const painted = () =>
    map.evaluate((c: HTMLCanvasElement) => {
      const d = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data
      const seen = new Set<number>()
      for (let i = 0; i < d.length; i += 64) seen.add((d[i]! << 16) | (d[i + 1]! << 8) | d[i + 2]!)
      return seen.size
    })
  expect(await painted()).toBeGreaterThan(3)
  await page.getByRole('radio', { name: '正解', exact: true }).click()
  await expect(map).toHaveAttribute('data-layer', 'truth')
  await page.getByRole('radio', { name: '差', exact: true }).click()
  await expect(map).toHaveAttribute('data-layer', 'diff')
  await expect(page.getByTestId('legend')).toContainText('推定が正解より高い')

  await page.getByRole('radio', { name: '3D', exact: true }).click()
  const view = page.getByTestId('volume3d')
  await expect(view).toBeVisible({ timeout: 20_000 }) // three.js is a lazy chunk
  await expect(view).toHaveAttribute('data-status', /ready|no-webgl/)
  if ((await view.getAttribute('data-status')) === 'ready') {
    await expect(page.getByTestId('volume3d-canvas')).toBeVisible()
    await page.getByTestId('truth-toggle').click()
    await expect(view).toHaveAttribute('data-truth', 'on')
  } else {
    await expect(page.getByTestId('volume3d-no-webgl')).toBeVisible()
  }
  // the number does not depend on the view
  await expect(page.getByTestId('fill-value')).toHaveText((manifest('pallet-low').data.estimate.volumeFill * 100).toFixed(1))
})

test('switching samples loads another scene with a clearly different fill rate', async ({ page }) => {
  await page.goto(DEMO)
  const first = await num(page, 'fill-value') // default sample: truck-mid
  await expect(page.getByTestId('fill-value')).toHaveText((manifest('truck-mid').data.estimate.volumeFill * 100).toFixed(1))
  await page.getByTestId('sample-cage-full').click()
  await expect(page).toHaveURL(/sample=cage-full/)
  await expect(page.getByTestId('fill-value')).toHaveText((manifest('cage-full').data.estimate.volumeFill * 100).toFixed(1))
  expect(await num(page, 'fill-value')).toBeGreaterThan(first + 15)
  await page.getByTestId('sample-pallet-low').click()
  await expect(page.getByTestId('fill-value')).toHaveText((manifest('pallet-low').data.estimate.volumeFill * 100).toFixed(1))
  expect(await num(page, 'fill-value')).toBeLessThan(first - 15)
})

test('English strings are present', async ({ page }) => {
  await page.goto(`${DEMO}?sample=truck-low&lang=en`)
  await expect(page.getByTestId('result')).toContainText('Fill rate (volume)')
  await expect(page.getByTestId('truth-line')).toContainText('Truth')
  await expect(page.getByRole('radio', { name: 'Floor area', exact: true })).toBeVisible()
  await expect(page.getByTestId('ai-vs-geometry')).toContainText('SAM 2.1')
})

test('a failed asset request shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route('**/load-rate/truck-low/height.u16', (route) => (fail ? route.abort() : route.continue()))
  await page.goto(`${DEMO}?sample=truck-low`)
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした')
  await expect(page.getByTestId('fill-value')).toHaveCount(0)
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await expect(page.getByTestId('fill-value')).toHaveText((manifest('truck-low').data.estimate.volumeFill * 100).toFixed(1))
})

test('nothing overflows the viewport and controls are large enough to tap', async ({ page }) => {
  await page.goto(`${DEMO}?sample=truck-mid`)
  await expect(page.getByTestId('fill-value')).toBeVisible()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  for (const name of ['体積', '床面積', '写真', '上から', '3D']) {
    const box = (await page.getByRole('radio', { name, exact: true }).boundingBox())!
    expect(box.height).toBeGreaterThanOrEqual(44)
  }
  expect((await page.getByTestId('tint-toggle').boundingBox())!.height).toBeGreaterThanOrEqual(44)
})

// LR_SHOTS=1 writes review screenshots to outputs/load-rate/ (not part of the normal run).
test('screenshots for visual review', async ({ page }, testInfo) => {
  test.skip(!process.env.LR_SHOTS || !testInfo.project.name.endsWith('chromium'), 'set LR_SHOTS=1')
  test.setTimeout(120_000)
  mkdirSync(SHOTS, { recursive: true })
  const shot = async (name: string, fullPage = false) => {
    await page.waitForTimeout(400)
    await page.screenshot({ path: resolve(SHOTS, `shot_${testInfo.project.name}_${name}.png`), fullPage })
  }
  for (const sample of ['truck-mid', 'cage-full', 'pallet-low', 'truck-low']) {
    await page.goto(`${DEMO}?sample=${sample}`)
    await expect(page.getByTestId('fill-value')).toBeVisible()
    await expect.poll(() => overlayCoverage(page)).toBeGreaterThan(0.02)
    await page.getByTestId('result').scrollIntoViewIfNeeded()
    await shot(`${sample}_photo`)
  }
  const m = manifest('truck-low')
  const s = m.data.segments.find((x) => x.truth)!
  const [cx, cy] = centroid(s.polygon)
  await tapImage(page, cx, cy, m.conventions.imageWidth, m.conventions.imageHeight)
  await expect(page.getByTestId('carton')).toBeVisible()
  await page.getByTestId('image-stage').scrollIntoViewIfNeeded()
  await shot('truck-low_carton')
  await page.getByRole('radio', { name: '上から', exact: true }).click()
  await page.getByTestId('image-stage').scrollIntoViewIfNeeded()
  await shot('truck-low_top')
  await page.getByRole('radio', { name: '差', exact: true }).click()
  await shot('truck-low_diff')
  await page.getByRole('radio', { name: '3D', exact: true }).click()
  await expect(page.getByTestId('volume3d')).toHaveAttribute('data-status', /ready|no-webgl/, { timeout: 20_000 })
  await page.getByTestId('volume3d').scrollIntoViewIfNeeded()
  await shot('truck-low_3d')
  await page.getByTestId('truth-toggle').click()
  await shot('truck-low_3d_truth')
  await shot('truck-low_page', true)
})
