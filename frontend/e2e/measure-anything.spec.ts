import { mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/measure-anything'
const SHOTS = resolve(import.meta.dirname, '../../outputs/measure-anything')

interface Ref {
  id: string
  kind: 'length' | 'area'
  points: [number, number][]
  trueValue: number
}
interface ManifestLike {
  conventions: { imageWidth: number; imageHeight: number }
  data: { mode: string; references: Ref[]; depth?: { width: number; height: number } }
}

function assetUrl(page: Page, sample: string, file: string): string {
  return new URL(`./demos/measure-anything/${sample}/${file}`, new URL('/vision-playground/', page.url())).href
}

async function loadManifest(page: Page, sample: string): Promise<ManifestLike> {
  return (await (await page.request.get(assetUrl(page, sample, 'manifest.json'))).json()) as ManifestLike
}

/** Tap an image position (continuous image pixels) on the photo, by touch where the device has it. */
async function tapImage(page: Page, m: ManifestLike, x: number, y: number, hasTouch: boolean) {
  const stage = page.getByTestId('image-stage').first()
  await stage.evaluate((el) => el.scrollIntoView({ block: 'center' }))
  const box = (await stage.boundingBox())!
  const px = box.x + (x / m.conventions.imageWidth) * box.width
  const py = box.y + (y / m.conventions.imageHeight) * box.height
  if (hasTouch) await page.touchscreen.tap(px, py)
  else await page.mouse.click(px, py)
}

async function resultNumber(page: Page): Promise<number> {
  return Number(((await page.getByTestId('result-value').textContent()) ?? '').replaceAll(',', ''))
}

/** A pixel in the middle of a hole of the depth map (no measurement within ±5 px). */
async function findDepthHole(page: Page, sample: string, m: ManifestLike): Promise<[number, number]> {
  const buf = await (await page.request.get(assetUrl(page, sample, 'depth.u16'))).body()
  const { width, height } = m.data.depth!
  const d = new Uint16Array(buf.buffer, buf.byteOffset, width * height)
  for (let r = 8; r < height - 8; r += 2)
    for (let c = 40; c < width - 40; c += 2) {
      let empty = true
      for (let dr = -5; dr <= 5 && empty; dr++) for (let dc = -5; dc <= 5; dc++) if (d[(r + dr) * width + c + dc] !== 0) empty = false
      if (empty) return [c + 0.5, r + 0.5]
    }
  throw new Error('no depth hole found')
}

test('planar: tapping two known corners gives the known length; units, undo and reset work', async ({ page, hasTouch }) => {
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Measure Anything' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  await expect(page.getByTestId('mode-chip')).toHaveAttribute('data-mode', 'planar')
  await expect(page.getByTestId('mode-chip')).toContainText('合成シーン')
  await expect(page.getByTestId('hint')).toBeVisible()
  await expect(page.getByTestId('plane-outline')).toBeVisible()

  const m = await loadManifest(page, 'planar-desk')
  const ref = m.data.references.find((r) => r.id === 'a4-diagonal')!
  await page.getByRole('radio', { name: 'mm', exact: true }).click()
  await tapImage(page, m, ...ref.points[0]!, hasTouch)
  await expect(page.getByTestId('measure-point')).toHaveCount(1)
  await tapImage(page, m, ...ref.points[1]!, hasTouch)
  await expect(page.getByTestId('history-item')).toHaveCount(1)
  await expect(page.getByTestId('result-unit')).toHaveText('mm')
  const mm = await resultNumber(page)
  // one CSS pixel on a 390 px wide phone is ≈ 3.3 image px ≈ 1 % of this length
  expect(Math.abs(mm - ref.trueValue) / ref.trueValue).toBeLessThan(0.03)
  // the taps landed on a known reference → measured vs. true is shown
  await expect(page.getByTestId('result-accuracy')).toContainText('A4用紙の対角線')
  await expect(page.getByTestId('result-error')).toHaveText(/^[+-]?\d+\.\d\d %$/)

  // the markers sit where we tapped
  const first = page.getByTestId('measure-point').first()
  expect(Math.abs(Number(await first.getAttribute('data-x')) - ref.points[0]![0])).toBeLessThan(6)
  expect(Math.abs(Number(await first.getAttribute('data-y')) - ref.points[0]![1])).toBeLessThan(6)

  await page.getByRole('radio', { name: 'cm', exact: true }).click()
  await expect(page.getByTestId('result-unit')).toHaveText('cm')
  expect(await resultNumber(page)).toBeCloseTo(mm / 10, 0)
  await page.getByRole('radio', { name: 'm', exact: true }).click()
  await expect(page.getByTestId('result-unit')).toHaveText('m')
  expect(await resultNumber(page)).toBeCloseTo(mm / 1000, 2)

  await page.getByTestId('undo').click()
  await expect(page.getByTestId('history-item')).toHaveCount(0)
  await expect(page.getByTestId('measure-point')).toHaveCount(1)
  await expect(page.getByTestId('result-value')).toHaveCount(0)
  await page.getByTestId('undo').click()
  await expect(page.getByTestId('measure-point')).toHaveCount(0)
  await expect(page.getByTestId('undo')).toBeDisabled()

  await page.getByTestId('ref-ruler-300').click()
  await expect(page.getByTestId('history-item')).toHaveCount(1)
  await page.getByTestId('reset').click()
  await expect(page.getByTestId('history-item')).toHaveCount(0)
  await expect(page.getByTestId('measure-point')).toHaveCount(0)
  await expect(page.getByTestId('hint')).toBeVisible()
})

test('planar: area of a known rectangle, the top view, and taps off the plane', async ({ page, hasTouch }) => {
  await page.goto(DEMO)
  const m = await loadManifest(page, 'planar-desk')
  const ref = m.data.references.find((r) => r.id === 'box-area')!
  await page.getByRole('radio', { name: '面積', exact: true }).click()
  for (const p of ref.points) await tapImage(page, m, ...p, hasTouch)
  await expect(page.getByTestId('finish')).toBeEnabled()
  await page.getByTestId('finish').click()
  await expect(page.getByTestId('result-unit')).toHaveText('cm²')
  expect(Math.abs((await resultNumber(page)) * 100 - ref.trueValue) / ref.trueValue).toBeLessThan(0.05)
  await expect(page.getByTestId('result-accuracy')).toBeVisible()

  // a known reference measured at its exact corners: within 1 % of the truth
  await page.getByTestId('ref-a4-area').click()
  expect(Math.abs((await resultNumber(page)) - 623.7) / 623.7).toBeLessThan(0.01)

  // the same measurements appear in the rectified top view
  await page.getByRole('radio', { name: '真上から', exact: true }).click()
  const top = page.getByTestId('measure-overlay').nth(1)
  await expect(top.getByTestId('measure-point')).toHaveCount(8)
  await page.getByRole('radio', { name: '写真', exact: true }).click()

  // the carpet above the desk is not on the reference plane
  const before = await page.getByTestId('measure-point').count()
  await tapImage(page, m, m.conventions.imageWidth / 2, 40, hasTouch)
  await expect(page.getByTestId('reject-message')).toHaveAttribute('data-reason', 'off-plane')
  await expect(page.getByTestId('reject-message')).toContainText('ここは測れません')
  await expect(page.getByTestId('rejected-mark')).toBeVisible()
  expect(await page.getByTestId('measure-point').count()).toBe(before)
})

test('rgbd: sample switch, measured-depth labelling, depth holes are refused, overlay and 3D view', async ({ page, hasTouch }, testInfo) => {
  const errors: string[] = []
  // A deep link is answered by 404.html with status 404 on GitHub Pages (and by the e2e server),
  // which the browser logs once for the document itself — expected, not an app error.
  page.on('console', (msg) => msg.type() === 'error' && !/status of 404/.test(msg.text()) && errors.push(msg.text()))
  page.on('pageerror', (e) => errors.push(String(e)))

  await page.goto(DEMO)
  await page.getByTestId('sample-rgbd-cabinet').click()
  await expect(page.getByTestId('mode-chip')).toHaveAttribute('data-mode', 'rgbd')
  await expect(page.getByTestId('mode-chip')).toContainText('実測の深度')
  await expect(page.getByTestId('basis')).toContainText('AIによる推定ではありません')
  await expect(page.getByTestId('no-ground-truth')).toBeVisible()
  const m = await loadManifest(page, 'rgbd-cabinet')
  expect(m.data.mode).toBe('rgbd')

  // a missing-depth pixel must be refused, visibly, and place nothing
  const hole = await findDepthHole(page, 'rgbd-cabinet', m)
  await tapImage(page, m, ...hole, hasTouch)
  await expect(page.getByTestId('reject-message')).toHaveAttribute('data-reason', 'no-depth')
  await expect(page.getByTestId('reject-message')).toContainText('ここは測れません')
  await expect(page.getByTestId('measure-point')).toHaveCount(0)

  // height of the cabinet along its near vertical edge: a plausible size (no ground truth exists)
  await tapImage(page, m, 360.5, 142.5, hasTouch)
  await tapImage(page, m, 362.5, 296.5, hasTouch)
  await expect(page.getByTestId('reject-message')).toHaveCount(0)
  await expect(page.getByTestId('history-item')).toHaveCount(1)
  await expect(page.getByTestId('result-unit')).toHaveText('cm')
  const cm = await resultNumber(page)
  expect(cm).toBeGreaterThan(40)
  expect(cm).toBeLessThan(55)
  await expect(page.getByTestId('result-accuracy')).toHaveCount(0)

  await expect(page.getByTestId('depth-overlay')).toHaveClass(/opacity-0/)
  await page.getByTestId('depth-toggle').click()
  await expect(page.getByTestId('depth-overlay')).toHaveClass(/opacity-70/)
  await expect(page.getByTestId('depth-legend')).toContainText('深度なし')

  await page.getByRole('radio', { name: '3D', exact: true }).click()
  const cloud = page.getByTestId('pointcloud')
  await expect(cloud).toHaveAttribute('data-status', /ready|no-webgl/, { timeout: 15_000 })
  if ((await cloud.getAttribute('data-status')) === 'no-webgl') {
    // Headless browsers without WebGL: the fallback message is the expected outcome.
    testInfo.annotations.push({ type: 'webgl', description: 'unavailable in this browser — canvas assertion skipped' })
    await expect(page.getByTestId('pointcloud-no-webgl')).toBeVisible()
    expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
  } else {
    await expect(page.getByTestId('pointcloud-canvas')).toBeVisible()
    await expect(cloud).toHaveAttribute('data-shapes', '1')
    expect(errors).toEqual([])
  }
  // leaving and re-entering the 3-D view must not break (dispose → re-create)
  await page.getByRole('radio', { name: '写真', exact: true }).click()
  await expect(page.getByTestId('measure-point')).toHaveCount(2)

  // back to a planar sample: state resets and the mode label changes
  await page.getByTestId('sample-planar-floor').click()
  await expect(page.getByTestId('mode-chip')).toHaveAttribute('data-mode', 'planar')
  await expect(page.getByTestId('measure-point')).toHaveCount(0)
  await expect(page.getByTestId('depth-toggle')).toHaveCount(0)
})

test('a failing depth asset shows the error state with retry', async ({ page }) => {
  let block = true
  await page.route('**/measure-anything/rgbd-office/depth.u16', (route) => (block ? route.abort() : route.continue()))
  await page.goto(`${DEMO}?sample=rgbd-office`)
  const alert = page.getByRole('alert')
  await expect(alert).toBeVisible()
  await expect(page.getByTestId('image-stage')).toHaveCount(0)
  block = false
  await alert.getByRole('button').click()
  await expect(page.getByTestId('image-stage')).toBeVisible()
  await expect(page.getByTestId('mode-chip')).toHaveAttribute('data-mode', 'rgbd')
})

test('no horizontal overflow and English strings', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en&sample=rgbd-office`)
  await expect(page.getByTestId('mode-chip')).toContainText('Measured depth (sensor)')
  await page.getByTestId('depth-toggle').click()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

// MA_SHOTS=1 writes review screenshots to outputs/measure-anything/ (not part of the normal run).
test('screenshots for visual review', async ({ page, hasTouch }, testInfo) => {
  test.skip(!process.env.MA_SHOTS || !testInfo.project.name.endsWith('chromium'), 'set MA_SHOTS=1')
  mkdirSync(SHOTS, { recursive: true })
  const shot = async (name: string) => {
    await page.waitForTimeout(300)
    await page.screenshot({ path: resolve(SHOTS, `shot_${testInfo.project.name}_${name}.png`) })
  }
  const toStage = () => page.getByTestId('view-anchor').evaluate((el) => el.scrollIntoView({ block: 'start' }))

  await page.goto(DEMO)
  const desk = await loadManifest(page, 'planar-desk')
  const diag = desk.data.references.find((r) => r.id === 'a4-diagonal')!
  await tapImage(page, desk, ...diag.points[0]!, hasTouch)
  await tapImage(page, desk, ...diag.points[1]!, hasTouch)
  await page.getByTestId('ref-box-area').click()
  await toStage()
  await shot('planar-2d')
  await page.getByRole('radio', { name: '真上から', exact: true }).click()
  await toStage()
  await shot('planar-top')

  await page.getByTestId('sample-rgbd-cabinet').click()
  await expect(page.getByTestId('mode-chip')).toHaveAttribute('data-mode', 'rgbd')
  const cab = await loadManifest(page, 'rgbd-cabinet')
  await tapImage(page, cab, 360.5, 142.5, hasTouch)
  await tapImage(page, cab, 362.5, 296.5, hasTouch)
  await tapImage(page, cab, 364.5, 140.5, hasTouch)
  await tapImage(page, cab, 450.5, 92.5, hasTouch)
  await toStage()
  await shot('rgbd-2d')
  await page.getByTestId('depth-toggle').click()
  await toStage()
  await shot('rgbd-depth')
  await page.getByRole('radio', { name: '3D', exact: true }).click()
  await expect(page.getByTestId('pointcloud')).toHaveAttribute('data-status', /ready|no-webgl/, { timeout: 15_000 })
  await toStage()
  await shot('rgbd-3d')
  await page.evaluate(() => window.scrollTo(0, 0))
  await page.screenshot({ path: resolve(SHOTS, `shot_${testInfo.project.name}_page.png`), fullPage: true })
})
