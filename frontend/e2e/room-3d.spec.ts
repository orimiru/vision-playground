import { mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/room-3d'
const SHOTS = resolve(import.meta.dirname, '../../outputs/room-3d')
const FIRST = 'desk'
const SECOND = 'office'

interface ManifestData {
  splats: { count: number }
  cameras: unknown[]
  photos: Array<{ camera: number }>
  startCamera: number
  capture: { photosUsed: number }
}

async function manifestData(page: Page, sample: string): Promise<ManifestData> {
  const url = new URL(`./demos/room-3d/${sample}/manifest.json`, new URL('/vision-playground/', page.url())).href
  return ((await (await page.request.get(url)).json()) as { data: ManifestData }).data
}

/** Console/page errors, minus the one expected 404 line for a deep link answered by 404.html. */
function collectErrors(page: Page): string[] {
  const errors: string[] = []
  page.on('console', (m) => {
    if (m.type() === 'error' && !/status of 404/.test(m.text())) errors.push(m.text())
  })
  page.on('pageerror', (e) => errors.push(String(e)))
  return errors
}

/** Waits for the viewer; returns false when this browser has no WebGL (fallback message shown). */
async function viewerReady(page: Page): Promise<boolean> {
  const viewer = page.getByTestId('viewer')
  await expect(viewer).toHaveAttribute('data-status', /ready|no-webgl/, { timeout: 30_000 })
  if ((await viewer.getAttribute('data-status')) === 'no-webgl') {
    test.info().annotations.push({ type: 'webgl', description: 'unavailable in this browser — canvas assertions skipped' })
    await expect(page.getByTestId('viewer-no-webgl')).toBeVisible()
    return false
  }
  return true
}

async function painted(page: Page): Promise<number> {
  await expect(page.getByTestId('viewer')).toHaveAttribute('data-painted', /\d/)
  return Number(await page.getByTestId('viewer').getAttribute('data-painted'))
}

async function dragCanvas(page: Page, dx: number, dy: number) {
  const box = (await page.getByTestId('viewer-canvas').boundingBox())!
  const x = box.x + box.width / 2
  const y = box.y + box.height / 2
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + dx / 2, y + dy / 2, { steps: 3 })
  await page.mouse.move(x + dx, y + dy, { steps: 3 })
  await page.mouse.up()
}

// Headless browsers draw the ~150,000 Gaussians on the CPU, so this page is slow under test.
test.describe.configure({ timeout: 120_000 })
const SLOW = { timeout: 30_000 }

test('the model loads and renders; photos, look-around, tour, overview and reset work', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Room 3D' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  await expect(page.getByTestId('limits-note')).toContainText('よく測れた範囲だけ', SLOW)
  await expect(page.getByTestId('made-strip')).toContainText('こうして作りました')
  await expect(page.getByTestId('path-map')).toBeVisible()

  const data = await manifestData(page, FIRST)
  await expect(page.getByTestId('splat-count')).toContainText(data.splats.count.toLocaleString('en-US'))
  await expect(page.getByTestId('photo-strip').getByRole('button')).toHaveCount(data.photos.length)
  const total = data.cameras.length
  const start = data.startCamera

  const viewer = page.getByTestId('viewer')
  if (await viewerReady(page)) {
    // what the renderer drew equals what the pipeline exported, and it covers a real part of the canvas
    await expect(viewer).toHaveAttribute('data-splats', String(data.splats.count))
    await expect(viewer).toHaveAttribute('data-mode', 'walk')
    expect(await painted(page)).toBeGreaterThan(0.25)
    await expect(page.getByTestId('path-readout')).toHaveText(`${start + 1}/${total}`)

    // starts exactly at a photo: the photo can be laid over the 3D view
    const compare = page.getByTestId('compare')
    await expect(compare).toBeEnabled()
    await compare.click()
    await expect(page.getByTestId('photo-overlay')).toBeVisible()
    await compare.click()
    await expect(page.getByTestId('photo-overlay')).toHaveCount(0)

    // looking around leaves the photo's view → comparing is off until a photo is picked again
    await dragCanvas(page, 60, 10)
    await expect(compare).toBeDisabled()
    await page.getByTestId('photo-3').click()
    await expect(page.getByTestId('path-readout')).toHaveText(`${data.photos[3]!.camera + 1}/${total}`, SLOW)
    await expect(compare).toBeEnabled()
    await expect(page.getByTestId('photo-3')).toHaveAttribute('aria-current', 'true')
    expect(await painted(page)).toBeGreaterThan(0.25)

    // the tour moves along the path and can be stopped
    const tour = page.getByTestId('tour')
    await tour.click()
    await expect(tour).toHaveAttribute('aria-pressed', 'true')
    await expect(page.getByTestId('path-readout')).not.toHaveText(`${data.photos[3]!.camera + 1}/${total}`, SLOW)
    await tour.click()
    await expect(tour).toHaveAttribute('aria-pressed', 'false')

    // slider
    await page.getByTestId('path-slider').fill('3')
    await expect(page.getByTestId('path-readout')).toHaveText(`4/${total}`)

    // overview: the whole model from above
    await page.getByRole('radio', { name: '上から全体', exact: true }).click()
    await expect(viewer).toHaveAttribute('data-mode', 'overview')
    expect(await painted(page)).toBeGreaterThan(0.05)
    await dragCanvas(page, -80, 20)
    await page.getByRole('button', { name: '近づく' }).click()
    await expect(tour).toBeDisabled()

    await page.getByTestId('reset').click()
    await expect(viewer).toHaveAttribute('data-mode', 'walk')
    await expect(page.getByTestId('path-readout')).toHaveText(`${start + 1}/${total}`)
    await expect(compare).toBeEnabled()
  }

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('the 3D stage leaves room to scroll the page and its controls are finger-sized', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByTestId('viewer-stage')).toBeVisible(SLOW)
  const box = (await page.getByTestId('viewer-stage').boundingBox())!
  const vh = page.viewportSize()!.height
  expect(box.height).toBeLessThanOrEqual(vh * 0.61)
  for (const id of ['tour', 'reset', 'compare', 'photo-0']) {
    const b = (await page.getByTestId(id).boundingBox())!
    expect(b.height, id).toBeGreaterThanOrEqual(44)
    expect(b.width, id).toBeGreaterThanOrEqual(44)
  }
  // the transport sits below the stage, not on top of it
  const tour = (await page.getByTestId('tour').boundingBox())!
  expect(tour.y).toBeGreaterThanOrEqual(box.y + box.height)
})

test('sample switching loads another model and survives reload', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  const webgl = await viewerReady(page)
  await page.getByTestId(`sample-${SECOND}`).click()
  await expect(page).toHaveURL(new RegExp(`sample=${SECOND}`))
  await expect(page.getByTestId(`sample-${SECOND}`)).toHaveAttribute('aria-checked', 'true')
  const data = await manifestData(page, SECOND)
  await expect(page.getByTestId('splat-count')).toContainText(data.splats.count.toLocaleString('en-US'), SLOW)
  if (webgl) {
    await expect(page.getByTestId('viewer')).toHaveAttribute('data-splats', String(data.splats.count), { timeout: 30_000 })
    // exactly one canvas: the previous sample's renderer was disposed and removed
    await expect(page.locator('canvas[data-testid="viewer-canvas"]')).toHaveCount(1)
    expect(await painted(page)).toBeGreaterThan(0.25)
  }
  await page.reload()
  await expect(page.getByTestId(`sample-${SECOND}`)).toHaveAttribute('aria-checked', 'true')
  if (webgl) await viewerReady(page)
  await page.getByTestId(`sample-${FIRST}`).click()
  await expect(page.getByTestId(`sample-${FIRST}`)).toHaveAttribute('aria-checked', 'true')
  if (webgl) await viewerReady(page)
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('a failed model download shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route(`**/room-3d/${FIRST}/positions.u16`, (route) => (fail ? route.abort() : route.continue()))
  await page.goto(DEMO)
  const viewer = page.getByTestId('viewer')
  await expect(page.getByRole('alert').or(viewer)).toBeVisible()
  // the viewer may be replaced by the error state at any moment: never wait for its attribute
  const status = await viewer.getAttribute('data-status', { timeout: 1_000 }).catch(() => null)
  if (status === 'no-webgl') return // nothing is downloaded without WebGL
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした')
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await expect(page.getByTestId('viewer')).toHaveAttribute('data-status', 'ready', { timeout: 30_000 })
})

test('english strings and provenance are shown', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en`)
  await expect(page.getByText('A few hundred photos taken while walking become a 3D model of the space that you can look around in.')).toBeVisible()
  await expect(page.getByTestId('limits-note')).toContainText('Only the well-measured region is kept', SLOW)
  await expect(page.getByTestId('made-strip')).toContainText('How it was made')
  await page.getByText('Data & models').click()
  await expect(page.getByTestId('provenance')).toContainText('gsplat')
  await expect(page.getByTestId('provenance')).toContainText('CC BY 4.0')
})

// R3D_SHOTS=1 writes review screenshots to outputs/room-3d/ (not part of the normal run).
test('screenshots for visual review', async ({ page }, testInfo) => {
  test.skip(!process.env.R3D_SHOTS, 'set R3D_SHOTS=1')
  test.setTimeout(300_000)
  mkdirSync(SHOTS, { recursive: true })
  const name = (n: string) => resolve(SHOTS, `shot_${testInfo.project.name}_${n}.png`)
  await page.goto(DEMO)
  if (!(await viewerReady(page))) return
  await page.waitForTimeout(500)
  await page.screenshot({ path: name('top') })
  await page.screenshot({ path: name('page'), fullPage: true })
  for (const id of [FIRST, SECOND]) {
    if (!(await page.getByTestId(`sample-${id}`).count())) continue
    await page.getByTestId(`sample-${id}`).click()
    await expect(page.getByTestId(`sample-${id}`)).toHaveAttribute('aria-checked', 'true')
    await viewerReady(page)
    await page.waitForTimeout(600)
    const stage = page.getByTestId('viewer-stage')
    await stage.screenshot({ path: name(`${id}-walk`) })
    await dragCanvas(page, 90, 25)
    await page.waitForTimeout(300)
    await stage.screenshot({ path: name(`${id}-look`) })
    for (const i of [0, 4, 9]) {
      await page.getByTestId(`photo-${i}`).click()
      await page.waitForTimeout(1100)
      await stage.screenshot({ path: name(`${id}-photo${i}`) })
    }
    await page.getByTestId('compare').click()
    await stage.screenshot({ path: name(`${id}-photo9-original`) })
    await page.getByRole('radio', { name: '上から全体', exact: true }).click()
    await page.waitForTimeout(500)
    await stage.screenshot({ path: name(`${id}-overview`) })
    await dragCanvas(page, -160, 0)
    await page.waitForTimeout(300)
    await stage.screenshot({ path: name(`${id}-overview2`) })
    await page.getByTestId('reset').click()
  }
})
