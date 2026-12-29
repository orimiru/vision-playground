import { mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/image-to-3d'
/** The default sample: first in metadata.ts `sampleOrder`. */
const FIRST = 'candelabrum'
const SHOTS = resolve(import.meta.dirname, '../../outputs/image-to-3d')

interface ManifestData {
  exportedVertices: number
  exportedFaces: number
  stats: { raw: { faces: number } }
}

async function manifestData(page: Page, sample: string): Promise<ManifestData> {
  const url = new URL(`./demos/image-to-3d/${sample}/manifest.json`, new URL('/vision-playground/', page.url())).href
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
  await expect(viewer).toHaveAttribute('data-status', /ready|no-webgl/, { timeout: 20_000 })
  if ((await viewer.getAttribute('data-status')) === 'no-webgl') {
    test.info().annotations.push({ type: 'webgl', description: 'unavailable in this browser — canvas assertions skipped' })
    await expect(page.getByTestId('viewer-no-webgl')).toBeVisible()
    return false
  }
  return true
}

async function painted(page: Page): Promise<number> {
  return Number(await page.getByTestId('viewer').getAttribute('data-painted'))
}

test('the GLB loads, renders, and its counts match the manifest; views, auto-rotate and reset work', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Image to 3D' })).toBeVisible()
  await expect(page.getByTestId(`sample-${FIRST}`)).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  await expect(page.getByTestId('guess-note')).toContainText('AIの推測')
  await expect(page.getByTestId('input-photo')).toBeVisible()

  const data = await manifestData(page, FIRST)
  await expect(page.getByTestId('stat-faces')).toHaveText(data.exportedFaces.toLocaleString('en-US'))
  await expect(page.getByTestId('stat-vertices')).toHaveText(data.exportedVertices.toLocaleString('en-US'))

  const viewer = page.getByTestId('viewer')
  if (await viewerReady(page)) {
    // what three.js actually loaded equals what the pipeline says it exported
    await expect(viewer).toHaveAttribute('data-vertices', String(data.exportedVertices))
    await expect(viewer).toHaveAttribute('data-faces', String(data.exportedFaces))
    await expect(page.getByTestId('viewer-canvas')).toBeVisible()
    await expect(viewer).toHaveAttribute('data-mode', 'textured')
    // the object covers a real part of the canvas (off-screen probe render, not background)
    expect(await painted(page)).toBeGreaterThan(0.08)

    for (const [name, mode] of [
      ['形だけ', 'clay'],
      ['網目', 'wireframe'],
      ['面の向き', 'normals'],
      ['点群', 'points'],
    ] as const) {
      await page.getByRole('radio', { name, exact: true }).click()
      await expect(viewer).toHaveAttribute('data-mode', mode, { timeout: 15_000 })
      expect(await painted(page)).toBeGreaterThan(0.03)
    }
    await page.getByRole('radio', { name: 'カラー', exact: true }).click()
    await expect(viewer).toHaveAttribute('data-mode', 'textured')

    const auto = page.getByTestId('autorotate')
    await expect(auto).toHaveAttribute('aria-pressed', 'false')
    await auto.click()
    await expect(auto).toHaveAttribute('aria-pressed', 'true')
    await expect(viewer).toHaveAttribute('data-autorotate', 'true')
    await page.waitForTimeout(400) // a few animation frames must not throw

    await page.getByRole('button', { name: '拡大' }).click()
    await page.getByRole('slider').fill('200')
    await page.getByTestId('reset').click()
    await expect(auto).toHaveAttribute('aria-pressed', 'false')
    await expect(page.getByRole('slider')).toHaveValue('40')
    expect(await painted(page)).toBeGreaterThan(0.08)
  }

  // input photo ↔ cut-out
  await page.getByRole('radio', { name: '切り抜き', exact: true }).click()
  await expect(page.getByTestId('input-photo')).toHaveAttribute('data-kind', 'cutout')

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('the 3D stage leaves room to scroll the page on a phone', async ({ page }) => {
  await page.goto(DEMO)
  const box = (await page.getByTestId('viewer-stage').boundingBox())!
  const vh = page.viewportSize()!.height
  expect(box.height).toBeLessThanOrEqual(vh * 0.63)
})

test('sample switching loads another model and survives reload', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  const webgl = await viewerReady(page)
  await page.getByTestId('sample-toy-truck').click()
  await expect(page).toHaveURL(/sample=toy-truck/)
  await expect(page.getByTestId('sample-toy-truck')).toHaveAttribute('aria-checked', 'true')
  const data = await manifestData(page, 'toy-truck')
  await expect(page.getByTestId('stat-faces')).toHaveText(data.exportedFaces.toLocaleString('en-US'))
  if (webgl) {
    await viewerReady(page)
    await expect(page.getByTestId('viewer')).toHaveAttribute('data-vertices', String(data.exportedVertices))
    // exactly one canvas: the previous sample's renderer was disposed and removed
    await expect(page.locator('canvas[data-testid="viewer-canvas"]')).toHaveCount(1)
  }
  await page.reload()
  await expect(page.getByTestId('sample-toy-truck')).toHaveAttribute('aria-checked', 'true')
  for (const id of ['teapot', 'shoe', 'armchair', 'microscope', FIRST]) {
    await page.getByTestId(`sample-${id}`).click()
    await expect(page.getByTestId(`sample-${id}`)).toHaveAttribute('aria-checked', 'true')
    if (webgl) await viewerReady(page)
  }
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('a failed model download shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route(`**/image-to-3d/${FIRST}/model.glb`, (route) => (fail ? route.abort() : route.continue()))
  await page.goto(DEMO)
  const viewer = page.getByTestId('viewer')
  await expect(page.getByRole('alert').or(viewer)).toBeVisible()
  if ((await viewer.count()) && (await viewer.getAttribute('data-status')) === 'no-webgl') return // nothing is downloaded without WebGL
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした')
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await expect(page.getByTestId('viewer')).toHaveAttribute('data-status', 'ready', { timeout: 20_000 })
})

test('english strings and provenance are shown', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en`)
  await expect(page.getByText('From a single photo, AI builds a 3D model you can spin with your finger.')).toBeVisible()
  await expect(page.getByTestId('guess-note')).toContainText("the AI's guess")
  await page.getByText('Data & models').click()
  await expect(page.getByTestId('provenance')).toContainText('Actual model output')
  await expect(page.getByTestId('provenance')).toContainText('microsoft/TRELLIS-image-large')
})

// I23D_SHOTS=1 writes review screenshots to outputs/image-to-3d/ (not part of the normal run).
test('screenshots for visual review', async ({ page }, testInfo) => {
  test.skip(!process.env.I23D_SHOTS, 'set I23D_SHOTS=1')
  mkdirSync(SHOTS, { recursive: true })
  const shot = async (name: string, fullPage = false) => {
    await page.waitForTimeout(400)
    await page.screenshot({ path: resolve(SHOTS, `shot_${testInfo.project.name}_${name}.png`), fullPage })
  }
  await page.goto(DEMO)
  await viewerReady(page)
  await shot('top')
  await page.getByTestId('viewer-stage').evaluate((el) => el.scrollIntoView({ block: 'start' }))
  await shot('viewer')
  for (const [name, file] of [
    ['形だけ', 'clay'],
    ['網目', 'wire'],
    ['面の向き', 'normals'],
    ['点群', 'points'],
  ] as const) {
    await page.getByRole('radio', { name, exact: true }).click()
    await expect(page.getByTestId('viewer')).toHaveAttribute('data-mode', /.+/)
    await page.waitForTimeout(500)
    await page.getByTestId('viewer-stage').screenshot({ path: resolve(SHOTS, `shot_${testInfo.project.name}_mode-${file}.png`) })
  }
  await page.getByRole('radio', { name: 'カラー', exact: true }).click()
  for (const id of ['microscope', 'toy-truck', 'teapot', 'armchair', 'shoe']) {
    await page.getByTestId(`sample-${id}`).click()
    await viewerReady(page)
    await page.waitForTimeout(500)
    await page.getByTestId('viewer-stage').screenshot({ path: resolve(SHOTS, `shot_${testInfo.project.name}_${id}.png`) })
  }
  await page.evaluate(() => window.scrollTo(0, 0))
  await shot('page', true)
})
