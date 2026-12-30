import { mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/cad-agent'
/** The default sample: first in metadata.ts `sampleOrder`. */
const FIRST = 'enclosure'
const SHOTS = resolve(import.meta.dirname, '../../outputs/cad-agent')

interface Row {
  mesh: string
  triangles: number
  sizeMm: number[]
  volumeMm3: number
}
interface ManifestData {
  steps: Array<Row & { label: { ja: string; en: string }; commands: string[] }>
  variants: Array<Row & { values: Record<string, number>; massG: number }>
  authoring: { runs: number; refused: number }
}
interface Manifest {
  data: ManifestData
  assets: Record<string, { path: string; bytes: number }>
}

async function manifest(page: Page, sample: string): Promise<Manifest> {
  const url = new URL(`./demos/cad-agent/${sample}/manifest.json`, new URL('/vision-playground/', page.url())).href
  return (await (await page.request.get(url)).json()) as Manifest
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

const cm3 = (mm3: number) => (mm3 / 1000).toFixed(1)

test('the finished part is shown, stepping through the build swaps the model, and the numbers match the manifest', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'AIが設計するCAD部品' })).toBeVisible()
  await expect(page.getByTestId(`sample-${FIRST}`)).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  // honesty: the request and the statement that this is a recording made at development time
  await expect(page.getByTestId('request')).toContainText('センサー基板')
  await expect(page.getByTestId('record-note')).toContainText('開発時')
  await expect(page.getByTestId('record-note')).toContainText('この場でAIが動いているわけではありません')

  const m = await manifest(page, FIRST)
  const { steps } = m.data
  const last = steps.length
  const viewer = page.getByTestId('viewer')
  const webgl = await viewerReady(page)
  const shows = async (row: Row) => {
    if (!webgl) return
    await expect(viewer).toHaveAttribute('data-url', new RegExp(`${m.assets[row.mesh]!.path.replace('.', '\\.')}$`), { timeout: 15_000 })
    // what three.js loaded is the mesh the pipeline checked
    await expect(viewer).toHaveAttribute('data-triangles', String(row.triangles))
    await expect.poll(async () => Number(await viewer.getAttribute('data-painted'))).toBeGreaterThan(0.05)
  }

  // opens on the finished part
  await expect(page.getByTestId('stage-chip')).toHaveText(`手順 ${last} / ${last}`)
  await expect(page.getByTestId(`step-${last}`)).toHaveAttribute('aria-current', 'step')
  await expect(page.getByTestId('stat-volume')).toHaveText(cm3(steps[last - 1]!.volumeMm3))
  await shows(steps[last - 1]!)
  await expect(page.getByTestId('next')).toBeDisabled()

  // tap a step in the list, then prev / next
  await page.getByTestId('step-1').click()
  await expect(page.getByTestId('stage-chip')).toHaveText(`手順 1 / ${last}`)
  await expect(page.getByTestId('stat-volume')).toHaveText(cm3(steps[0]!.volumeMm3))
  await expect(page.getByTestId('prev')).toBeDisabled()
  await shows(steps[0]!)
  await page.getByTestId('next').click()
  await page.getByTestId('next').click()
  await expect(page.getByTestId('step-3')).toHaveAttribute('aria-current', 'step')
  await shows(steps[2]!)
  await page.getByTestId('prev').click()
  await expect(page.getByTestId('step-2')).toHaveAttribute('aria-current', 'step')

  // the exact commands of the current step are shown on request
  await page.getByTestId('commands').locator('summary').click()
  await expect(page.getByTestId('commands')).toContainText('solid.fillet')
  await expect(page.getByTestId('commands').locator('li')).toHaveCount(steps[1]!.commands.length)

  // attempt record and real CAD files
  await expect(page.getByTestId('authoring')).toContainText(`${m.data.authoring.runs} 回実行`)
  for (const [id, key] of [
    ['download-step', 'cadStep'],
    ['download-3mf', 'cad3mf'],
  ] as const) {
    const href = await page.getByTestId(id).getAttribute('href')
    expect(href).toContain(m.assets[key]!.path)
    const res = await page.request.get(new URL(href!, page.url()).href)
    expect(res.status()).toBe(200)
    expect((await res.body()).length).toBe(m.assets[key]!.bytes)
  }
  const stepText = await (await page.request.get(new URL((await page.getByTestId('download-step').getAttribute('href'))!, page.url()).href)).text()
  expect(stepText.startsWith('ISO-10303-21;')).toBe(true)
  await expect(page.getByTestId('credit')).toContainText('無関係')

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('replay runs from the first step to the last and stops; it can be stopped by hand', async ({ page }) => {
  test.setTimeout(60_000)
  await page.goto(DEMO)
  await viewerReady(page)
  const m = await manifest(page, FIRST)
  const last = m.data.steps.length
  const play = page.getByTestId('play')
  await play.click()
  await expect(play).toHaveAttribute('data-playing', 'true')
  await expect(page.getByTestId('stage-chip')).toHaveText(`手順 1 / ${last}`)
  await expect(page.getByTestId('stage-chip')).toHaveText(`手順 3 / ${last}`, { timeout: 8_000 })
  // stop by hand: the step no longer advances
  await play.click()
  await expect(play).toHaveAttribute('data-playing', 'false')
  const at = await page.getByTestId('stage-chip').textContent()
  await page.waitForTimeout(2_000)
  await expect(page.getByTestId('stage-chip')).toHaveText(at!)
  // continue to the end: stops by itself on the last step
  await play.click()
  await expect(page.getByTestId('stage-chip')).toHaveText(`手順 ${last} / ${last}`, { timeout: 25_000 })
  await expect(play).toHaveAttribute('data-playing', 'false')
})

test('replay stops when the 3D stage is scrolled out of view', async ({ page }) => {
  await page.goto(DEMO)
  await viewerReady(page)
  const play = page.getByTestId('play')
  await play.click()
  await expect(play).toHaveAttribute('data-playing', 'true')
  await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight))
  await expect(play).toHaveAttribute('data-playing', 'false', { timeout: 5_000 })
})

test('changing dimensions shows the precomputed variant with its own measurements', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  const webgl = await viewerReady(page)
  const m = await manifest(page, FIRST)
  const find = (L: number, H: number) => m.data.variants.find((v) => v.values.L === L && v.values.H === H)!
  await page.getByRole('radio', { name: '寸法を変える', exact: true }).click()
  await expect(page.getByTestId('variants-panel')).toContainText('事前計算')
  await expect(page.getByTestId('stage-chip')).toContainText('事前に作り直した結果')
  const expectVariant = async (L: number, H: number) => {
    const v = find(L, H)
    await expect(page.getByTestId('stat-volume')).toHaveText(cm3(v.volumeMm3))
    await expect(page.getByTestId('stat-size')).toHaveText(v.sizeMm.map((x) => String(Math.round(x * 10) / 10)).join(' × '))
    await expect(page.getByTestId('stat-mass')).toHaveText(v.massG < 100 ? v.massG.toFixed(1) : v.massG.toFixed(0))
    if (webgl) {
      await expect(page.getByTestId('viewer')).toHaveAttribute('data-triangles', String(v.triangles), { timeout: 15_000 })
      await expect(page.locator('canvas[data-testid="viewer-canvas"]')).toHaveCount(1)
    }
  }
  await expectVariant(90, 32)
  await page.getByRole('radio', { name: '120 mm', exact: true }).click()
  await expectVariant(120, 32)
  await page.getByRole('radio', { name: '44 mm', exact: true }).click()
  await expectVariant(120, 44)
  await page.getByRole('radio', { name: '70 mm', exact: true }).click()
  await expectVariant(70, 44)
  // every option is a 44 px tap target
  for (const radio of await page.getByTestId('variants-panel').getByRole('radio').all()) expect((await radio.boundingBox())!.height).toBeGreaterThanOrEqual(44)

  await page.getByTestId('reset').click()
  await expect(page.getByTestId('steps-panel')).toBeVisible()
  await expect(page.getByTestId('stat-volume')).toHaveText(cm3(find(90, 32).volumeMm3))
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('the 3D stage leaves room to scroll the page on a phone, and controls are tappable', async ({ page }) => {
  await page.goto(DEMO)
  const box = (await page.getByTestId('viewer-stage').boundingBox())!
  const vh = page.viewportSize()!.height
  expect(box.height).toBeLessThanOrEqual(vh * 0.63)
  for (const id of ['play', 'autorotate', 'reset', 'prev', 'next', 'step-1', 'download-step', 'download-3mf']) {
    expect((await page.getByTestId(id).boundingBox())!.height, id).toBeGreaterThanOrEqual(44)
  }
})

test('sample switching loads another part and survives reload', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  const webgl = await viewerReady(page)
  await page.getByTestId('sample-hose-adapter').click()
  await expect(page).toHaveURL(/sample=hose-adapter/)
  const m = await manifest(page, 'hose-adapter')
  const final = m.data.steps.at(-1)!
  await expect(page.getByTestId('request')).toContainText('ホース')
  await expect(page.getByTestId('stat-volume')).toHaveText(cm3(final.volumeMm3))
  if (webgl) {
    await viewerReady(page)
    await expect(page.getByTestId('viewer')).toHaveAttribute('data-triangles', String(final.triangles))
    // exactly one canvas: the previous sample's renderer was disposed and removed
    await expect(page.locator('canvas[data-testid="viewer-canvas"]')).toHaveCount(1)
  }
  await page.reload()
  await expect(page.getByTestId('sample-hose-adapter')).toHaveAttribute('aria-checked', 'true')
  for (const id of ['bracket', 'parts-tray', FIRST]) {
    await page.getByTestId(`sample-${id}`).click()
    await expect(page.getByTestId(`sample-${id}`)).toHaveAttribute('aria-checked', 'true')
    if (webgl) await viewerReady(page)
  }
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('a failed model download shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route(`**/cad-agent/${FIRST}/step-*.glb`, (route) => (fail ? route.abort() : route.continue()))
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
  await expect(page.getByText('From a written request, an AI agent builds a 3D CAD part whose dimensions you can still change.')).toBeVisible()
  await expect(page.getByTestId('record-note')).toContainText('during development')
  await expect(page.getByTestId('record-note')).toContainText('no AI is running here')
  await expect(page.getByTestId('request')).toContainText('sensor board')
  await expect(page.getByTestId('step-1')).toContainText('Draw the outline')
  await expect(page.getByTestId('credit')).toContainText('not affiliated')
  await page.getByText('Data & models').click()
  await expect(page.getByTestId('provenance')).toContainText('SolidCraft')
  await expect(page.getByTestId('provenance')).toContainText('Claude')
})

// CAD_SHOTS=1 writes review screenshots to outputs/cad-agent/ (not part of the normal run).
test('screenshots for visual review', async ({ page }, testInfo) => {
  test.skip(!process.env.CAD_SHOTS, 'set CAD_SHOTS=1')
  test.setTimeout(90_000)
  mkdirSync(SHOTS, { recursive: true })
  const shot = async (name: string, fullPage = false) => {
    await page.waitForTimeout(500)
    await page.screenshot({ path: resolve(SHOTS, `shot_${testInfo.project.name}_${name}.png`), fullPage })
  }
  await page.goto(DEMO)
  await viewerReady(page)
  await shot('top')
  await page.getByTestId('viewer-stage').evaluate((el) => el.scrollIntoView({ block: 'start' }))
  await shot('viewer')
  await page.getByTestId('step-5').click()
  await page.getByTestId('commands').locator('summary').click()
  await shot('step5')
  await page.getByRole('radio', { name: '寸法を変える', exact: true }).click()
  await page.getByRole('radio', { name: '120 mm', exact: true }).click()
  await shot('variant')
  await page.getByTestId('reset').click()
  for (const id of ['hose-adapter', 'bracket', 'parts-tray']) {
    await page.getByTestId(`sample-${id}`).click()
    await viewerReady(page)
    await page.waitForTimeout(600)
    await page.getByTestId('viewer-stage').screenshot({ path: resolve(SHOTS, `shot_${testInfo.project.name}_${id}.png`) })
  }
  await page.getByTestId(`sample-${FIRST}`).click()
  await viewerReady(page)
  await page.evaluate(() => window.scrollTo(0, 0))
  await shot('page', true)
})
