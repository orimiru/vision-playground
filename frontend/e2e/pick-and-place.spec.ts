import { mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/pick-and-place'
const SHOTS = resolve(import.meta.dirname, '../../outputs/pick-and-place')

interface ManifestData {
  bodies: Array<{ kind: string }>
  detections: unknown[]
  duration: number
  results: { placedCorrectly: number; objects: number; positionErrorMm: { mean: number } }
}

async function manifestData(page: Page, sample: string): Promise<ManifestData> {
  const url = new URL(`./demos/pick-and-place/${sample}/manifest.json`, new URL('/vision-playground/', page.url())).href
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

/** Waits for the 3D scene; returns false when this browser has no WebGL (fallback message shown). */
async function sceneReady(page: Page): Promise<boolean> {
  const scene = page.getByTestId('scene')
  await expect(scene).toHaveAttribute('data-status', /ready|no-webgl/, { timeout: 20_000 })
  if ((await scene.getAttribute('data-status')) === 'no-webgl') {
    test.info().annotations.push({ type: 'webgl', description: 'unavailable in this browser — canvas assertions skipped' })
    await expect(page.getByTestId('scene-no-webgl')).toBeVisible()
    return false
  }
  return true
}

async function shot(page: Page, name: string) {
  mkdirSync(SHOTS, { recursive: true })
  const vp = page.viewportSize()!
  await page.screenshot({ path: resolve(SHOTS, `e2e-${name}-${test.info().project.name}-${vp.width}x${vp.height}.png`), fullPage: false })
}

test('the recording loads, plays, scrubs, and the steps and overlays work', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Pick and Place' })).toBeVisible()
  await expect(page.getByTestId('mode-simulation')).toBeVisible()
  await expect(page.getByTestId('sim-note')).toContainText('シミュレーションの記録')
  await expect(page.getByTestId('sim-note')).toContainText('実機のロボットではなく')
  await expect(page.getByTestId('no-ai-note')).toContainText('学習済みのAIモデルを使っていません')
  await expect(page.getByTestId('robot-credit')).toContainText('Apache-2.0')

  const data = await manifestData(page, 'sort-by-color')
  await expect(page.getByTestId('stat-placed')).toHaveText(`${data.results.placedCorrectly} / ${data.results.objects}`)
  await expect(page.getByTestId('stat-position')).toHaveText(data.results.positionErrorMm.mean.toFixed(1))
  await expect(page.getByTestId('progress')).toContainText(`0 / ${data.results.objects}`)
  await expect(page.getByTestId('step-text')).toHaveAttribute('data-step', 'see')

  const scene = page.getByTestId('scene')
  const webgl = await sceneReady(page)
  let startPose = ''
  if (webgl) {
    await expect(scene).toHaveAttribute('data-bodies', String(data.bodies.length)) // every link and object got a mesh
    expect(Number(await scene.getAttribute('data-painted'))).toBeGreaterThan(0.1)
    startPose = (await scene.getAttribute('data-object0'))!
    await expect(page.getByTestId('scene-canvas')).toBeVisible()
  }
  await shot(page, 'start')

  // play advances the clock; pause holds it
  const play = page.getByTestId('play')
  const clock = page.getByTestId('clock')
  await play.click()
  await expect(play).toHaveAttribute('aria-pressed', 'true')
  await expect.poll(async () => Number((await clock.textContent())!.split(':')[1]), { timeout: 10_000 }).toBeGreaterThan(0.5)
  await play.click()
  await expect(play).toHaveAttribute('aria-pressed', 'false')
  const held = await clock.textContent()
  await page.waitForTimeout(300)
  expect(await clock.textContent()).toBe(held)

  // step buttons jump and switch the "robot's eyes"
  await page.getByTestId('step-locate').click()
  await expect(page.getByTestId('step-text')).toHaveAttribute('data-step', 'locate')
  await expect(page.getByTestId('step-locate')).toHaveAttribute('aria-current', 'step')
  await expect(page.getByTestId('eyes-image')).toHaveAttribute('data-view', 'objects')
  await expect(page.getByTestId('eyes-detection')).toHaveCount(data.detections.length)
  await expect(page.getByTestId('toggle-detections')).toHaveAttribute('aria-pressed', 'true')
  if (webgl) await expect(scene).toHaveAttribute('data-detections', 'true')

  await page.getByTestId('step-grasp').click()
  await expect(page.getByTestId('step-text')).toHaveAttribute('data-step', 'grasp')
  await expect(page.getByTestId('current-object')).toContainText('トレー')
  await expect(page.getByTestId('eyes-image')).toHaveAttribute('data-view', 'grasp')
  await page.getByTestId('step-place').click()
  await expect(page.getByTestId('step-text')).toHaveAttribute('data-step', 'place')

  await page.getByTestId('toggle-cloud').click()
  if (webgl) await expect(scene).toHaveAttribute('data-cloud', 'true', { timeout: 15_000 })
  await page.getByRole('radio', { name: '深度', exact: true }).click()
  await expect(page.getByTestId('eyes-image')).toHaveAttribute('data-view', 'depth')
  await expect(page.getByTestId('eyes-overlay')).toHaveCount(0)

  // scrub into the middle (an object in the gripper), then to the end: everything is placed
  const timeline = page.getByTestId('timeline')
  await timeline.fill(String((data.duration * 0.45).toFixed(2)))
  await shot(page, 'middle')
  await timeline.fill(String(data.duration))
  await expect(page.getByTestId('progress')).toContainText(`${data.results.objects} / ${data.results.objects}`)
  await expect(page.getByTestId('step-text')).toHaveAttribute('data-step', 'done')
  await expect(play).toHaveText('もう一度')
  if (webgl) {
    expect(Number(await scene.getAttribute('data-time'))).toBeGreaterThan(data.duration - 0.05)
    expect(await scene.getAttribute('data-object0')).not.toBe(startPose) // the object really moved
    await expect(scene).toHaveAttribute('data-lifted', String(data.results.objects)) // no overlay ghosts left behind
    await page.getByRole('button', { name: '拡大' }).click()
    await page.getByTestId('reset-view').click()
  }
  await shot(page, 'end')

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('controls are finger-sized and the 3D stage leaves room to scroll', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByTestId('play')).toBeVisible()
  const stage = (await page.getByTestId('scene-stage').boundingBox())!
  expect(stage.height).toBeLessThanOrEqual(page.viewportSize()!.height * 0.6)
  for (const id of ['play', 'timeline', 'step-see', 'step-place', 'toggle-cloud', 'toggle-detections', 'reset-view']) {
    const box = (await page.getByTestId(id).boundingBox())!
    expect(box.height, id).toBeGreaterThanOrEqual(44)
  }
  // nothing is drawn on top of the 3D view: the transport controls sit below the stage
  const playBox = (await page.getByTestId('play').boundingBox())!
  expect(playBox.y).toBeGreaterThanOrEqual(stage.y + stage.height)
})

test('sample switching loads another recording and survives reload', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  const webgl = await sceneReady(page)
  await page.getByTestId('sample-mixed-shapes').click()
  await expect(page).toHaveURL(/sample=mixed-shapes/)
  await expect(page.getByTestId('sample-mixed-shapes')).toHaveAttribute('aria-checked', 'true')
  const data = await manifestData(page, 'mixed-shapes')
  await expect(page.getByTestId('stat-placed')).toHaveText(`${data.results.placedCorrectly} / ${data.results.objects}`)
  await expect(page.getByTestId('clock')).toHaveText('0:00.0') // state was reset with the sample
  if (webgl) {
    await sceneReady(page)
    await expect(page.getByTestId('scene')).toHaveAttribute('data-bodies', String(data.bodies.length))
    await expect(page.locator('canvas[data-testid="scene-canvas"]')).toHaveCount(1) // the previous renderer was disposed
  }
  await page.reload()
  await expect(page.getByTestId('sample-mixed-shapes')).toHaveAttribute('aria-checked', 'true')
  for (const id of ['sort-by-size', 'sort-by-color']) {
    await page.getByTestId(`sample-${id}`).click()
    await expect(page.getByTestId(`sample-${id}`)).toHaveAttribute('aria-checked', 'true')
    if (webgl) await sceneReady(page)
  }
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('a failed recording download shows the error state with retry', async ({ page }) => {
  // Software-rendered WebKit can need most of the default 30 s here when the whole suite runs at once.
  test.setTimeout(90_000)
  let fail = true
  await page.route('**/pick-and-place/sort-by-color/poses.f32', (route) => (fail ? route.abort() : route.continue()))
  await page.goto(DEMO)
  const scene = page.getByTestId('scene')
  await expect(page.getByRole('alert').or(scene)).toBeVisible()
  if ((await scene.count()) && (await scene.getAttribute('data-status')) === 'no-webgl') return // nothing is downloaded without WebGL
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした', { timeout: 20_000 })
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await expect(page.getByTestId('scene')).toHaveAttribute('data-status', 'ready', { timeout: 20_000 })
})

test('English strings are complete', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en`)
  await expect(page.getByTestId('sim-note')).toContainText('not a real robot')
  await expect(page.getByTestId('step-grasp')).toContainText('Grasp')
  await expect(page.getByTestId('no-ai-note')).toContainText('no trained AI model')
  await expect(page.locator('main')).not.toContainText('demos.pick-and-place')
})
