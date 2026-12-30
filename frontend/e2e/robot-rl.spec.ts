import { mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/robot-rl'
const SAMPLE = 'lift-cube'
const SHOTS = resolve(import.meta.dirname, '../../outputs/robot-rl')

interface ManifestData {
  stages: Array<{ iteration: number; successes: number; episodes: number; shownSuccess: boolean[] }>
  episodes: unknown[]
  grid: number
  failure: { from: string; finalDistanceCm: number } | null
  stress: { episodes: number; successes: number }
  recording: { frameCount: number; fps: number }
  kinematics: { links: unknown[] }
  evaluation: { episodes: number; successes: number }
}

async function manifestData(page: Page): Promise<ManifestData> {
  const url = new URL(`./demos/robot-rl/${SAMPLE}/manifest.json`, new URL('/vision-playground/', page.url())).href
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

/** Stop the loop and put the clock at t seconds. */
async function scrub(page: Page, t: number) {
  await page.getByTestId('timeline').fill(t.toFixed(2))
  await expect(page.getByTestId('play')).toHaveAttribute('aria-pressed', 'false')
}

test('the trained robots load and play; stages, the curve and the single view work', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Robot RL' })).toBeVisible()
  await expect(page.getByTestId('mode-simulation')).toBeVisible()
  await expect(page.getByTestId('sim-note')).toContainText('シミュレーションの記録')
  await expect(page.getByTestId('sim-note')).toContainText('強化学習で学習したAI')
  await expect(page.getByTestId('sim-note')).toContainText('実機のロボットではなく')
  await expect(page.getByTestId('learned-note')).toContainText('人が用意したもの')
  await expect(page.getByTestId('robot-credit')).toContainText('Apache-2.0')

  const data = await manifestData(page)
  const last = data.stages.length - 1
  const duration = (data.recording.frameCount - 1) / data.recording.fps
  const final = data.stages[last]!
  expect(final.successes / final.episodes).toBeGreaterThanOrEqual(0.8) // a "trained" policy that mostly fails must not be published
  expect(data.stages[0]!.successes).toBeLessThan(final.successes)

  // starts on the trained stage with its honest count
  await expect(page.getByTestId('stage-name')).toHaveAttribute('data-stage', String(last))
  await expect(page.getByTestId(`stage-${last}`)).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('stat-success')).toHaveText(`${final.successes} / ${final.episodes}`)
  await expect(page.getByTestId('stat-grid')).toHaveText(`${final.shownSuccess.slice(0, data.grid).filter(Boolean).length} / ${data.grid}`)

  const scene = page.getByTestId('scene')
  const webgl = await sceneReady(page)
  const play = page.getByTestId('play')
  const clock = page.getByTestId('clock')
  if (webgl) {
    await expect(scene).toHaveAttribute('data-arms', String(data.grid))
    await expect(scene).toHaveAttribute('data-links', String(data.grid * data.kinematics.links.length))
    expect(Number(await scene.getAttribute('data-painted'))).toBeGreaterThan(0.1)
    await expect(page.getByTestId('scene-canvas')).toBeVisible()
    // plays by itself once loaded
    await expect(play).toHaveAttribute('aria-pressed', 'true')
    await expect.poll(async () => Number.parseFloat((await clock.textContent())!), { timeout: 10_000 }).toBeGreaterThan(0.3)
    // pause holds the clock
    await play.click()
    await expect(play).toHaveAttribute('aria-pressed', 'false')
    const held = await clock.textContent()
    await page.waitForTimeout(300)
    expect(await clock.textContent()).toBe(held)
  }

  // end of the episode, trained: most cubes are inside their target
  await scrub(page, duration)
  if (webgl) {
    await expect(scene).toHaveAttribute('data-ended', 'true')
    await expect(scene).toHaveAttribute('data-stage', String(last))
    expect(Number(await scene.getAttribute('data-near'))).toBeGreaterThanOrEqual(Math.floor(data.grid * 0.75))
  }
  const trainedCube = webgl ? await scene.getAttribute('data-cube0') : ''
  await shot(page, 'trained-end')

  // untrained stage via its button: restarts playback, numbers change, cubes stay where they were
  await page.getByTestId('stage-0').click()
  await expect(page.getByTestId('stage-name')).toHaveAttribute('data-stage', '0')
  await expect(page.getByTestId('stat-success')).toHaveText(`${data.stages[0]!.successes} / ${data.stages[0]!.episodes}`)
  await expect(page.getByTestId('stat-iteration')).toHaveText('0')
  await expect(play).toHaveAttribute('aria-pressed', 'true')
  await scrub(page, duration)
  if (webgl) {
    await expect(scene).toHaveAttribute('data-stage', '0')
    expect(Number(await scene.getAttribute('data-near'))).toBeLessThanOrEqual(1)
    expect(await scene.getAttribute('data-cube0')).not.toBe(trainedCube)
  }
  await shot(page, 'untrained-end')

  // tapping the right end of the curve selects the trained stage; the left end the untrained one
  const curve = page.getByTestId('curve')
  await curve.scrollIntoViewIfNeeded()
  const box = (await curve.boundingBox())!
  await curve.click({ position: { x: box.width * 0.96, y: box.height * 0.4 } })
  await expect(page.getByTestId('stage-name')).toHaveAttribute('data-stage', String(last))
  await curve.click({ position: { x: box.width * 0.11, y: box.height * 0.6 } })
  await expect(page.getByTestId('stage-name')).toHaveAttribute('data-stage', '0')
  // a middle stage through its button
  const mid = Math.floor(last / 2)
  await page.getByTestId(`stage-${mid}`).click()
  await expect(page.getByTestId('stat-iteration')).toHaveText(data.stages[mid]!.iteration.toLocaleString('en-US'))
  await shot(page, 'curve')

  // single view: one arm, layouts can be stepped through
  await page.getByRole('radio', { name: '1台', exact: true }).click()
  await page.getByTestId(`stage-${last}`).click()
  if (webgl) {
    await sceneReady(page)
    await expect(scene).toHaveAttribute('data-arms', '1')
    await expect(page.locator('canvas[data-testid="scene-canvas"]')).toHaveCount(1) // the previous renderer was disposed
  }
  await expect(page.getByTestId('episode-text')).toHaveAttribute('data-episode', '0')
  await page.getByTestId('episode-next').click()
  await expect(page.getByTestId('episode-text')).toHaveAttribute('data-episode', '1')
  await page.getByTestId('episode-prev').click()
  await page.getByTestId('episode-prev').click()
  await expect(page.getByTestId('episode-text')).toHaveAttribute('data-episode', String(data.grid - 1))
  await scrub(page, duration * 0.6)
  await shot(page, 'single')

  // the larger test of the trained policy is stated, and a failure is offered exactly when one exists
  await expect(page.getByTestId('stress-note')).toContainText(`${data.stress.successes.toLocaleString('en-US')} / ${data.stress.episodes.toLocaleString('en-US')}`)
  const failure = page.getByTestId('show-failure')
  if (data.failure === null) {
    await expect(failure).toHaveCount(0)
  } else {
    await page.getByTestId('stage-0').click()
    await failure.click()
    await expect(page.getByTestId('stage-name')).toHaveAttribute('data-stage', String(last))
    await expect(page.getByTestId('failure-card')).toContainText('失敗')
    await expect(page.getByTestId('failure-card')).toContainText(data.failure.finalDistanceCm.toFixed(1))
    await expect(page.getByTestId('episode-card')).toHaveCount(0)
    await scrub(page, duration)
    if (webgl) {
      await sceneReady(page)
      await expect(scene).toHaveAttribute('data-arms', '1')
      await expect(scene).toHaveAttribute('data-near', '0') // the cube is not at the target at the end
    }
    await shot(page, 'failure')
    await page.getByTestId('failure-back').click()
    await expect(page.getByTestId('episode-card')).toBeVisible()
  }
  if (webgl) {
    await page.getByRole('button', { name: '拡大' }).click()
    await page.getByTestId('reset-view').click()
  }

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('controls are finger-sized and nothing covers the 3D view', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByTestId('play')).toBeVisible()
  const data = await manifestData(page)
  const stage = (await page.getByTestId('scene-stage').boundingBox())!
  expect(stage.height).toBeLessThanOrEqual(page.viewportSize()!.height * 0.6)
  const ids = ['play', 'timeline', 'reset-view', 'stage-0', `stage-${data.stages.length - 1}`]
  for (const id of ids) {
    const box = (await page.getByTestId(id).boundingBox())!
    expect(box.height, id).toBeGreaterThanOrEqual(44)
  }
  for (const name of ['1台', '0.5×']) {
    const box = (await page.getByRole('radio', { name, exact: true }).boundingBox())!
    expect(box.height, name).toBeGreaterThanOrEqual(44)
  }
  // the transport controls sit below the stage, the view switch above it
  const playBox = (await page.getByTestId('play').boundingBox())!
  expect(playBox.y).toBeGreaterThanOrEqual(stage.y + stage.height)
  const viewBox = (await page.getByRole('radio', { name: '1台', exact: true }).boundingBox())!
  expect(viewBox.y + viewBox.height).toBeLessThanOrEqual(stage.y)
  // the curve is a real tap target on a phone
  const curve = (await page.getByTestId('curve').boundingBox())!
  expect(curve.height).toBeGreaterThanOrEqual(120)
})

test('a failed recording download shows the error state with retry', async ({ page }) => {
  // Software-rendered WebKit can need most of the default 30 s here when the whole suite runs at once.
  test.setTimeout(90_000)
  let fail = true
  await page.route(`**/robot-rl/${SAMPLE}/recording.i16`, (route) => (fail ? route.abort() : route.continue()))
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
  await expect(page.getByTestId('sim-note')).toContainText('reinforcement learning')
  await expect(page.getByTestId('learned-note')).toContainText('Provided by a human')
  await expect(page.getByRole('radio', { name: '1 robot', exact: true })).toBeVisible()
  await expect(page.getByTestId('stage-0')).toContainText('Before')
  await expect(page.locator('main')).not.toContainText('demos.robot-rl')
})

// Visual review helper, not an assertion: SHOTS=1 E2E_PORT=4187 make e2e ARGS="robot-rl -g review"
test('review screenshots', async ({ page }) => {
  test.skip(!process.env.SHOTS, 'set SHOTS=1 to capture review screenshots')
  await page.goto(DEMO)
  const data = await manifestData(page)
  const duration = (data.recording.frameCount - 1) / data.recording.fps
  if (!(await sceneReady(page))) return
  const stage = page.getByTestId('scene-stage')
  for (const [i, s] of data.stages.entries()) {
    await page.getByTestId(`stage-${i}`).click()
    for (const f of [0.45, 1]) {
      await scrub(page, duration * f)
      await page.evaluate(() => window.scrollTo(0, 0))
      await stage.scrollIntoViewIfNeeded()
      await shot(page, `review-many-${String(s.iteration).padStart(4, '0')}-${f === 1 ? 'end' : 'mid'}`)
    }
  }
  // the 3D view alone, trained, end of the episode: source of the sample thumbnail
  await stage.screenshot({ path: resolve(SHOTS, `stage-trained-${test.info().project.name}.png`) })
  await page.getByTestId('curve-card').scrollIntoViewIfNeeded()
  await shot(page, 'review-curve')
  await page.getByRole('radio', { name: '1台', exact: true }).click()
  await sceneReady(page)
  for (const i of [0, data.stages.length - 1]) {
    await page.getByTestId(`stage-${i}`).click()
    for (const f of [0.3, 0.5, 1]) {
      await scrub(page, duration * f)
      await stage.scrollIntoViewIfNeeded()
      await shot(page, `review-one-${String(data.stages[i]!.iteration).padStart(4, '0')}-${Math.round(f * 100)}`)
    }
  }
  // close-up of the grasp
  for (let i = 0; i < 4; i++) await page.getByRole('button', { name: '拡大' }).click()
  for (const f of [0.25, 0.4, 0.7]) {
    await scrub(page, duration * f)
    await stage.screenshot({ path: resolve(SHOTS, `closeup-${Math.round(f * 100)}-${test.info().project.name}.png`) })
  }
  await page.evaluate(() => window.scrollTo(0, 0))
  await shot(page, 'review-top')
})
