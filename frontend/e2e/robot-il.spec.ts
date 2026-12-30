import { mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/robot-il'
const SHOTS = resolve(import.meta.dirname, '../../outputs/robot-il')

interface GroupData {
  id: string
  kind: 'demo' | 'expert' | 'policy'
  demos?: number
  episodes: number
  success?: number
}
interface EpisodeData {
  group: string
  seed: number
  outcome: string
  frames: number
}
interface ManifestData {
  groups: GroupData[]
  episodes: EpisodeData[]
  links: unknown[]
  recording: { fps: number }
}

async function manifestData(page: Page): Promise<ManifestData> {
  const url = new URL('./demos/robot-il/sort-cubes/manifest.json', new URL('/vision-playground/', page.url())).href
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

async function shot(page: Page, name: string, fullPage = false) {
  mkdirSync(SHOTS, { recursive: true })
  const vp = page.viewportSize()!
  await page.screenshot({ path: resolve(SHOTS, `e2e-${name}-${test.info().project.name}-${vp.width}x${vp.height}.png`), fullPage })
}

const policies = (d: ManifestData) => d.groups.filter((g) => g.kind === 'policy').sort((a, b) => a.demos! - b.demos!)
const best = (d: ManifestData) => policies(d).reduce((b, g) => (g.success! / g.episodes >= b.success! / b.episodes ? g : b))
const of = (d: ManifestData, group: string) => d.episodes.filter((e) => e.group === group)
const percent = (g: GroupData) => Math.round((100 * g.success!) / g.episodes)

test('loads the best policy, and the chart switches policies on the same test scenes', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: '見せて教えるロボット' })).toBeVisible()
  await expect(page.getByTestId('mode-simulation')).toBeVisible()
  await expect(page.getByTestId('sim-note')).toContainText('シミュレーションの記録')
  await expect(page.getByTestId('sim-note')).toContainText('実機のロボットではなく')
  await expect(page.getByTestId('learned-note')).toContainText('実機での性能は確認していません')
  await expect(page.getByTestId('robot-credit')).toContainText('Apache-2.0')

  const data = await manifestData(page)
  const top = best(data)
  const few = policies(data)[0]!
  await expect(page.getByTestId('who')).toContainText(`お手本${top.demos}本で学習したAI`)
  await expect(page.getByTestId('score')).toContainText(`${top.success} / ${top.episodes}`)
  await expect(page.getByTestId(`point-${top.id}`)).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByTestId('episode-0')).toHaveAttribute('aria-pressed', 'true')
  await expect(page.locator('[data-testid^="episode-"]')).toHaveCount(top.episodes)
  await expect(page.locator('[data-testid^="episode-"][data-outcome="success"]')).toHaveCount(top.success!)
  await expect(page.getByTestId('outcome')).toHaveAttribute('data-outcome', of(data, top.id)[0]!.outcome)

  const scene = page.getByTestId('scene')
  const webgl = await sceneReady(page)
  if (webgl) {
    await expect(scene).toHaveAttribute('data-bodies', String(data.links.length + 1)) // every link and the cube
    expect(Number(await scene.getAttribute('data-painted'))).toBeGreaterThan(0.1)
    await expect(scene).toHaveAttribute('data-episode', `${top.id}:${of(data, top.id)[0]!.seed}`)
  }
  await shot(page, 'start')

  // tapping the chart point with the fewest demonstrations switches the policy, keeps the scene and starts playing
  await page.getByTestId(`point-${few.id}`).click()
  await expect(page.getByTestId(`point-${few.id}`)).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByTestId(`point-${top.id}`)).toHaveAttribute('aria-pressed', 'false')
  await expect(page.getByTestId('who')).toContainText(`お手本${few.demos}本で学習したAI`)
  await expect(page.getByTestId('score')).toContainText(`${few.success} / ${few.episodes}（${percent(few)}%）`)
  await expect(page.locator('[data-testid^="episode-"][data-outcome="success"]')).toHaveCount(few.success!)
  await expect(page.getByTestId('episode-0')).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByTestId('play')).toHaveAttribute('aria-pressed', 'true')
  if (webgl) await expect(scene).toHaveAttribute('data-episode', `${few.id}:${of(data, few.id)[0]!.seed}`)

  // "next failure" jumps to a failed scene of this policy
  const fails = of(data, few.id).filter((e) => e.outcome !== 'success')
  if (fails.length > 0) {
    await page.getByTestId('next-failure').click()
    await expect(page.getByTestId('outcome')).not.toHaveAttribute('data-outcome', 'success')
    await expect(page.getByTestId('failure-breakdown')).toBeVisible()
    await page.getByTestId('play').click() // pause
    const failed = Number((await page.locator('[data-testid^="episode-"][aria-pressed="true"]').getAttribute('data-testid'))!.split('-')[1])
    const duration = (of(data, few.id)[failed]!.frames - 1) / data.recording.fps
    await page.getByTestId('timeline').fill(duration.toFixed(2))
    await shot(page, 'few-failure')
    // the same scene with the best policy
    await page.getByTestId(`point-${top.id}`).click()
    await expect(page.getByTestId(`episode-${failed}`)).toHaveAttribute('aria-pressed', 'true')
    await expect(page.getByTestId('outcome')).toHaveAttribute('data-outcome', of(data, top.id)[failed]!.outcome)
  }

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('play, pause and scrub move the recording', async ({ page }) => {
  await page.goto(DEMO)
  const data = await manifestData(page)
  const top = best(data)
  const scene = page.getByTestId('scene')
  const webgl = await sceneReady(page)
  const start = webgl ? await scene.getAttribute('data-cube') : ''

  const play = page.getByTestId('play')
  const clock = page.getByTestId('clock')
  await expect(clock).toHaveText('0:00.0')
  await play.click()
  await expect(play).toHaveAttribute('aria-pressed', 'true')
  await expect.poll(async () => Number((await clock.textContent())!.split(':')[1]), { timeout: 10_000 }).toBeGreaterThan(0.5)
  await play.click()
  await expect(play).toHaveAttribute('aria-pressed', 'false')
  const held = await clock.textContent()
  await page.waitForTimeout(300)
  expect(await clock.textContent()).toBe(held)

  // pick the first successful scene and scrub to its end: the cube is somewhere else (in a tray)
  const eps = of(data, top.id)
  const i = eps.findIndex((e) => e.outcome === 'success')
  await page.getByTestId(`episode-${i}`).click()
  await expect(page.getByTestId('outcome')).toHaveAttribute('data-outcome', 'success')
  await play.click() // selecting a scene starts it; pause
  const duration = (eps[i]!.frames - 1) / data.recording.fps
  await page.getByTestId('timeline').fill((duration * 0.5).toFixed(2))
  await shot(page, 'middle')
  await page.getByTestId('timeline').fill(duration.toFixed(2))
  await expect(play).toHaveText('もう一度')
  if (webgl) {
    expect(Number(await scene.getAttribute('data-time'))).toBeGreaterThan(duration - 0.05)
    const end = (await scene.getAttribute('data-cube'))!.split(',').map(Number)
    expect(await scene.getAttribute('data-cube')).not.toBe(start)
    expect(Math.abs(end[1]!)).toBeGreaterThan(0.22) // inside one of the trays, left or right of the pick area
    await page.getByRole('button', { name: '拡大' }).click()
    await page.getByTestId('reset-view').click()
  }
  await shot(page, 'end')
  await shot(page, 'page', true)
})

test('demonstrations and the scripted demonstrator can be watched', async ({ page }) => {
  const errors = collectErrors(page)
  await page.goto(DEMO)
  const data = await manifestData(page)
  const webgl = await sceneReady(page)
  await page.getByRole('radio', { name: 'お手本', exact: true }).click()
  await expect(page.getByTestId('view-text')).toHaveAttribute('data-view', 'demo')
  await expect(page.getByTestId('chart-card')).toHaveCount(0)
  await expect(page.locator('[data-testid^="episode-"]')).toHaveCount(of(data, 'demo').length)
  await expect(page.getByTestId('who')).toContainText('お手本')
  await page.getByTestId('episode-1').click()
  await expect(page.getByTestId('episode-1')).toHaveAttribute('aria-pressed', 'true')
  if (webgl) await expect(page.getByTestId('scene')).toHaveAttribute('data-episode', `demo:${of(data, 'demo')[1]!.seed}`)
  await shot(page, 'demo')

  await page.getByRole('radio', { name: 'お手本役のプログラム' }).click()
  const expert = data.groups.find((g) => g.kind === 'expert')!
  await expect(page.getByTestId('score')).toContainText(`${expert.success} / ${expert.episodes}`)
  await expect(page.locator('[data-testid^="episode-"]')).toHaveCount(expert.episodes)
  if (webgl) await expect(page.getByTestId('scene')).toHaveAttribute('data-episode', /^expert:/)

  await page.getByRole('radio', { name: '学習したAI' }).click()
  await expect(page.getByTestId('chart-card')).toBeVisible()
  if (webgl) await expect(page.locator('canvas[data-testid="scene-canvas"]')).toHaveCount(1)
  expect(errors.filter((e) => !/webgl/i.test(e))).toEqual([])
})

test('controls are finger-sized and nothing covers the 3D view', async ({ page }) => {
  await page.goto(DEMO)
  const data = await manifestData(page)
  await expect(page.getByTestId('play')).toBeVisible()
  const stage = (await page.getByTestId('scene-stage').boundingBox())!
  expect(stage.height).toBeLessThanOrEqual(page.viewportSize()!.height * 0.6)
  const ids = ['play', 'timeline', 'reset-view', 'episode-0', 'episode-49', 'next-failure', ...policies(data).map((p) => `point-${p.id}`)]
  for (const id of ids) {
    const box = (await page.getByTestId(id).boundingBox())!
    expect(box.height, id).toBeGreaterThanOrEqual(44)
    expect(box.width, id).toBeGreaterThanOrEqual(43.5)
  }
  // the chart's hit areas do not overlap each other
  const boxes = await Promise.all(policies(data).map(async (p) => (await page.getByTestId(`point-${p.id}`).boundingBox())!))
  for (let i = 1; i < boxes.length; i++) expect(boxes[i]!.x).toBeGreaterThanOrEqual(boxes[i - 1]!.x + boxes[i - 1]!.width - 0.5)
  // transport controls sit below the stage, the chart and the status line are not on top of it
  const playBox = (await page.getByTestId('play').boundingBox())!
  expect(playBox.y).toBeGreaterThanOrEqual(stage.y + stage.height)
  const outcome = (await page.getByTestId('outcome').boundingBox())!
  expect(outcome.y + outcome.height).toBeLessThanOrEqual(stage.y + 1)
})

test('a failed recording download shows the error state with retry', async ({ page }) => {
  // Software-rendered WebKit can need most of the default 30 s here when the whole suite runs at once.
  test.setTimeout(90_000)
  let fail = true
  await page.route('**/robot-il/sort-cubes/recordings.i16', (route) => (fail ? route.abort() : route.continue()))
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
  await expect(page.getByTestId('learned-note')).toContainText('Performance on a real robot was not tested')
  await expect(page.getByTestId('who')).toContainText('AI trained on')
  await expect(page.getByTestId('next-failure')).toContainText('Next failure')
  await expect(page.locator('main')).not.toContainText('demos.robot-il')
})
