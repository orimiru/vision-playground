import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/change-detection'

interface Truth {
  changes: Array<{ id: string; parts: Array<{ bbox: [number, number, number, number] }> }>
}

async function sampleJson<T>(page: Page, sample: string, file: string): Promise<T> {
  const base = new URL(`./demos/change-detection/${sample}/`, new URL('/vision-playground/', page.url()))
  return (await (await page.request.get(new URL(file, base).href)).json()) as T
}

/** Tap a point given in image pixels on the (single) ImageStage. */
async function tapImage(page: Page, x: number, y: number, size: [number, number]) {
  const stage = page.getByTestId('image-stage')
  // centre it: "if needed" can leave the top of the stage under the sticky header
  await stage.evaluate((el) => el.scrollIntoView({ block: 'center' }))
  const box = (await stage.boundingBox())!
  await page.mouse.click(box.x + (x / size[0]) * box.width, box.y + (y / size[1]) * box.height)
}

const view = (page: Page, name: string) => page.getByRole('radiogroup', { name: '表示' }).getByRole('radio', { name, exact: true })

async function noOverflow(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1)
}

test('loads, wipes between before and after, and the alignment toggle swaps the image', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Spot the Difference' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()

  const after = page.getByTestId('after-image')
  await expect(after).toHaveAttribute('src', /after_aligned\.webp$/)
  await expect(after).toHaveJSProperty('complete', true)
  expect(await after.evaluate((el: HTMLImageElement) => el.naturalWidth)).toBeGreaterThan(0)

  // the wipe: the "before" layer is clipped by the slider position
  const beforeLayer = page.getByRole('img', { name: 'まえ' }).locator('..')
  await expect(beforeLayer).toHaveAttribute('style', /inset\(0(px)? 50% 0(px)? 0(px)?\)/)
  await page.getByRole('slider').fill('20')
  await expect(beforeLayer).toHaveAttribute('style', /inset\(0(px)? 80% 0(px)? 0(px)?\)/)

  const toggle = page.getByTestId('align-toggle')
  await expect(toggle).toHaveAttribute('aria-pressed', 'true')
  const hintOn = await page.getByTestId('align-hint').textContent()
  await toggle.click()
  await expect(toggle).toHaveAttribute('aria-pressed', 'false')
  await expect(after).toHaveAttribute('src', /\/after\.webp$/)
  expect(await page.getByTestId('align-hint').textContent()).not.toBe(hintOn)
  await toggle.click()
  await expect(after).toHaveAttribute('src', /after_aligned\.webp$/)
  await noOverflow(page)
})

test('sample switching loads another pair and survives reload', async ({ page }) => {
  await page.goto(DEMO)
  const first = await page.getByTestId('after-image').getAttribute('src')
  await page.getByTestId('sample-room').click()
  await expect(page).toHaveURL(/sample=room/)
  await expect(page.getByTestId('sample-room')).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('after-image')).toHaveAttribute('src', /room\/after_aligned\.webp$/)
  expect(await page.getByTestId('after-image').getAttribute('src')).not.toBe(first)
  await page.reload()
  await expect(page.getByTestId('after-image')).toHaveAttribute('src', /room\/after_aligned\.webp$/)
})

test('threshold slider changes the number of regions; methods, list focus and reset work', async ({ page }) => {
  await page.goto(DEMO)
  await view(page, '違いを見る').click()
  const count = page.getByTestId('region-count')
  await expect(count).toHaveText(/^\d+$/)
  const initial = Number(await count.textContent())
  expect(initial).toBeGreaterThan(0)

  // the overlay canvas really has pixels drawn
  const painted = () =>
    page.getByTestId('heat-canvas').evaluate((c: HTMLCanvasElement) => {
      const d = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data
      let n = 0
      for (let i = 3; i < d.length; i += 4) if (d[i]! > 200) n++
      return n
    })
  const paintedInitial = await painted()
  expect(paintedInitial).toBeGreaterThan(0)

  const slider = page.getByRole('slider')
  await slider.fill('250')
  await expect(count).not.toHaveText(String(initial))
  const high = Number(await count.textContent())
  expect(high).toBeLessThan(initial)
  expect(await painted()).toBeLessThan(paintedInitial)
  await slider.fill('30')
  await expect(count).not.toHaveText(String(high))
  expect(Number(await count.textContent())).toBeGreaterThan(initial)

  await page.getByTestId('reset').click()
  await expect(count).toHaveText(String(initial))

  // tapping a list entry marks it as the focused region
  const firstItem = page.getByTestId('region-list').getByRole('button').first()
  await firstItem.click()
  await expect(firstItem).toHaveAttribute('aria-pressed', 'true')

  // classical colour difference has its own threshold and count
  await page.getByRole('radio', { name: '色の差', exact: true }).click()
  await expect(count).toHaveText((await page.getByTestId('count-rgb').locator('span').textContent())!)
  await page.getByRole('radio', { name: 'まえ', exact: true }).click()
  await page.getByTestId('heat-toggle').click()
  expect(await painted()).toBe(0)
  await noOverflow(page)
})

test('feature matches are drawn between the two photos', async ({ page }) => {
  await page.goto(DEMO)
  await view(page, '位置合わせ').click()
  const lines = page.getByTestId('matches-svg').locator('line')
  const all = await lines.count()
  expect(all).toBeGreaterThan(20)
  expect(Number(await page.getByTestId('inliers').textContent())).toBeGreaterThan(50)
  await page.getByTestId('outlier-toggle').click()
  expect(await lines.count()).toBeLessThanOrEqual(all)
  expect(await page.getByTestId('matches-svg').locator('line[data-inlier="0"]').count()).toBe(0)
  await noOverflow(page)
})

test('game: tap, reveal, human and AI are scored against the key, reset', async ({ page }) => {
  await page.goto(DEMO)
  const manifest = await sampleJson<{ conventions: { imageWidth: number; imageHeight: number } }>(page, 'tools', 'manifest.json')
  const truth = await sampleJson<Truth>(page, 'tools', 'truth.json')
  const size: [number, number] = [manifest.conventions.imageWidth, manifest.conventions.imageHeight]
  const n = truth.changes.length

  await view(page, 'ゲーム').click()
  await expect(page.getByTestId('timer')).toHaveText('0:00')
  // taps before Start do nothing
  await tapImage(page, size[0] / 2, size[1] / 2, size)
  await expect(page.getByTestId('tap-count')).toHaveText('0')

  await page.getByTestId('game-start').click()
  const [x, y, w, h] = truth.changes[0]!.parts[0]!.bbox
  await tapImage(page, x + w / 2, y + h / 2, size) // a real difference
  await expect(page.getByTestId('tap-count')).toHaveText('1')
  await tapImage(page, size[0] * 0.5, size[1] * 0.985, size) // nothing changes at the bottom edge
  await expect(page.getByTestId('tap-count')).toHaveText('2')
  await expect(page.getByTestId('tap-marker')).toHaveCount(2)
  await page.getByRole('radio', { name: 'あと', exact: true }).click()
  await expect(page.getByTestId('game-image')).toHaveAttribute('src', /after_aligned\.webp$/)
  await expect(page.getByTestId('timer')).not.toHaveText('0:00', { timeout: 5000 })

  await page.getByTestId('game-reveal').click()
  const result = page.getByTestId('game-result')
  await expect(result).toBeVisible()
  await expect(page.getByTestId('score-you')).toHaveText(`1 / ${n}`)
  await expect(result).toContainText('はずれ 1 回')
  const ai = (await page.getByTestId('score-ai').textContent())!
  expect(ai).toMatch(new RegExp(`^\\d+ / ${n}$`))
  expect(Number(ai.split(' ')[0])).toBeGreaterThan(0)
  await expect(page.getByTestId('score-rgb')).toHaveText(new RegExp(`^\\d+ / ${n}$`))
  expect(await page.getByTestId('truth-box').count()).toBeGreaterThanOrEqual(n)
  await expect(result.locator('tbody tr')).toHaveCount(n)
  // revealed: further taps are ignored and the clock stands still
  const frozen = await page.getByTestId('timer').textContent()
  await tapImage(page, size[0] * 0.3, size[1] * 0.3, size)
  await expect(page.getByTestId('tap-count')).toHaveText('2')
  await noOverflow(page)

  await page.getByTestId('reset').click()
  await expect(result).toHaveCount(0)
  await expect(page.getByTestId('tap-count')).toHaveText('0')
  await expect(page.getByTestId('timer')).toHaveText('0:00')
  await expect(page.getByTestId('game-start')).toBeVisible()
  expect(frozen).not.toBe('0:00')
})

test('a failed asset request shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route('**/change-detection/tools/diff_rgb.png', (route) => (fail ? route.abort() : route.continue()))
  await page.goto(DEMO)
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした')
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await expect(page.getByTestId('after-image')).toBeVisible()
})

test('english strings and provenance are shown', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en`)
  await expect(page.getByRole('radio', { name: 'Differences', exact: true })).toBeVisible()
  await expect(page.getByTestId('align-toggle')).toHaveText('Alignment: ON')
  await page.getByText('Data & models').click()
  await expect(page.getByTestId('provenance')).toContainText('Partly synthetic')
  await expect(page.getByTestId('provenance')).toContainText('dinov2')
})

// Visual review helper: CD_SHOTS=1 writes screenshots of every view to outputs/change-detection/.
test('screenshots for review', async ({ page }, info) => {
  test.skip(!process.env.CD_SHOTS, 'set CD_SHOTS=1 to capture screenshots')
  test.setTimeout(120_000)
  const { width, height } = page.viewportSize()!
  const shot = async (name: string, fullPage = false) => {
    await page.waitForTimeout(400)
    await page.screenshot({ path: `../outputs/change-detection/shots/${info.project.name}-${width}x${height}-${name}.png`, fullPage })
  }
  await page.goto(`${DEMO}?sample=${process.env.CD_SAMPLE ?? 'tools'}`)
  await page.waitForLoadState('networkidle')
  await shot('compare-page', true)
  await page.getByTestId('align-toggle').click()
  await page.getByTestId('after-image').scrollIntoViewIfNeeded()
  await shot('compare-unaligned')
  await view(page, '違いを見る').click()
  await page.getByTestId('image-stage').scrollIntoViewIfNeeded()
  await shot('diff-feature')
  await page.getByRole('radio', { name: '色の差', exact: true }).click()
  await page.getByTestId('region-list').getByRole('button').first().click()
  await shot('diff-rgb')
  await page.getByTestId('region-list').scrollIntoViewIfNeeded()
  await shot('diff-list')
  await view(page, '位置合わせ').click()
  await page.getByTestId('matches-svg').scrollIntoViewIfNeeded()
  await shot('matches')
  await view(page, 'ゲーム').click()
  const manifest = await sampleJson<{ conventions: { imageWidth: number; imageHeight: number } }>(page, process.env.CD_SAMPLE ?? 'tools', 'manifest.json')
  const truth = await sampleJson<Truth>(page, process.env.CD_SAMPLE ?? 'tools', 'truth.json')
  const size: [number, number] = [manifest.conventions.imageWidth, manifest.conventions.imageHeight]
  await page.getByTestId('game-start').click()
  for (const c of truth.changes.slice(0, 2)) await tapImage(page, c.parts[0]!.bbox[0] + c.parts[0]!.bbox[2] / 2, c.parts[0]!.bbox[1] + c.parts[0]!.bbox[3] / 2, size)
  await tapImage(page, size[0] * 0.5, size[1] * 0.985, size)
  await page.getByTestId('game-reveal').click()
  await page.getByTestId('image-stage').scrollIntoViewIfNeeded()
  await shot('game-revealed')
  await page.getByTestId('game-result').scrollIntoViewIfNeeded()
  await shot('game-result')
})
