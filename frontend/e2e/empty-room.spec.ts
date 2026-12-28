import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/empty-room'

interface Obj {
  id: string
  area: number
  polys: number[][]
  carries: string[]
}
interface Sample {
  id: string
  width: number
  height: number
  objects: Obj[]
}

/** A point inside the largest outline (scanline midpoint) — same idea as interiorPoint in compose.ts. */
function interiorPoint(polys: number[][]): { x: number; y: number } {
  const poly = [...polys].sort((a, b) => b.length - a.length)[0]!
  const ys = poly.filter((_, i) => i % 2 === 1)
  const minY = Math.min(...ys)
  const maxY = Math.max(...ys)
  let best = { x: poly[0]!, y: poly[1]!, w: -1 }
  for (const f of [0.5, 0.35, 0.65, 0.2, 0.8]) {
    const y = minY + (maxY - minY) * f + 0.01
    const xs: number[] = []
    const n = poly.length / 2
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const yi = poly[2 * i + 1]!
      const yj = poly[2 * j + 1]!
      if (yi > y !== yj > y) xs.push(poly[2 * i]! + ((y - yi) / (yj - yi)) * (poly[2 * j]! - poly[2 * i]!))
    }
    xs.sort((a, b) => a - b)
    for (let k = 0; k + 1 < xs.length; k += 2) if (xs[k + 1]! - xs[k]! > best.w) best = { x: (xs[k]! + xs[k + 1]!) / 2, y, w: xs[k + 1]! - xs[k]! }
  }
  return { x: best.x, y: best.y }
}

async function loadSample(page: Page, index = 0): Promise<Sample> {
  const root = new URL('./demos/empty-room/', new URL('/vision-playground/', page.url()))
  const { samples } = (await (await page.request.get(new URL('samples.json', root).href)).json()) as { samples: Array<{ id: string }> }
  const id = samples[index]!.id
  const base = new URL(`${id}/`, root)
  const manifest = await (await page.request.get(new URL('manifest.json', base).href)).json()
  const { objects } = (await (await page.request.get(new URL('objects.json', base).href)).json()) as { objects: Obj[] }
  return { id, width: manifest.conventions.imageWidth, height: manifest.conventions.imageHeight, objects }
}

/** Average colour of a 5×5 block of a canvas around an image-space point. */
async function colorAt(page: Page, testId: string, p: { x: number; y: number }): Promise<number[]> {
  return page.getByTestId(testId).evaluate((el, pt) => {
    const d = (el as HTMLCanvasElement).getContext('2d')!.getImageData(Math.round(pt.x) - 2, Math.round(pt.y) - 2, 5, 5).data
    const sum = [0, 0, 0, 0]
    for (let i = 0; i < d.length; i++) sum[i % 4]! += d[i]!
    return sum.map((v) => v / 25)
  }, p)
}

const diff = (a: number[], b: number[]) => Math.abs(a[0]! - b[0]!) + Math.abs(a[1]! - b[1]!) + Math.abs(a[2]! - b[2]!)

/** Tap an image-space point on the stage. */
async function tapImage(page: Page, s: Sample, p: { x: number; y: number }) {
  const stage = page.getByTestId('image-stage')
  await stage.scrollIntoViewIfNeeded()
  const box = (await stage.boundingBox())!
  await page.mouse.click(box.x + (p.x / s.width) * box.width, box.y + (p.y / s.height) * box.height)
}

/** The largest object: its interior point is far from any outline, and removing it changes the pixels there. */
const mainObject = (s: Sample) => [...s.objects].sort((a, b) => b.area - a.area)[0]!

async function ready(page: Page) {
  await expect(page.getByTestId('room-canvas')).toBeVisible()
  await expect(page.getByTestId('hint')).toBeVisible()
}

test('loads with honest labels and the AI-estimate note', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Empty Room AI' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  await ready(page)
  await expect(page.getByTestId('ai-note')).toContainText('実際の空室を撮影した写真ではありません')
  await expect(page.getByTestId('removed-count')).toHaveText('0')
  const s = await loadSample(page)
  await expect(page.getByTestId('items').getByRole('button')).toHaveCount(s.objects.length)
})

test('tap furniture → it is erased from the canvas; tap again → it is back; undo/redo', async ({ page }) => {
  await page.goto(DEMO)
  await ready(page)
  const s = await loadSample(page)
  const o = mainObject(s)
  const p = interiorPoint(o.polys)
  const before = await colorAt(page, 'room-canvas', p)
  expect(before[3]).toBe(255) // the canvas is drawn (opaque) — also proves the WebP decoded

  await tapImage(page, s, p)
  const count = page.getByTestId('removed-count')
  await expect(count).toHaveText(String(1 + o.carries.length))
  await expect(page.getByTestId(`item-${o.id}`)).toHaveAttribute('aria-pressed', 'true')
  await expect.poll(async () => diff(await colorAt(page, 'room-canvas', p), before)).toBeGreaterThan(24)
  const erased = await colorAt(page, 'room-canvas', p)
  expect(erased[3]).toBe(255) // patch alpha is 1 inside the mask: nothing shows through
  await expect(page.getByTestId('hint')).toBeHidden()

  await tapImage(page, s, p) // tap the now-empty spot: the furniture comes back
  await expect(count).toHaveText(String(o.carries.length))
  await expect.poll(async () => diff(await colorAt(page, 'room-canvas', p), before)).toBe(0)

  await page.getByTestId('undo').click()
  await expect(count).toHaveText(String(1 + o.carries.length))
  await expect.poll(async () => diff(await colorAt(page, 'room-canvas', p), erased)).toBe(0)
  await page.getByTestId('undo').click()
  await expect(count).toHaveText('0')
  await expect(page.getByTestId('undo')).toBeDisabled()
  await page.getByTestId('redo').click()
  await page.getByTestId('redo').click()
  await expect(count).toHaveText(String(o.carries.length))
  await expect(page.getByTestId('redo')).toBeDisabled()
})

test('remove all, list chips, mask view, before/after slider and reset', async ({ page }) => {
  await page.goto(DEMO)
  await ready(page)
  const s = await loadSample(page)
  const o = mainObject(s)
  const p = interiorPoint(o.polys)
  const before = await colorAt(page, 'room-canvas', p)
  const count = page.getByTestId('removed-count')

  await page.getByTestId('remove-all').click()
  await expect(count).toHaveText(String(s.objects.length))
  await expect(page.getByTestId('remove-all')).toHaveText('すべて戻す')
  await expect.poll(async () => diff(await colorAt(page, 'room-canvas', p), before)).toBeGreaterThan(24)

  // a chip puts one piece back (and whatever carries it)
  const leaf = s.objects.find((x) => x.carries.length === 0 && !s.objects.some((c) => c.carries.includes(x.id))) ?? o
  await page.getByTestId(`item-${leaf.id}`).click()
  await expect(page.getByTestId(`item-${leaf.id}`)).toHaveAttribute('aria-pressed', 'false')
  await expect(page.getByTestId('remove-all')).toHaveText('すべて消す')
  await expect(page.getByTestId('steps-object')).not.toBeEmpty()
  await expect(page.getByTestId('steps').locator('canvas')).toHaveCount(4)

  // mask view paints the regions the AI treats as furniture
  await expect.poll(async () => (await colorAt(page, 'overlay', p))[3]).toBe(0)
  await page.getByTestId('mask-toggle').click()
  await expect(page.getByTestId('mask-toggle')).toHaveAttribute('aria-pressed', 'true')
  await expect.poll(async () => (await colorAt(page, 'overlay', p))[3]).toBeGreaterThan(40)
  await page.getByTestId('mask-toggle').click()

  // before/after: the "after" canvas shows the current state
  await page.getByRole('radio', { name: '比較', exact: true }).click()
  const slider = page.getByRole('slider')
  await expect(slider).toBeVisible()
  await expect.poll(async () => diff(await colorAt(page, 'compare-canvas', p), before)).toBeGreaterThan(24)
  await slider.fill('20')
  await expect(slider).toHaveValue('20')
  await expect(page.getByTestId('ai-note')).toBeVisible()

  await page.getByTestId('reset').click()
  await expect(count).toHaveText('0')
  await ready(page)
  await expect.poll(async () => diff(await colorAt(page, 'room-canvas', p), before)).toBe(0)
  await expect(page.getByTestId('undo')).toBeDisabled()
})

test('sample switching loads another room and resets the state', async ({ page }) => {
  await page.goto(DEMO)
  await ready(page)
  const first = await loadSample(page, 0)
  const second = await loadSample(page, 1)
  await page.getByTestId('remove-all').click()
  await page.getByTestId(`sample-${second.id}`).click()
  await expect(page).toHaveURL(new RegExp(`sample=${second.id}`))
  await expect(page.getByTestId(`sample-${second.id}`)).toHaveAttribute('aria-checked', 'true')
  await ready(page)
  await expect(page.getByTestId('removed-count')).toHaveText('0')
  await expect(page.getByTestId('items').getByRole('button')).toHaveCount(second.objects.length)
  const o = mainObject(second)
  const p = interiorPoint(o.polys)
  const before = await colorAt(page, 'room-canvas', p)
  await tapImage(page, second, p)
  await expect.poll(async () => diff(await colorAt(page, 'room-canvas', p), before)).toBeGreaterThan(24)
  expect(first.id).not.toBe(second.id)
})

test('a failed asset request shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route('**/empty-room/*/empty.webp', (route) => (fail ? route.abort() : route.continue()))
  await page.goto(DEMO)
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした')
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await ready(page)
})

test('english strings and provenance are shown', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en`)
  await expect(page.getByText('Tap furniture in a photo of a lived-in room to remove it and see the room empty.')).toBeVisible()
  await expect(page.getByTestId('ai-note')).toContainText('not a photograph of the real empty room')
  await page.getByText('Data & models').click()
  await expect(page.getByTestId('provenance')).toContainText('Actual model output')
  await expect(page.getByTestId('provenance')).toContainText('IDEA-Research/grounding-dino-base')
})

// Review screenshots for a human (or agent) to look at: SHOTS=1 make e2e ARGS="empty-room -g screenshots"
test.describe('screenshots', () => {
  test.skip(!process.env.SHOTS, 'set SHOTS=1 to write screenshots to outputs/empty-room/')
  test('review screenshots of the main states', async ({ page }, info) => {
    const shot = async (name: string) => {
      await page.getByTestId('ai-note').scrollIntoViewIfNeeded()
      await page.getByRole('radiogroup', { name: '表示' }).scrollIntoViewIfNeeded()
      await page.screenshot({ path: `../outputs/empty-room/shot-${info.project.name}-${name}.png` })
    }
    await page.goto(DEMO)
    await ready(page)
    const s = await loadSample(page)
    await shot('1-initial')
    await tapImage(page, s, interiorPoint(mainObject(s).polys))
    await shot('2-one-removed')
    await page.getByTestId('remove-all').click()
    await expect(page.getByTestId('removed-count')).toHaveText(String(s.objects.length))
    await shot('3-all-removed')
    await page.getByTestId('mask-toggle').click()
    await shot('4-mask-view')
    await page.getByTestId('mask-toggle').click()
    await page.getByRole('radio', { name: '比較', exact: true }).click()
    await expect(page.getByRole('slider')).toBeVisible()
    await shot('5-compare')
    await page.screenshot({ path: `../outputs/empty-room/shot-${info.project.name}-6-full-page.png`, fullPage: true })
  })
})
