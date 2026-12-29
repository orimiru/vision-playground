import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/count-anything'

interface Cand {
  bbox: [number, number, number, number]
  area: number
  polys: number[][]
}

/** Tap the middle of a candidate's largest contour, mapped from image pixels to the page. */
async function tapCandidate(page: Page, sample: string, pick: (c: Cand[]) => Cand) {
  const base = new URL(`./demos/count-anything/${sample}/`, new URL('/vision-playground/', page.url()))
  const manifest = await (await page.request.get(new URL('manifest.json', base).href)).json()
  const { candidates } = (await (await page.request.get(new URL('candidates.json', base).href)).json()) as { candidates: Cand[] }
  const c = pick(candidates)
  const poly = [...c.polys].sort((a, b) => b.length - a.length)[0]!
  let cx = 0
  let cy = 0
  for (let i = 0; i < poly.length; i += 2) {
    cx += poly[i]! / (poly.length / 2)
    cy += poly[i + 1]! / (poly.length / 2)
  }
  const stage = page.getByTestId('image-stage')
  await stage.scrollIntoViewIfNeeded()
  const box = (await stage.boundingBox())!
  await page.mouse.click(box.x + (cx / manifest.conventions.imageWidth) * box.width, box.y + (cy / manifest.conventions.imageHeight) * box.height)
}

const biggest = (c: Cand[]) => [...c].sort((a, b) => b.area - a.area)[Math.floor(c.length / 3)]!

test('tap an object → similar objects are counted; slider, views and reset work', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Count Anything' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  await expect(page.getByTestId('hint')).toBeVisible()
  await expect(page.getByTestId('count')).toHaveText('–')

  await tapCandidate(page, 'tools', biggest)
  const count = page.getByTestId('count')
  await expect(count).not.toHaveText('–')
  const initial = Number(await count.textContent())
  expect(initial).toBeGreaterThanOrEqual(1)

  // lowering the threshold can only add matches; raising it to the top leaves the example
  const slider = page.getByRole('slider')
  await slider.fill('0')
  expect(Number(await count.textContent())).toBeGreaterThanOrEqual(initial)
  await slider.fill('0.99')
  await expect(count).toHaveText('1')

  await page.getByRole('radio', { name: '上位K個' }).click()
  await page.getByRole('slider').fill('5')
  expect(Number(await count.textContent())).toBeLessThanOrEqual(5)

  for (const name of ['枠', 'ヒートマップ', 'マスク']) await page.getByRole('radio', { name, exact: true }).click()

  await page.getByTestId('reset').click()
  await expect(count).toHaveText('–')
  await expect(page.getByTestId('hint')).toBeVisible()
})

test('sample switching loads another image and survives reload', async ({ page }) => {
  await page.goto(DEMO)
  await page.getByTestId('sample-vegetable-stand').click()
  await expect(page).toHaveURL(/sample=vegetable-stand/)
  await expect(page.getByTestId('sample-vegetable-stand')).toHaveAttribute('aria-checked', 'true')
  await tapCandidate(page, 'vegetable-stand', biggest)
  await expect(page.getByTestId('count')).not.toHaveText('–')
  await page.reload()
  await expect(page.getByTestId('sample-vegetable-stand')).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('count')).toHaveText('–')
})

test('an unknown sample id falls back to the first sample', async ({ page }) => {
  await page.goto(`${DEMO}?sample=nope`)
  await expect(page.getByTestId('sample-tools')).toHaveAttribute('aria-checked', 'true')
})

test('a failed asset request shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route('**/count-anything/tools/features.f16', (route) => (fail ? route.abort() : route.continue()))
  await page.goto(DEMO)
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした')
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await expect(page.getByTestId('hint')).toBeVisible()
})

test('english strings and provenance are shown', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en`)
  await expect(page.getByText('Tap one object. Every similar object is found and counted.')).toBeVisible()
  await page.getByText('Data & models').click()
  await expect(page.getByTestId('provenance')).toContainText('Actual model output')
  await expect(page.getByTestId('provenance')).toContainText('facebook/sam2.1-hiera-large')
})
