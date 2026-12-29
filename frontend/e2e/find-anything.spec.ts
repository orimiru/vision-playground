import { expect, test, type Page } from '@playwright/test'

const DEMO = './playground/find-anything'

interface Cand {
  bbox: [number, number, number, number]
  area: number
  polys: number[][]
}

const count = (page: Page) => page.getByTestId('count')
const countNumber = async (page: Page) => Number(await count(page).textContent())

/** True when the overlay canvas has any cyan highlight stroke (#22d3ee). */
async function overlayHasHighlight(page: Page) {
  return page.getByTestId('overlay').evaluate((c: HTMLCanvasElement) => {
    const d = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data
    for (let i = 0; i < d.length; i += 4) if (d[i]! < 80 && d[i + 1]! > 180 && d[i + 2]! > 200 && d[i + 3]! > 200) return true
    return false
  })
}

test('pick a word → regions are highlighted and ranked; threshold, views and reset work', async ({ page }) => {
  await page.goto(`${DEMO}?sample=work-desk`)
  await expect(page.getByRole('heading', { level: 1, name: 'Find Anything' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  await expect(page.getByTestId('mode-on-device')).toHaveCount(0)
  await expect(page.getByTestId('hint')).toBeVisible()
  await expect(page.getByTestId('list-only-note')).toContainText('だけです')
  await expect(count(page)).toHaveText('–')
  expect(await overlayHasHighlight(page)).toBe(false)

  await page.getByTestId('query-mouse').click()
  await expect(page.getByTestId('query-mouse')).toHaveAttribute('aria-pressed', 'true')
  await expect(count(page)).not.toHaveText('–')
  const initial = await countNumber(page)
  expect(initial).toBeGreaterThanOrEqual(1)
  await expect(page.getByTestId('ranking').getByRole('button')).toHaveCount(Math.min(initial, 8))
  expect(await overlayHasHighlight(page)).toBe(true)

  // the threshold changes the number of matches monotonically
  const slider = page.getByRole('slider')
  await slider.fill('0.05')
  const low = await countNumber(page)
  expect(low).toBeGreaterThan(initial)
  await slider.fill('0.95')
  expect(await countNumber(page)).toBeLessThanOrEqual(initial)

  for (const name of ['枠', 'ヒートマップ', 'マスク']) await page.getByRole('radio', { name, exact: true }).click()

  // tapping a ranking row focuses that region and shows the words closest to it
  await slider.fill('0.05')
  await page.getByTestId('ranking').getByRole('button').first().click()
  await expect(page.getByTestId('reverse')).toBeVisible()
  await expect(page.getByTestId('reverse').getByRole('button', { name: /マウス/ })).toBeVisible()

  await page.getByTestId('reset').click()
  await expect(count(page)).toHaveText('–')
  await expect(page.getByTestId('hint')).toBeVisible()
  await expect(page.getByTestId('reverse')).toHaveCount(0)
  await expect(page.getByRole('slider')).not.toHaveValue('0.05')
})

test('a word that is not in the photo gives an honest empty result', async ({ page }) => {
  await page.goto(DEMO)
  const absent = page.getByTestId('chips-absent')
  await expect(absent).toBeVisible()
  await absent.getByTestId('query-bicycle').click()
  await expect(count(page)).toHaveText('0')
  await expect(page.getByTestId('empty')).toContainText('見つかりませんでした')
  await expect(page.getByTestId('ranking')).toHaveCount(0)
  expect(await overlayHasHighlight(page)).toBe(false)
})

test('the search box only filters the precomputed words', async ({ page }) => {
  await page.goto(`${DEMO}?sample=work-desk`)
  const input = page.getByTestId('query-input')
  await input.fill('とけ') // kana reading of 時計
  await expect(page.getByTestId('query-clock')).toBeVisible()
  await expect(page.getByTestId('query-mouse')).toHaveCount(0)
  await input.fill('KEYB')
  await expect(page.getByTestId('query-keyboard')).toBeVisible()
  await input.press('Enter')
  await expect(page.getByTestId('query-keyboard')).toHaveAttribute('aria-pressed', 'true')
  await expect(count(page)).not.toHaveText('–')
  await input.fill('ドローン')
  await expect(page.getByTestId('no-such-query')).toBeVisible()
  await expect(page.locator('[data-testid^="query-"][data-group]')).toHaveCount(0)
})

test('switching language changes the word labels and keeps the selection', async ({ page }) => {
  await page.goto(`${DEMO}?sample=work-desk`)
  await expect(page.getByTestId('query-clock')).toHaveText('時計')
  await page.getByTestId('query-clock').click()
  await expect(count(page)).not.toHaveText('–')
  await page.getByRole('button', { name: 'en', exact: true }).click()
  await expect(page.getByTestId('query-clock')).toHaveText('clock')
  await expect(page.getByTestId('query-clock')).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByTestId('list-only-note')).toContainText('does not run a model')
  expect(await countNumber(page)).toBeGreaterThanOrEqual(1)
  await page.getByRole('button', { name: 'ja', exact: true }).click()
  await expect(page.getByTestId('query-clock')).toHaveText('時計')
})

test('tapping the photo or the map shows the words closest to that region', async ({ page }) => {
  await page.goto(DEMO)
  const base = new URL('./demos/find-anything/work-desk/', new URL('/vision-playground/', page.url()))
  const manifest = await (await page.request.get(new URL('manifest.json', base).href)).json()
  const { candidates } = (await (await page.request.get(new URL('candidates.json', base).href)).json()) as { candidates: Cand[] }
  const c = [...candidates].sort((a, b) => b.area - a.area)[Math.floor(candidates.length / 3)]!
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
  await expect(page.getByTestId('reverse')).toBeVisible()
  await expect(page.getByTestId('reverse').getByRole('listitem')).toHaveCount(3)
  await page.getByTestId('reverse').getByRole('button', { name: '選択を解除' }).click()
  await expect(page.getByTestId('reverse')).toHaveCount(0)

  // the map: some point lies near the centre of gravity of the cloud; scan a few positions
  const map = page.getByTestId('semantic-map')
  await map.scrollIntoViewIfNeeded()
  const mb = (await map.boundingBox())!
  for (const [fx, fy] of [[0.5, 0.5], [0.4, 0.5], [0.6, 0.5], [0.5, 0.4], [0.5, 0.6], [0.3, 0.5], [0.7, 0.5]] as const) {
    await page.mouse.click(mb.x + mb.width * fx, mb.y + mb.height * fy)
    if (await page.getByTestId('reverse').count()) break
  }
  await expect(page.getByTestId('reverse')).toBeVisible()
})

test('sample switching loads another image with its own words and survives reload', async ({ page }) => {
  await page.goto(DEMO)
  await page.getByTestId('sample-tool-wall').click()
  await expect(page).toHaveURL(/sample=tool-wall/)
  await expect(page.getByTestId('sample-tool-wall')).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByTestId('query-hammer')).toBeVisible()
  await expect(page.getByTestId('query-keyboard')).toHaveCount(0)
  await page.getByTestId('query-hammer').click()
  expect(await countNumber(page)).toBeGreaterThanOrEqual(1)
  await page.reload()
  await expect(page.getByTestId('sample-tool-wall')).toHaveAttribute('aria-checked', 'true')
  await expect(count(page)).toHaveText('–')
})

test('a failed asset request shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route('**/find-anything/work-desk/regions.f16', (route) => (fail ? route.abort() : route.continue()))
  await page.goto(`${DEMO}?sample=work-desk`)
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした')
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await expect(page.getByTestId('hint')).toBeVisible()
})

test('english strings and provenance are shown', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en`)
  await expect(page.getByText('Pick a word. The places in the photo that match it light up.')).toBeVisible()
  await page.getByText('Data & models').click()
  await expect(page.getByTestId('provenance')).toContainText('Actual model output')
  await expect(page.getByTestId('provenance')).toContainText('google/siglip2')
})

// Visual review of real results (not part of the normal run):
//   REVIEW=1 E2E_PORT=4186 make e2e ARGS="find-anything -g review --project=mobile-chromium --project=desktop-chromium"
test.describe('review screenshots', () => {
  test.skip(!process.env.REVIEW, 'set REVIEW=1')
  const SHOTS: Array<[sample: string, query: string, lang: 'ja' | 'en']> = [
    ['work-desk', 'clock', 'ja'],
    ['work-desk', 'bicycle', 'ja'],
    ['tool-wall', 'hammer', 'ja'],
    ['tool-wall', 'fire-extinguisher', 'en'],
    ['kitchen', 'refrigerator', 'ja'],
    ['office', 'monitor', 'ja'],
  ]
  for (const [sample, query, lang] of SHOTS)
    test(`review ${sample} ${query} ${lang}`, async ({ page }, info) => {
      await page.goto(`${DEMO}?sample=${sample}&lang=${lang}`)
      await page.getByTestId(`query-${query}`).click()
      await expect(count(page)).not.toHaveText('–')
      await page.waitForTimeout(300)
      const dir = `../outputs/find-anything/shots`
      await page.getByTestId('image-stage').screenshot({ path: `${dir}/${info.project.name}-${sample}-${query}-${lang}-stage.png` })
      await page.screenshot({ path: `${dir}/${info.project.name}-${sample}-${query}-${lang}-page.png`, fullPage: true })
      if (query === 'hammer') {
        await page.getByRole('radio', { name: 'ヒートマップ', exact: true }).click()
        await page.getByTestId('image-stage').screenshot({ path: `${dir}/${info.project.name}-${sample}-${query}-${lang}-heat.png` })
      }
    })
})
