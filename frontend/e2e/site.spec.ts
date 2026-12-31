import { expect, test } from '@playwright/test'

test('home shows brand, taglines and the playground', async ({ page }) => {
  await page.goto('./')
  await expect(page.getByRole('heading', { level: 1, name: 'Orimiru' })).toBeVisible()
  await expect(page.getByText('Weaving perspectives into clarity.')).toBeVisible()
  await expect(page.getByText('視点を織り重ね、世界を鮮明に。')).toBeVisible()
  // the hero figure is decorative: visible, hidden from assistive technology, no caption
  await expect(page.getByTestId('hero-figure')).toBeVisible()
  await expect(page.getByTestId('hero-figure')).toHaveAttribute('aria-hidden', 'true')
  await expect(page.getByText(/概念アニメーション|Concept animation/)).toHaveCount(0)
  expect(await page.locator('[data-testid^="demo-card-"]').count()).toBeGreaterThan(0)
})

test('language switch persists across reload', async ({ page }) => {
  await page.goto('./')
  await page.getByRole('button', { name: 'en', exact: true }).click()
  await expect(page.getByTestId('cta-playground')).toContainText('Try the demos')
  await expect(page.locator('html')).toHaveAttribute('lang', 'en')
  await page.reload()
  await expect(page.getByTestId('cta-playground')).toContainText('Try the demos')
  await page.getByRole('button', { name: 'ja', exact: true }).click()
  await expect(page.getByTestId('cta-playground')).toContainText('デモを試す')
})

test('navigation reaches every top-level page', async ({ page, isMobile }) => {
  await page.goto('./')
  for (const [name, heading] of [['Playground', 'Playground'], ['Projects', 'Projects'], ['About', 'About'], ['Contact', 'Contact']] as const) {
    if (isMobile) await page.getByRole('button', { name: 'メニュー' }).click()
    await page.getByRole('navigation').getByRole('link', { name, exact: true }).click()
    await expect(page.getByRole('heading', { level: 1, name: heading })).toBeVisible()
  }
})

test('deep link and reload work under the Pages subpath', async ({ page }) => {
  await page.goto('./about')
  await expect(page.getByRole('heading', { level: 1, name: 'About' })).toBeVisible()
  await page.reload()
  await expect(page.getByRole('heading', { level: 1, name: 'About' })).toBeVisible()
})

test('deep links answer 200, not the 404 fallback', async ({ page }) => {
  for (const [path, heading] of [
    ['./about', 'About'],
    ['./playground', 'Playground'],
    ['./playground/', 'Playground'],
    ['./playground/count-anything', 'Count Anything'],
    ['./playground/count-anything?sample=vegetable-stand', 'Count Anything'],
  ] as const) {
    const response = await page.goto(path)
    expect(response?.status(), path).toBe(200)
    await expect(page.getByRole('heading', { level: 1, name: heading })).toBeVisible()
  }
  await expect(page.getByTestId('sample-vegetable-stand')).toHaveAttribute('aria-checked', 'true')
  expect((await page.goto('./no-such-page'))?.status()).toBe(404)
})

test('unknown URLs and unknown demos show the not-found page', async ({ page }) => {
  await page.goto('./no-such-page')
  await expect(page.getByTestId('not-found')).toBeVisible()
  await page.goto('./playground/no-such-demo')
  await expect(page.getByTestId('not-found')).toBeVisible()
  await page.getByRole('link', { name: 'ホームへ戻る' }).click()
  await expect(page.getByRole('heading', { level: 1, name: 'Orimiru' })).toBeVisible()
})

test('a demo held back from the site has no card, no page and no files', async ({ page }) => {
  await page.goto('./playground')
  await expect(page.locator('a[href$="/playground/count-anything"]').first()).toBeVisible()
  await expect(page.locator('a[href*="video-manual"]')).toHaveCount(0)
  await page.goto('./playground/video-manual')
  await expect(page.getByTestId('not-found')).toBeVisible()
  const samples = await page.request.get(new URL('./demos/video-manual/samples.json', new URL('/vision-playground/', page.url())).href)
  expect(samples.status()).toBe(404)
})

test('contact and About point to the developer, and never name an employer', async ({ page }) => {
  await page.goto('./contact')
  await expect(page.getByTestId('no-contact')).toHaveCount(0)
  await expect(page.locator('a[href^="mailto:kento.kawai.work@gmail.com"]').first()).toBeVisible()
  await expect(page.locator('a[href="https://kenty-k.github.io/"]')).toBeVisible()
  await page.goto('./about')
  await expect(page.getByTestId('developer')).toContainText('Kento Kawai')
  await expect(page.getByTestId('developer').getByRole('link')).toHaveAttribute('href', 'https://kenty-k.github.io/')
  expect(await page.evaluate(() => document.body.innerText)).not.toMatch(/toyota|トヨタ/i)
})

test('the page makes no third-party requests', async ({ page }) => {
  const external: string[] = []
  page.on('request', (r) => {
    const u = new URL(r.url())
    if (!['127.0.0.1', 'localhost'].includes(u.hostname) && u.protocol.startsWith('http')) external.push(r.url())
  })
  await page.goto('./')
  await page.goto('./playground')
  expect(external).toEqual([])
})

test('no horizontal overflow', async ({ page }) => {
  for (const path of ['./', './playground', './about']) {
    await page.goto(path)
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
    expect(overflow, path).toBeLessThanOrEqual(1)
  }
})
