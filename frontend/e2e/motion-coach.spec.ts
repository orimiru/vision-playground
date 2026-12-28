import { expect, test as base, type Page } from '@playwright/test'

// Chromium gets a fake camera (a moving test pattern, no permission prompt). Playwright only
// accepts launch options per file, so they are added here on top of the project's own
// (WebKit keeps its launcher from playwright.config.ts untouched).
const test = base.extend<object, object>({
  launchOptions: [
    async ({ launchOptions, browserName }, use) => {
      await use(browserName === 'chromium' ? { ...launchOptions, args: [...(launchOptions.args ?? []), '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] } : launchOptions)
    },
    { scope: 'worker' },
  ],
})

const DEMO = './playground/motion-coach'

declare global {
  interface Window {
    __gum: { calls: number; streams: MediaStream[] }
  }
}

/** Count getUserMedia calls and keep the streams, so tests can see when a camera was opened and closed. */
async function spyOnCamera(page: Page, behaviour: 'real' | 'deny' = 'real') {
  await page.addInitScript((mode) => {
    window.__gum = { calls: 0, streams: [] }
    if (typeof MediaDevices === 'undefined') return
    const original = MediaDevices.prototype.getUserMedia
    // defineProperty on the prototype: WebKit ignores a plain assignment on the instance.
    Object.defineProperty(MediaDevices.prototype, 'getUserMedia', {
      configurable: true,
      writable: true,
      value: async function (this: MediaDevices, constraints?: MediaStreamConstraints) {
        window.__gum.calls++
        if (mode === 'deny') throw new DOMException('Permission denied', 'NotAllowedError')
        const stream = await original.call(this, constraints)
        window.__gum.streams.push(stream)
        return stream
      },
    })
  }, behaviour)
}

function trackExternalRequests(page: Page): string[] {
  const external: string[] = []
  page.on('request', (r) => {
    const u = new URL(r.url())
    if (u.protocol.startsWith('http') && !['127.0.0.1', 'localhost'].includes(u.hostname)) external.push(r.url())
  })
  return external
}

const root = (page: Page) => page.getByTestId('mc-root')

test('loads with the on-device label, a start button and a privacy note', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Motion Coach' })).toBeVisible()
  await expect(page.getByTestId('mode-on-device')).toBeVisible()
  await expect(page.getByTestId('mc-start')).toBeVisible()
  await expect(page.getByTestId('mc-privacy')).toBeVisible()
  await expect(root(page)).toHaveAttribute('data-run', 'idle')
  // the limitations section says this is not a medical tool
  await expect(page.getByText(/医療・健康上の診断/)).toBeVisible()
})

test('the camera is not requested, and no model is downloaded, before the visitor taps start', async ({ page }) => {
  await spyOnCamera(page)
  const heavy: string[] = []
  page.on('request', (r) => {
    if (/\.(task|wasm)$|vision_wasm_internal|vision_bundle/.test(r.url())) heavy.push(r.url())
  })
  await page.goto(DEMO)
  await expect(page.getByTestId('mc-start')).toBeVisible()
  // Choosing the camera input is still not consent to open it.
  await page.getByTestId('mc-mode-camera').click()
  await expect(page.getByTestId('mc-privacy')).toContainText('このボタンを押したときだけ')
  await expect(page.getByTestId('mc-switch-camera')).toBeVisible()
  await page.getByTestId('mc-mirror').click()
  await page.waitForTimeout(500)
  expect(await page.evaluate(() => window.__gum.calls)).toBe(0)
  expect(heavy).toEqual([])
})

test('a denied camera permission shows a clear error and falls back to the sample video', async ({ page }) => {
  test.setTimeout(60_000)
  await spyOnCamera(page, 'deny')
  await page.goto(DEMO)
  await page.getByTestId('mc-mode-camera').click()
  await page.getByTestId('mc-start').click()
  const error = page.getByTestId('mc-error')
  await expect(error).toBeVisible()
  await expect(error).toHaveAttribute('data-kind', 'denied')
  await expect(error).toContainText('カメラの使用が許可されませんでした')
  expect(await page.evaluate(() => window.__gum.calls)).toBe(1)

  await page.getByTestId('mc-fallback-sample').click()
  await expect(root(page)).toHaveAttribute('data-mode', 'sample')
  await expect(root(page)).toHaveAttribute('data-run', 'running', { timeout: 30_000 })
  await expect(error).toHaveCount(0)
})

test('error messages are localized', async ({ page }) => {
  await spyOnCamera(page, 'deny')
  await page.goto(`${DEMO}?lang=en`)
  await page.getByTestId('mc-mode-camera').click()
  await page.getByTestId('mc-start').click()
  await expect(page.getByTestId('mc-error')).toContainText('Camera access was not allowed')
  await expect(page.getByTestId('mc-fallback-sample')).toHaveText('Try the sample video')
})

test('a missing model file shows the model error with retry and a plain-video fallback', async ({ page }) => {
  test.setTimeout(60_000)
  await page.route('**/models/*.task', (route) => route.fulfill({ status: 404, body: 'not found' }))
  await page.goto(DEMO)
  await page.getByTestId('mc-start').click()
  const error = page.getByTestId('mc-error')
  await expect(error).toHaveAttribute('data-kind', 'model', { timeout: 20_000 })
  await expect(page.getByTestId('mc-retry')).toBeVisible()
  await page.getByTestId('mc-fallback-sample').click()
  await expect(root(page)).toHaveAttribute('data-run', 'running', { timeout: 20_000 })
  await expect(page.getByText('姿勢推定は動いていません')).toBeVisible()
})

test('sample video: the pose model loads in the browser and finds the person; nothing leaves the site', async ({ page, browserName }) => {
  test.setTimeout(90_000)
  const external = trackExternalRequests(page)
  await page.goto(DEMO)
  await page.getByTestId('mc-start').click()
  await expect(root(page)).toHaveAttribute('data-run', 'running', { timeout: 45_000 })
  await expect(root(page)).toHaveAttribute('data-pose', '1', { timeout: 30_000 })
  await expect(page.getByTestId('mc-fps')).toBeVisible()
  // real angles from a real person: the standing/squatting knee is somewhere in 40–180°
  await expect(page.getByTestId('mc-angles')).toContainText(/\d{2,3}°/)
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  // Software-rendered WebKit on CI runs at ~2 fps, too slow to assert on counting.
  if (browserName === 'chromium') await expect(page.getByTestId('mc-reps-squat')).toHaveText(/^[1-9]/, { timeout: 40_000 })

  // Switching sample keeps going without another tap and resets the counters.
  await page.getByTestId('sample-overhead-press').click()
  await expect(root(page)).toHaveAttribute('data-run', 'running', { timeout: 30_000 })
  await expect(page.getByTestId('mc-reps-squat')).toHaveText('0')

  // Leaving closes the model (after a short grace period), which is when the library
  // would try to post its usage metrics.
  await page.getByRole('link', { name: /Playground に戻る/ }).click()
  await expect(page.getByRole('heading', { level: 1, name: 'Playground' })).toBeVisible({ timeout: 15_000 })
  await page.waitForTimeout(5500)
  expect(external).toEqual([])
})

test.describe('live camera (Chromium fake device)', () => {
  test.skip(({ browserName }) => browserName !== 'chromium', 'fake camera flags are Chromium-only')

  const liveTracks = (page: Page) => page.evaluate(() => window.__gum.streams.flatMap((s) => s.getTracks()).filter((t) => t.readyState === 'live').length)

  test('starts only on tap, runs inference, and stops the tracks when leaving the page', async ({ page }) => {
    test.setTimeout(90_000)
    const external = trackExternalRequests(page)
    await spyOnCamera(page)
    await page.goto(DEMO)
    await page.getByTestId('mc-mode-camera').click()
    expect(await page.evaluate(() => window.__gum.calls)).toBe(0)
    await page.getByTestId('mc-start').click()
    await expect(root(page)).toHaveAttribute('data-run', 'running', { timeout: 45_000 })
    expect(await page.evaluate(() => window.__gum.calls)).toBe(1)
    expect(await liveTracks(page)).toBe(1)
    // the fake device shows a test pattern, not a person: inference runs, no pose is reported
    await expect(page.getByTestId('mc-fps')).toHaveText(/^[1-9]\d* fps/, { timeout: 20_000 })
    await expect(root(page)).toHaveAttribute('data-pose', '0')
    await expect(page.getByText('人が見つかりません')).toBeVisible()

    // mirror is display-only and on by default for the front camera
    await expect(page.getByTestId('mc-mirror')).toHaveAttribute('aria-pressed', 'true')
    await page.getByTestId('mc-mirror').click()
    await expect(page.getByTestId('mc-mirror')).toHaveAttribute('aria-pressed', 'false')

    // switching camera re-opens the stream and closes the previous one
    await page.getByTestId('mc-switch-camera').click()
    await expect(page.getByTestId('mc-switch-camera')).toHaveAttribute('data-facing', 'environment')
    await expect(root(page)).toHaveAttribute('data-run', 'running', { timeout: 30_000 })
    expect(await page.evaluate(() => window.__gum.calls)).toBe(2)
    expect(await liveTracks(page)).toBe(1)

    await page.getByRole('link', { name: /Playground に戻る/ }).click()
    await expect(page.getByRole('heading', { level: 1, name: 'Playground' })).toBeVisible({ timeout: 15_000 })
    expect(await liveTracks(page)).toBe(0)
    expect(external).toEqual([])
  })

  test('stop button and a hidden tab both release the camera', async ({ page }) => {
    test.setTimeout(90_000)
    await spyOnCamera(page)
    await page.goto(DEMO)
    await page.getByTestId('mc-mode-camera').click()
    await page.getByTestId('mc-start').click()
    await expect(root(page)).toHaveAttribute('data-run', 'running', { timeout: 45_000 })
    await page.getByTestId('mc-stop').click()
    await expect(root(page)).toHaveAttribute('data-run', 'idle')
    expect(await liveTracks(page)).toBe(0)

    await page.getByTestId('mc-start').click()
    await expect(root(page)).toHaveAttribute('data-run', 'running', { timeout: 45_000 })
    expect(await liveTracks(page)).toBe(1)
    await page.evaluate(() => {
      Object.defineProperty(document, 'visibilityState', { value: 'hidden', configurable: true })
      document.dispatchEvent(new Event('visibilitychange'))
    })
    await expect(root(page)).toHaveAttribute('data-run', 'idle')
    expect(await liveTracks(page)).toBe(0)
    await expect(page.getByText('画面を離れたため停止しました')).toBeVisible()
    // it does not restart by itself when the tab comes back
    await page.evaluate(() => {
      Object.defineProperty(document, 'visibilityState', { value: 'visible', configurable: true })
      document.dispatchEvent(new Event('visibilitychange'))
    })
    await page.waitForTimeout(500)
    expect(await page.evaluate(() => window.__gum.calls)).toBe(2)
  })
})
