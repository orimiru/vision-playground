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

/**
 * Count getUserMedia calls and keep the streams, so tests can see when a camera was opened
 * and closed. `person` replaces the camera with a canvas stream showing a person, so the
 * on-device model has someone to find without a fake device: the sample clip in Chromium,
 * and a still frame of it in WebKit (whose canvas streams come out black when fed a video).
 */
async function spyOnCamera(page: Page, behaviour: 'real' | 'deny' | 'person' = 'real') {
  const moving = page.context().browser()?.browserType().name() === 'chromium'
  await page.addInitScript(
    ({ mode, moving }) => {
      window.__gum = { calls: 0, streams: [] }
      if (typeof MediaDevices === 'undefined') return
      const original = MediaDevices.prototype.getUserMedia
      const asset = (name: string) => new URL(`/vision-playground/demos/motion-coach/overhead-press/${name}`, location.origin).href
      // defineProperty on the prototype: WebKit ignores a plain assignment on the instance.
      Object.defineProperty(MediaDevices.prototype, 'getUserMedia', {
        configurable: true,
        writable: true,
        value: async function (this: MediaDevices, constraints?: MediaStreamConstraints) {
          window.__gum.calls++
          if (mode === 'deny') throw new DOMException('Permission denied', 'NotAllowedError')
          let stream: MediaStream
          if (mode === 'person') {
            let source: HTMLVideoElement | HTMLImageElement
            if (moving) {
              const video = document.createElement('video')
              video.muted = true
              video.loop = true
              video.playsInline = true
              video.src = asset('clip.mp4')
              await video.play()
              source = video
            } else {
              const img = new Image()
              img.src = asset('poster.webp')
              await img.decode()
              source = img
            }
            const canvas = document.createElement('canvas')
            canvas.width = 540
            canvas.height = 720
            const ctx = canvas.getContext('2d')!
            let n = 0
            const draw = () => {
              ctx.drawImage(source, 0, 0, canvas.width, canvas.height)
              // a changing corner pixel, so a still image still produces new frames
              ctx.fillStyle = `rgb(${n++ % 255}, 0, 0)`
              ctx.fillRect(0, 0, 4, 4)
              requestAnimationFrame(draw)
            }
            draw()
            stream = canvas.captureStream(30)
          } else {
            stream = await original.call(this, constraints)
          }
          window.__gum.streams.push(stream)
          return stream
        },
      })
    },
    { mode: behaviour, moving },
  )
}

function trackExternalRequests(page: Page): string[] {
  const external: string[] = []
  page.on('request', (r) => {
    const u = new URL(r.url())
    if (u.protocol.startsWith('http') && !['127.0.0.1', 'localhost'].includes(u.hostname)) external.push(r.url())
  })
  return external
}

function trackHeavy(page: Page): string[] {
  const heavy: string[] = []
  page.on('request', (r) => {
    if (/\.(task|wasm)$|vision_wasm_internal|vision_bundle/.test(r.url())) heavy.push(r.url())
  })
  return heavy
}

const root = (page: Page) => page.getByTestId('mc-root')
const sample = (page: Page) => page.getByTestId('mc-sample')
const live = (page: Page) => page.getByTestId('mc-live')

/** Pixels the skeleton overlay has painted. */
const overlayPixels = (page: Page) =>
  page.getByTestId('mc-overlay').evaluate((c: HTMLCanvasElement) => {
    const d = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data
    let n = 0
    for (let i = 3; i < d.length; i += 4) if (d[i]! > 0) n++
    return n
  })

test.describe('sample analysis (precomputed, the default)', () => {
  test('opens with the analysis already there, truthfully labelled, without a model or the camera', async ({ page }) => {
    await spyOnCamera(page)
    const heavy = trackHeavy(page)
    const external = trackExternalRequests(page)
    await page.goto(DEMO)
    await expect(page.getByRole('heading', { level: 1, name: 'Motion Coach' })).toBeVisible()
    for (const mode of ['precomputed', 'interactive', 'on-device']) await expect(page.getByTestId(`mode-${mode}`)).toBeVisible()
    await expect(root(page)).toHaveAttribute('data-mode', 'sample')
    await expect(sample(page)).toBeVisible()
    await expect(page.getByTestId('mc-replay-label')).toHaveText('事前計算したAIの結果を再生中')
    await expect(page.getByTestId('mc-sample-note')).toContainText('事前に計算した結果')
    // the lunge clip holds two repetitions; numbers come from the precomputed keypoints
    await expect(sample(page)).toHaveAttribute('data-exercise', 'lunge')
    await expect(page.getByTestId('mc-total')).toHaveText('2')
    await expect(page.getByTestId('mc-rep-0')).toBeVisible()
    await expect(page.getByTestId('mc-rep-1')).toBeVisible()
    await expect(page.getByTestId('mc-rom')).toHaveText(/^\d{2,3}°$/)
    await expect(page.getByTestId('mc-cue')).toContainText('2回とも')
    // a skeleton is drawn even before any video frame has played
    await expect.poll(() => overlayPixels(page)).toBeGreaterThan(500)
    // the limitations section says this is not a medical tool
    await expect(page.getByText(/医療・健康上の診断/)).toBeVisible()
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
    expect(overflow).toBeLessThanOrEqual(1)
    await page.waitForTimeout(500)
    expect(await page.evaluate(() => window.__gum.calls)).toBe(0)
    expect(heavy).toEqual([])
    expect(external).toEqual([])
  })

  test('the clip plays, the playhead follows it and the counter counts up', async ({ page }) => {
    test.setTimeout(60_000)
    await page.goto(DEMO)
    await expect(sample(page)).toBeVisible()
    // Autoplay may be refused; the play button is the fallback and must work. Give autoplay
    // a moment first, so the tap does not land just as it starts (which would pause it).
    const autoplayed = await expect(sample(page)).toHaveAttribute('data-playing', '1', { timeout: 4000 }).then(
      () => true,
      () => false,
    )
    if (!autoplayed) await page.getByTestId('mc-play').click()
    await expect(sample(page)).toHaveAttribute('data-playing', '1')
    const first = Number(await sample(page).getAttribute('data-frame'))
    await expect.poll(async () => Number(await sample(page).getAttribute('data-frame')), { timeout: 15_000 }).not.toBe(first)
    await expect(page.getByTestId('mc-count')).toHaveText('2', { timeout: 30_000 })
    await expect(page.getByTestId('mc-current')).toHaveText(/^\d{2,3}°$/)
    await page.getByTestId('mc-play').click()
    await expect(sample(page)).toHaveAttribute('data-playing', '0')
    // slow motion is a tap away
    await page.getByTestId('mc-speed-0.25').click()
    await expect(page.getByTestId('mc-speed-0.25')).toHaveAttribute('aria-checked', 'true')
    expect(await page.getByTestId('mc-video').evaluate((v: HTMLVideoElement) => v.playbackRate)).toBe(0.25)
  })

  test('moving the target line changes the verdicts at once; tapping a repetition jumps to it', async ({ page }) => {
    await page.goto(DEMO)
    await expect(page.getByTestId('mc-rep-0')).toHaveAttribute('data-ok', '1')
    await expect(page.getByTestId('mc-rep-1')).toHaveAttribute('data-ok', '1')
    const slider = sample(page).locator('input[type=range]')
    await slider.fill('40')
    await expect(page.getByTestId('mc-rep-0')).toHaveAttribute('data-ok', '0')
    await expect(page.getByTestId('mc-rep-1')).toHaveAttribute('data-ok', '0')
    await expect(page.getByTestId('mc-cue')).toContainText('届いていません')
    await slider.fill('90')
    await expect(page.getByTestId('mc-rep-1')).toHaveAttribute('data-ok', '1')

    await page.getByTestId('mc-rep-1').click()
    await expect(sample(page)).toHaveAttribute('data-playing', '0')
    // the second lunge bottoms out in the last third of the 282-frame clip
    await expect.poll(async () => Number(await sample(page).getAttribute('data-frame')), { timeout: 15_000 }).toBeGreaterThan(170)
    expect(Number(await sample(page).getAttribute('data-frame'))).toBeLessThan(260)
    await expect(page.getByTestId('mc-count')).toHaveText('1')
    // dragging the timeline seeks too
    await page.getByTestId('mc-timeline').click({ position: { x: 34, y: 60 } })
    await expect.poll(async () => Number(await sample(page).getAttribute('data-frame')), { timeout: 15_000 }).toBeLessThan(20)
  })

  test('each sample has its own measures', async ({ page }) => {
    await page.goto(DEMO)
    await page.getByTestId('sample-lift').click()
    await expect(sample(page)).toHaveAttribute('data-exercise', 'lift')
    await expect(page.getByTestId('mc-total')).toHaveText('1')
    await expect(page.getByTestId('mc-posture')).toBeVisible()
    await expect(page.getByTestId('mc-extra')).toHaveText(/^\d{1,3}%$/)
    const before = await page.getByTestId('mc-extra').textContent()
    await sample(page).locator('input[type=range]').fill('20')
    await expect(page.getByTestId('mc-extra')).not.toHaveText(before!)
    await expect(page.getByText(/安全性や健康状態の判定ではありません/)).toBeVisible()

    await page.getByTestId('sample-overhead-press').click()
    await expect(sample(page)).toHaveAttribute('data-exercise', 'press')
    await expect(page.getByTestId('mc-total')).toHaveText('1')
    await expect(page.getByTestId('mc-extra')).toHaveText(/^\d{1,2}°$/)
    await expect.poll(() => overlayPixels(page)).toBeGreaterThan(500)
  })

  test('strings are localized', async ({ page }) => {
    await page.goto(`${DEMO}?lang=en`)
    await expect(page.getByTestId('mc-replay-label')).toHaveText('Replaying precomputed AI results')
    await expect(page.getByTestId('mc-cue')).toContainText('In all 2 repetitions')
    await expect(page.getByTestId('mc-mode-camera')).toContainText('On-device AI')
  })

  test('a clip that cannot be played still leaves the analysis on a still image', async ({ page }) => {
    await page.route('**/motion-coach/*/clip.mp4', (route) => route.fulfill({ status: 404, body: 'not found' }))
    await page.goto(DEMO)
    await expect(page.getByTestId('mc-video-failed')).toBeVisible({ timeout: 15_000 })
    await expect(page.getByTestId('mc-total')).toHaveText('2')
    await expect.poll(() => overlayPixels(page)).toBeGreaterThan(500)
    await expect(page.getByTestId('mc-play')).toBeDisabled()
  })

  test('a missing pose file shows the error state with retry', async ({ page }) => {
    let fail = true
    await page.route('**/motion-coach/*/pose.bin', (route) => (fail ? route.fulfill({ status: 404, body: 'not found' }) : route.continue()))
    await page.goto(DEMO)
    await expect(page.getByRole('alert')).toBeVisible()
    fail = false
    await page.getByRole('button', { name: '再試行' }).click()
    await expect(page.getByTestId('mc-total')).toHaveText('2')
  })
})

test.describe('live camera (on-device AI, optional)', () => {
  test('choosing the camera mode is not consent: nothing is requested or downloaded before the tap', async ({ page }) => {
    await spyOnCamera(page)
    const heavy = trackHeavy(page)
    await page.goto(DEMO)
    await page.getByTestId('mc-mode-camera').click()
    await expect(live(page)).toHaveAttribute('data-run', 'idle')
    await expect(page.getByTestId('mc-privacy')).toContainText('このボタンを押したときだけ')
    await page.getByTestId('mc-mirror').click()
    await page.getByTestId('mc-switch-camera').click()
    await page.waitForTimeout(500)
    expect(await page.evaluate(() => window.__gum.calls)).toBe(0)
    expect(heavy).toEqual([])
  })

  test('a denied camera permission shows a clear error and a way back to the sample analysis', async ({ page }) => {
    await spyOnCamera(page, 'deny')
    const heavy = trackHeavy(page)
    await page.goto(DEMO)
    await page.getByTestId('mc-mode-camera').click()
    await page.getByTestId('mc-start').click()
    const error = page.getByTestId('mc-error')
    await expect(error).toHaveAttribute('data-kind', 'denied')
    await expect(error).toContainText('カメラの使用が許可されませんでした')
    expect(await page.evaluate(() => window.__gum.calls)).toBe(1)
    expect(heavy).toEqual([]) // no point downloading a model for a camera we cannot use
    await expect(page.getByTestId('mc-diag')).toContainText('Permission denied')
    await page.getByTestId('mc-fallback-sample').click()
    await expect(root(page)).toHaveAttribute('data-mode', 'sample')
    await expect(page.getByTestId('mc-total')).toHaveText('2')
  })

  test('error messages are localized', async ({ page }) => {
    await spyOnCamera(page, 'deny')
    await page.goto(`${DEMO}?lang=en`)
    await page.getByTestId('mc-mode-camera').click()
    await page.getByTestId('mc-start').click()
    await expect(page.getByTestId('mc-error')).toContainText('Camera access was not allowed')
    await expect(page.getByTestId('mc-fallback-sample')).toHaveText('Back to the sample analysis')
  })

  test('a missing model file is reported as such, with the reason in the status line', async ({ page }) => {
    test.setTimeout(60_000)
    await spyOnCamera(page, 'person')
    await page.route('**/models/*.task', (route) => route.fulfill({ status: 404, body: 'not found' }))
    await page.goto(DEMO)
    await page.getByTestId('mc-mode-camera').click()
    await page.getByTestId('mc-start').click()
    const error = page.getByTestId('mc-error')
    await expect(error).toHaveAttribute('data-kind', 'model', { timeout: 30_000 })
    await expect(error).toContainText('AIを読み込めませんでした')
    await expect(page.getByTestId('mc-diag')).toContainText('http 404')
    await expect(page.getByTestId('mc-retry')).toBeVisible()
    // the camera was released when the start failed
    expect(await page.evaluate(() => window.__gum.streams.flatMap((s) => s.getTracks()).filter((t) => t.readyState === 'live').length)).toBe(0)
    await page.getByTestId('mc-fallback-sample').click()
    await expect(sample(page)).toBeVisible()
  })

  test('a stalled download times out with its own message instead of hanging', async ({ page }) => {
    test.setTimeout(90_000)
    await spyOnCamera(page, 'person')
    await page.route('**/wasm/*.wasm', () => undefined) // never answered
    await page.goto(DEMO)
    await page.getByTestId('mc-mode-camera').click()
    await page.getByTestId('mc-start').click()
    await expect(page.getByTestId('mc-loading')).toHaveAttribute('data-stage', 'download', { timeout: 15_000 })
    await expect(page.getByTestId('mc-progress')).toBeVisible()
    const error = page.getByTestId('mc-error')
    await expect(error).toHaveAttribute('data-kind', 'timeout', { timeout: 40_000 })
    await expect(error).toContainText('時間がかかっています')
    await expect(page.getByTestId('mc-diag')).toContainText('no data for 20 s')
  })

  test('with a person in view: downloads with progress, runs in the browser, finds the pose; nothing leaves the site', async ({ page, browserName }) => {
    test.setTimeout(120_000)
    const external = trackExternalRequests(page)
    await spyOnCamera(page, 'person')
    // slow the big file a little so the progress display is observable
    await page.route('**/wasm/*.wasm', async (route) => {
      await new Promise((r) => setTimeout(r, 1200))
      await route.continue()
    })
    await page.goto(DEMO)
    await page.getByTestId('mc-mode-camera').click()
    await page.getByTestId('mc-start').click()
    await expect(page.getByTestId('mc-progress')).toHaveText(/\d+\.\d \/ 18\.7 MB/, { timeout: 20_000 })
    await expect(live(page)).toHaveAttribute('data-run', 'running', { timeout: 60_000 })
    await expect(live(page)).toHaveAttribute('data-delegate', /GPU|CPU/)
    await expect(live(page)).toHaveAttribute('data-pose', '1', { timeout: 45_000 })
    await expect(page.getByTestId('mc-fps')).toBeVisible()
    await expect(page.getByTestId('mc-angles')).toContainText(/\d{2,3}°/)
    await expect(page.getByTestId('mc-diag')).toContainText(/処理方式: (GPU|CPU)/)
    await expect(page.getByTestId('mc-diag')).toContainText(/推論: \d+ ms/)
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
    expect(overflow).toBeLessThanOrEqual(1)
    // Counting needs movement: only Chromium's stand-in camera plays the clip.
    if (browserName === 'chromium') await expect(page.getByTestId('mc-reps-arm')).toHaveText(/^[1-9]/, { timeout: 40_000 })

    // Leaving closes the model (after a short grace period), which is when the library
    // would try to post its usage metrics.
    await page.getByRole('link', { name: /Playground に戻る/ }).click()
    await expect(page.getByRole('heading', { level: 1, name: 'Playground' })).toBeVisible({ timeout: 15_000 })
    expect(await page.evaluate(() => window.__gum.streams.flatMap((s) => s.getTracks()).filter((t) => t.readyState === 'live').length)).toBe(0)
    await page.waitForTimeout(5500)
    expect(external).toEqual([])
  })

  test('“Run on CPU” restarts the model on the CPU path', async ({ page }) => {
    test.setTimeout(120_000)
    await spyOnCamera(page, 'person')
    await page.goto(DEMO)
    await page.getByTestId('mc-mode-camera').click()
    await page.getByTestId('mc-start').click()
    await expect(live(page)).toHaveAttribute('data-run', 'running', { timeout: 60_000 })
    await page.getByTestId('mc-use-cpu').click()
    await expect(live(page)).toHaveAttribute('data-delegate', 'CPU', { timeout: 60_000 })
    await expect(live(page)).toHaveAttribute('data-run', 'running')
    await expect(live(page)).toHaveAttribute('data-pose', '1', { timeout: 45_000 })
    await expect(page.getByTestId('mc-diag')).toContainText('switched to CPU by the visitor')
    await expect(page.getByTestId('mc-use-cpu')).toHaveCount(0)
  })

  test.describe('Chromium fake device', () => {
    test.skip(({ browserName }) => browserName !== 'chromium', 'fake camera flags are Chromium-only')

    const liveTracks = (page: Page) => page.evaluate(() => window.__gum.streams.flatMap((s) => s.getTracks()).filter((t) => t.readyState === 'live').length)

    test('starts only on tap, runs inference, and stops the tracks when switching mode', async ({ page }) => {
      test.setTimeout(90_000)
      await spyOnCamera(page)
      await page.goto(DEMO)
      await page.getByTestId('mc-mode-camera').click()
      expect(await page.evaluate(() => window.__gum.calls)).toBe(0)
      await page.getByTestId('mc-start').click()
      await expect(live(page)).toHaveAttribute('data-run', 'running', { timeout: 45_000 })
      expect(await page.evaluate(() => window.__gum.calls)).toBe(1)
      expect(await liveTracks(page)).toBe(1)
      // the fake device shows a test pattern, not a person: inference runs, no pose is reported
      await expect(page.getByTestId('mc-fps')).toHaveText(/^[1-9]\d* fps/, { timeout: 20_000 })
      await expect(live(page)).toHaveAttribute('data-pose', '0')
      await expect(page.getByText('人が見つかりません')).toBeVisible()

      // mirror is display-only and on by default for the front camera
      await expect(page.getByTestId('mc-mirror')).toHaveAttribute('aria-pressed', 'true')
      await page.getByTestId('mc-mirror').click()
      await expect(page.getByTestId('mc-mirror')).toHaveAttribute('aria-pressed', 'false')

      // switching camera re-opens the stream and closes the previous one
      await page.getByTestId('mc-switch-camera').click()
      await expect(page.getByTestId('mc-switch-camera')).toHaveAttribute('data-facing', 'environment')
      await expect(live(page)).toHaveAttribute('data-run', 'running', { timeout: 30_000 })
      expect(await page.evaluate(() => window.__gum.calls)).toBe(2)
      expect(await liveTracks(page)).toBe(1)

      // going back to the sample analysis releases the camera
      await page.getByTestId('mc-mode-sample').click()
      await expect(sample(page)).toBeVisible()
      expect(await liveTracks(page)).toBe(0)
    })

    test('stop button and a hidden tab both release the camera', async ({ page }) => {
      test.setTimeout(90_000)
      await spyOnCamera(page)
      await page.goto(DEMO)
      await page.getByTestId('mc-mode-camera').click()
      await page.getByTestId('mc-start').click()
      await expect(live(page)).toHaveAttribute('data-run', 'running', { timeout: 45_000 })
      await page.getByTestId('mc-stop').click()
      await expect(live(page)).toHaveAttribute('data-run', 'idle')
      expect(await liveTracks(page)).toBe(0)

      await page.getByTestId('mc-start').click()
      await expect(live(page)).toHaveAttribute('data-run', 'running', { timeout: 45_000 })
      expect(await liveTracks(page)).toBe(1)
      await page.evaluate(() => {
        Object.defineProperty(document, 'visibilityState', { value: 'hidden', configurable: true })
        document.dispatchEvent(new Event('visibilitychange'))
      })
      await expect(live(page)).toHaveAttribute('data-run', 'idle')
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
})
