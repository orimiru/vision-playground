import { expect, test } from '@playwright/test'

// Screenshots for looking at the demo (not assertions):
// REVIEW=1 E2E_PORT=4183 make e2e ARGS="review-motion --project=mobile-webkit --project=desktop-chromium"
test.skip(!process.env.REVIEW, 'set REVIEW=1')

const OUT = '../outputs/motion-coach'

for (const id of ['lunge', 'lift', 'overhead-press']) {
  test(`review sample analysis: ${id}`, async ({ page }, info) => {
    test.setTimeout(60_000)
    await page.goto(`./playground/motion-coach?sample=${id}`)
    if (id !== 'lunge') await page.getByTestId(`sample-${id}`).click()
    const sample = page.getByTestId('mc-sample')
    await expect(sample).toBeVisible()
    await page.screenshot({ path: `${OUT}/review-${info.project.name}-${id}-first-view.png` })
    await page.getByTestId('mc-rep-0').click()
    await page.waitForTimeout(1500)
    await page.getByTestId('mc-root').screenshot({ path: `${OUT}/review-${info.project.name}-${id}-demo.png` })
    await page.screenshot({ path: `${OUT}/review-${info.project.name}-${id}-page.png`, fullPage: true })
  })
}

test('review live camera with the sample clip standing in for the camera', async ({ page, browserName }, info) => {
  test.setTimeout(120_000)
  await page.addInitScript((moving) => {
    const asset = (name: string) => new URL(`/vision-playground/demos/motion-coach/overhead-press/${name}`, location.origin).href
    Object.defineProperty(MediaDevices.prototype, 'getUserMedia', {
      configurable: true,
      writable: true,
      value: async () => {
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
          // WebKit's canvas streams come out black when fed a video: use a still frame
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
          ctx.fillStyle = `rgb(${n++ % 255}, 0, 0)`
          ctx.fillRect(0, 0, 4, 4)
          requestAnimationFrame(draw)
        }
        draw()
        return canvas.captureStream(30)
      },
    })
  }, browserName === 'chromium')
  await page.goto('./playground/motion-coach')
  await page.getByTestId('mc-mode-camera').click()
  await page.getByTestId('mc-root').screenshot({ path: `${OUT}/review-${info.project.name}-camera-idle.png` })
  await page.getByTestId('mc-start').click()
  const live = page.getByTestId('mc-live')
  await expect(live).toHaveAttribute('data-run', 'running', { timeout: 60_000 })
  await page.waitForTimeout(8000)
  console.log(`motion-coach ${info.project.name}: pose=${await live.getAttribute('data-pose')} diag=${await page.getByTestId('mc-diag').textContent()}`)
  await page.getByTestId('mc-root').screenshot({ path: `${OUT}/review-${info.project.name}-camera-running.png` })
})
