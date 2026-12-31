import { readFileSync } from 'node:fs'
import { expect, test, type Locator, type Page } from '@playwright/test'

const DEMO = './playground/product-studio'

const canvasOf = (page: Page) => page.getByTestId('studio-canvas')

async function ready(page: Page): Promise<Locator> {
  const canvas = canvasOf(page)
  await expect(canvas).toHaveAttribute('data-rendered', /\d+/)
  return canvas
}

/** Run `action`, then wait until the canvas has been drawn again. */
async function afterRender(page: Page, action: () => Promise<unknown>) {
  const canvas = canvasOf(page)
  const before = Number(await canvas.getAttribute('data-rendered'))
  await action()
  await expect.poll(async () => Number(await canvas.getAttribute('data-rendered'))).toBeGreaterThan(before)
}

/** RGBA of the canvas pixel at the given fraction of its width / height. */
function pixel(page: Page, fx: number, fy: number): Promise<number[]> {
  return canvasOf(page).evaluate(
    (c, [x, y]) => {
      const cv = c as HTMLCanvasElement
      const d = cv.getContext('2d')!.getImageData(Math.round(x! * (cv.width - 1)), Math.round(y! * (cv.height - 1)), 1, 1).data
      return [d[0]!, d[1]!, d[2]!, d[3]!]
    },
    [fx, fy],
  )
}

/** Coarse fingerprint of the whole canvas: sums of R, G, B over a grid. */
function fingerprint(page: Page): Promise<string> {
  return canvasOf(page).evaluate((c) => {
    const cv = c as HTMLCanvasElement
    const d = cv.getContext('2d')!.getImageData(0, 0, cv.width, cv.height).data
    const sums = [0, 0, 0]
    for (let i = 0; i < d.length; i += 4 * 7) for (let k = 0; k < 3; k++) sums[k]! += d[i + k]!
    return sums.join(',')
  })
}

const attr = async (page: Page, name: string) => Number(await canvasOf(page).getAttribute(name))

async function setSlider(page: Page, label: string, value: string) {
  await afterRender(page, () => page.getByLabel(label, { exact: true }).fill(value))
}

/** Size from a PNG's IHDR chunk. */
function pngSize(buf: Buffer) {
  expect(buf.subarray(0, 8).toString('hex')).toBe('89504e470d0a1a0a')
  expect(buf.subarray(12, 16).toString('latin1')).toBe('IHDR')
  return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) }
}

test('loads with honest labels and a composed image', async ({ page }) => {
  await page.goto(DEMO)
  await expect(page.getByRole('heading', { level: 1, name: 'Product Studio' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  const canvas = await ready(page)
  await expect(page.getByTestId('hint')).toBeVisible()
  await expect(page.getByTestId('bg-studio')).toHaveAttribute('aria-checked', 'true')
  // studio backdrop in the corner (light grey, opaque); something else where the product is
  const corner = await pixel(page, 0.03, 0.03)
  expect(corner[3]).toBe(255)
  expect(Math.min(corner[0]!, corner[1]!, corner[2]!)).toBeGreaterThan(150)
  // the canvas owns touch gestures, and it leaves room to scroll the page around it
  expect(await canvas.evaluate((c) => getComputedStyle(c).touchAction)).toBe('none')
  const box = (await canvas.boundingBox())!
  const vh = page.viewportSize()!.height
  expect(box.height).toBeLessThanOrEqual(vh * 0.62 + 1)
  expect(await page.evaluate(() => document.documentElement.scrollHeight > window.innerHeight)).toBe(true)
})

test('switching the background changes the canvas pixels', async ({ page }) => {
  await page.goto(DEMO)
  await ready(page)
  const studio = await pixel(page, 0.03, 0.03)
  await afterRender(page, () => page.getByTestId('bg-white').click())
  // Polled: under a fully parallel run the canvas was once read a frame before the repaint.
  await expect.poll(() => pixel(page, 0.03, 0.03)).toEqual([255, 255, 255, 255])
  await afterRender(page, () => page.getByTestId('bg-dark').click())
  const dark = await pixel(page, 0.03, 0.03)
  expect(Math.max(dark[0]!, dark[1]!, dark[2]!)).toBeLessThan(90)
  expect(dark).not.toEqual(studio)
  await afterRender(page, () => page.getByTestId('bg-tabletop').click())
  const wall = await pixel(page, 0.03, 0.05)
  const table = await pixel(page, 0.03, 0.97)
  expect(wall[2]! - table[2]!).toBeGreaterThan(40) // warm wood below a pale wall
  // custom colour
  await afterRender(page, () => page.getByTestId('custom-color').fill('#ff0000'))
  await expect(page.getByTestId('bg-custom')).toHaveAttribute('aria-checked', 'true')
  expect(await pixel(page, 0.03, 0.03)).toEqual([255, 0, 0, 255])
})

test('dragging moves the product', async ({ page }) => {
  await page.goto(`${DEMO}?sample=bottle`)
  const canvas = await ready(page)
  await afterRender(page, () => page.getByTestId('bg-white').click())
  await setSlider(page, '影の濃さ', '0')
  await canvas.scrollIntoViewIfNeeded()
  const box = (await canvas.boundingBox())!
  const x0 = await attr(page, 'data-product-x')
  const y0 = await attr(page, 'data-product-y')
  expect((await pixel(page, 0.5, 0.53)).slice(0, 3)).not.toEqual([255, 255, 255]) // the bottle is in the middle

  // a mouse has to grab the product itself: dragging the empty corner does nothing
  await page.mouse.move(box.x + box.width * 0.08, box.y + box.height * 0.1)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * 0.3, box.y + box.height * 0.3, { steps: 4 })
  await page.mouse.up()
  expect(await attr(page, 'data-product-x')).toBe(x0)

  await afterRender(page, async () => {
    await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.53)
    await page.mouse.down()
    await page.mouse.move(box.x + box.width * 0.8, box.y + box.height * 0.43, { steps: 6 })
    await page.mouse.up()
  })
  await expect.poll(() => attr(page, 'data-product-x')).toBeCloseTo(x0 + 0.3, 1)
  await expect.poll(() => attr(page, 'data-product-y')).toBeCloseTo(y0 - 0.1, 1)
  await expect(page.getByTestId('hint')).toBeHidden()
  // the middle is now empty white, and the bottle is found on the right
  await expect.poll(() => pixel(page, 0.5, 0.53)).toEqual([255, 255, 255, 255])
  expect((await pixel(page, 0.8, 0.43)).slice(0, 3)).not.toEqual([255, 255, 255])

  // keyboard: arrow keys nudge the product
  await canvas.focus()
  const x1 = await attr(page, 'data-product-x')
  await afterRender(page, () => page.keyboard.press('ArrowLeft'))
  expect(await attr(page, 'data-product-x')).toBeCloseTo(x1 - 0.01, 3)
})

test('touch: one finger drags from anywhere on the canvas, two fingers pinch to resize', async ({ page }) => {
  await page.goto(DEMO)
  const canvas = await ready(page)
  await canvas.scrollIntoViewIfNeeded()
  const x0 = await attr(page, 'data-product-x')
  const size0 = await attr(page, 'data-product-size')
  // synthetic touch pointers (Playwright's touchscreen only taps)
  const fire = (events: Array<[string, number, number, number]>) =>
    canvas.evaluate((c, evs) => {
      const r = c.getBoundingClientRect()
      for (const [type, id, fx, fy] of evs)
        c.dispatchEvent(new PointerEvent(type, { pointerId: id, pointerType: 'touch', isPrimary: id === 11, bubbles: true, clientX: r.left + fx * r.width, clientY: r.top + fy * r.height }))
    }, events)
  await afterRender(page, () =>
    fire([
      ['pointerdown', 11, 0.05, 0.05],
      ['pointermove', 11, 0.15, 0.05],
      ['pointermove', 11, 0.25, 0.05],
      ['pointerup', 11, 0.25, 0.05],
    ]),
  )
  await expect.poll(() => attr(page, 'data-product-x')).toBeCloseTo(x0 + 0.2, 2)
  await afterRender(page, () =>
    fire([
      ['pointerdown', 11, 0.4, 0.5],
      ['pointerdown', 12, 0.6, 0.5],
      ['pointermove', 12, 0.8, 0.5],
      ['pointerup', 12, 0.8, 0.5],
      ['pointerup', 11, 0.4, 0.5],
    ]),
  )
  await expect.poll(() => attr(page, 'data-product-size')).toBeCloseTo(size0 * 2, 1)
})

test('sliders change the render', async ({ page }) => {
  await page.goto(`${DEMO}?sample=bottle`)
  await ready(page)
  await afterRender(page, () => page.getByTestId('bg-white').click())

  // shadow strength: just below the foot of the bottle the white floor gets darker
  await setSlider(page, '影の濃さ', '0')
  const foot: [number, number] = [0.5, 0.855]
  expect(await pixel(page, ...foot)).toEqual([255, 255, 255, 255])
  await setSlider(page, '影の濃さ', '1')
  expect((await pixel(page, ...foot))[0]).toBeLessThan(235)

  const seen = new Set<string>([await fingerprint(page)])
  const expectNew = async () => {
    const f = await fingerprint(page)
    expect(seen.has(f)).toBe(false)
    seen.add(f)
  }
  await setSlider(page, '影の向き', '140')
  await expectNew()
  await setSlider(page, '影のぼかし', '1')
  await expectNew()
  await setSlider(page, '傾き', '45')
  await expectNew()
  await setSlider(page, '大きさ', '1.2')
  expect(await attr(page, 'data-product-size')).toBeCloseTo(1.2, 3)
  await expectNew()
})

test('aspect ratio presets change the canvas size', async ({ page }) => {
  await page.goto(DEMO)
  const canvas = await ready(page)
  const ratio = () => canvas.evaluate((c) => (c as HTMLCanvasElement).width / (c as HTMLCanvasElement).height)
  expect(await ratio()).toBeCloseTo(1, 2)
  for (const [name, value] of [
    ['16:9', 16 / 9],
    ['4:5', 0.8],
    ['3:4', 0.75],
    ['1:1', 1],
  ] as const) {
    await afterRender(page, () => page.getByRole('radio', { name, exact: true }).click())
    await expect.poll(ratio).toBeCloseTo(value, 1)
    const box = (await canvas.boundingBox())!
    expect(box.width / box.height).toBeCloseTo(value, 1)
    expect(box.width).toBeLessThanOrEqual(page.viewportSize()!.width)
  }
})

test('downloads the composed image as PNG at export resolution, WebP only where the browser can encode it', async ({ page }) => {
  await page.goto(DEMO)
  await ready(page)
  await expect(page.getByTestId('export-size')).toHaveText('1600 × 1600 px')
  let [download] = await Promise.all([page.waitForEvent('download'), page.getByTestId('download-png').click()])
  expect(download.suggestedFilename()).toBe('orimiru-product-studio-sneakers-1x1.png')
  expect(pngSize(readFileSync(await download.path()))).toEqual({ width: 1600, height: 1600 })

  await afterRender(page, () => page.getByRole('radio', { name: '16:9', exact: true }).click())
  await expect(page.getByTestId('export-size')).toHaveText('1600 × 900 px')
  ;[download] = await Promise.all([page.waitForEvent('download'), page.getByTestId('download-png').click()])
  expect(download.suggestedFilename()).toBe('orimiru-product-studio-sneakers-16x9.png')
  const png = readFileSync(await download.path())
  expect(pngSize(png)).toEqual({ width: 1600, height: 900 })
  expect(png.length).toBeGreaterThan(50_000) // a real picture, not an empty canvas

  // WebP: either a real WebP file, or the button is not offered and the reason is shown
  const webpButton = page.getByTestId('download-webp')
  await expect(webpButton.or(page.getByTestId('webp-unsupported'))).toBeVisible()
  if (await webpButton.isVisible()) {
    ;[download] = await Promise.all([page.waitForEvent('download'), webpButton.click()])
    expect(download.suggestedFilename()).toBe('orimiru-product-studio-sneakers-16x9.webp')
    const webp = readFileSync(await download.path())
    expect(webp.subarray(0, 4).toString('latin1')).toBe('RIFF')
    expect(webp.subarray(8, 12).toString('latin1')).toBe('WEBP')
  } else {
    await expect(page.getByTestId('webp-unsupported')).toContainText('PNG')
  }
})

test('before/after toggle shows the untouched photo; reset restores the defaults', async ({ page }) => {
  await page.goto(DEMO)
  await ready(page)
  await expect(page.getByTestId('reset')).toBeDisabled()
  await afterRender(page, () => page.getByTestId('bg-dark').click())
  await setSlider(page, '大きさ', '0.9')
  await afterRender(page, () => page.getByRole('radio', { name: '4:5', exact: true }).click())

  await page.getByRole('radio', { name: '元の写真', exact: true }).click()
  const before = page.getByTestId('before').locator('img')
  await expect(before).toBeVisible()
  await expect(before).toHaveAttribute('src', /product-studio\/sneakers\/original\.webp$/)
  expect(await before.evaluate((i) => (i as HTMLImageElement).naturalWidth)).toBeGreaterThan(600)
  await expect(canvasOf(page)).toBeHidden()
  await expect(page.getByTestId('download-png')).toBeDisabled()

  await page.getByTestId('reset').click()
  await expect(canvasOf(page)).toBeVisible()
  await expect(page.getByTestId('bg-studio')).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByRole('radio', { name: '1:1', exact: true })).toHaveAttribute('aria-checked', 'true')
  await expect(canvasOf(page)).toHaveAttribute('data-product-size', '0.6200')
  await expect(canvasOf(page)).toHaveAttribute('data-product-x', '0.5000')
  await expect(page.getByTestId('hint')).toBeVisible()
})

test('sample switching loads another product and survives reload', async ({ page }) => {
  await page.goto(DEMO)
  await ready(page)
  const first = await fingerprint(page)
  await page.getByTestId('sample-coffee-pot').click()
  await expect(page).toHaveURL(/sample=coffee-pot/)
  await expect(page.getByTestId('sample-coffee-pot')).toHaveAttribute('aria-checked', 'true')
  await ready(page)
  await expect.poll(() => fingerprint(page)).not.toBe(first)
  await page.reload()
  await expect(page.getByTestId('sample-coffee-pot')).toHaveAttribute('aria-checked', 'true')
  await ready(page)
  for (const id of ['mug', 'bottle', 'sneakers']) {
    await page.getByTestId(`sample-${id}`).click()
    await ready(page)
    await expect(page.getByRole('alert')).toHaveCount(0)
  }
})

test('a failed asset request shows the error state with retry', async ({ page }) => {
  let fail = true
  await page.route('**/product-studio/sneakers/cutout.webp', (route) => (fail ? route.abort() : route.continue()))
  await page.goto(DEMO)
  await expect(page.getByRole('alert')).toContainText('データを読み込めませんでした')
  await expect(canvasOf(page)).toHaveCount(0)
  fail = false
  await page.getByRole('button', { name: '再試行' }).click()
  await ready(page)
})

test('english strings and provenance are shown', async ({ page }) => {
  await page.goto(`${DEMO}?lang=en`)
  await expect(page.getByText('An everyday snapshot becomes a shop-ready product image — just pick a background.')).toBeVisible()
  await expect(page.getByTestId('download-png')).toHaveText('Save PNG')
  await page.getByText('Data & models').click()
  await expect(page.getByTestId('provenance')).toContainText('Actual model output')
  await expect(page.getByTestId('provenance')).toContainText('ZhengPeng7/BiRefNet_HR')
  await expect(page.getByTestId('provenance')).toContainText('CC0')
})

// Visual review helper (no assertions): PS_SHOTS=1 E2E_PORT=4187 make e2e ARGS="product-studio -g shot"
// writes page/canvas screenshots and the exported PNG per scene to outputs/product-studio/screens/.
test.describe('review screenshots', () => {
  test.skip(!process.env.PS_SHOTS, 'set PS_SHOTS=1 to capture Product Studio screenshots')
  const scenes: Array<[string, string, string]> = [
    ['sneakers', 'studio', '1:1'],
    ['mug', 'tabletop', '4:5'],
    ['bottle', 'white', '3:4'],
    ['coffee-pot', 'pastel', '16:9'],
    ['sneakers', 'dark', '1:1'],
    ['mug', 'paper', '1:1'],
  ]
  for (const [sample, bg, aspect] of scenes)
    test(`shot ${sample} ${bg} ${aspect}`, async ({ page }, info) => {
      await page.goto(`${DEMO}?sample=${sample}`)
      const canvas = await ready(page)
      await page.getByTestId(`bg-${bg}`).click()
      await page.getByRole('radio', { name: aspect, exact: true }).click()
      await page.waitForTimeout(500)
      const dir = `../outputs/product-studio/screens/${info.project.name}`
      const name = `${sample}-${bg}-${aspect.replace(':', 'x')}`
      await page.screenshot({ path: `${dir}/${name}-page.png` })
      await canvas.scrollIntoViewIfNeeded()
      await canvas.screenshot({ path: `${dir}/${name}-canvas.png` })
      const [download] = await Promise.all([page.waitForEvent('download'), page.getByTestId('download-png').click()])
      await download.saveAs(`${dir}/${name}-export.png`)
    })
})

// --- "Try it with your own photo" (On-device AI) ---------------------------------------------

const PUBLIC = new URL('../public/demos/product-studio/', import.meta.url)
const samplePhoto = (id: string) => readFileSync(new URL(`${id}/original.webp`, PUBLIC))

async function openOwnPanel(page: Page) {
  await page.goto(DEMO)
  await ready(page)
  await page.getByTestId('own-toggle').click()
  await expect(page.getByTestId('ondevice-load')).toBeVisible()
}

async function loadOnDevice(page: Page) {
  await openOwnPanel(page)
  await page.getByTestId('ondevice-load').click()
  await expect(page.getByTestId('photo-input')).toBeVisible({ timeout: 60_000 })
}

async function cutOutOwn(page: Page, name: string, buffer: Buffer, mimeType = 'image/webp') {
  await page.getByTestId('photo-file').setInputFiles({ name, mimeType, buffer })
  await expect(page.getByTestId('own-done')).toBeVisible({ timeout: 60_000 })
}

/**
 * IoU (alpha ≥ 0.5) between the cut-out computed in this browser and the published,
 * precomputed cut-out of the same sample, both placed back into the photo's frame.
 */
function iouAgainstPublished(page: Page, id: string): Promise<{ iou: number; missed: number; extra: number }> {
  return page.evaluate(async (sampleId) => {
    const base = `/vision-playground/demos/product-studio/${sampleId}/`
    const manifest = (await (await fetch(`${base}manifest.json`)).json()) as { data: { bbox: number[] }; conventions: { imageWidth: number; imageHeight: number } }
    const own = document.querySelector<HTMLCanvasElement>('canvas[data-testid="own-cutout"]')!
    const [w, h] = own.dataset.work!.split(',').map(Number) as [number, number]
    const [ox, oy] = own.dataset.bbox!.split(',').map(Number) as [number, number]
    const alphaOf = (draw: (ctx: CanvasRenderingContext2D) => void) => {
      const c = document.createElement('canvas')
      c.width = w
      c.height = h
      const ctx = c.getContext('2d')!
      draw(ctx)
      return ctx.getImageData(0, 0, w, h).data
    }
    const img = new Image()
    img.src = `${base}cutout.webp`
    await img.decode()
    const k = w / manifest.conventions.imageWidth
    const [bx, by, bw, bh] = manifest.data.bbox as [number, number, number, number]
    const ref = alphaOf((ctx) => ctx.drawImage(img, bx * k, by * k, bw * k, bh * k))
    const got = alphaOf((ctx) => ctx.drawImage(own, ox, oy))
    let inter = 0
    let union = 0
    let refArea = 0
    let missed = 0
    let extra = 0
    for (let i = 3; i < ref.length; i += 4) {
      const r = ref[i]! >= 128
      const g = got[i]! >= 128
      if (r) refArea++
      if (r && g) inter++
      if (r || g) union++
      if (r && !g) missed++
      if (g && !r) extra++
    }
    return { iou: inter / union, missed: missed / refArea, extra: extra / refArea }
  }, id)
}

test.describe('your own photo (on-device)', () => {
  test('the panel is honest before anything is loaded, and loads nothing by itself', async ({ page }) => {
    const heavy: string[] = []
    page.context().on('request', (r) => {
      if (/\.wasm(\?|$)|\.onnx(\?|$)|\/worker-/.test(r.url())) heavy.push(r.url())
    })
    await page.goto(DEMO)
    await ready(page)
    await expect(page.getByTestId('mode-on-device').first()).toBeVisible()
    const panel = page.getByTestId('own-panel')
    await expect(panel.getByTestId('mode-on-device')).toBeVisible()
    await expect(page.getByTestId('own-caveats')).toHaveCount(0)
    await page.getByTestId('own-toggle').click()
    await expect(panel).toContainText('アップロードされません')
    await expect(panel).toContainText('ずっと小さいモデル')
    await expect(page.getByTestId('own-caveats')).toContainText('ガラス')
    await expect(page.getByTestId('own-caveats')).toContainText('ぼやけます')
    const button = page.getByTestId('ondevice-load')
    await expect(button).toContainText('19 MB')
    expect((await button.boundingBox())!.height).toBeGreaterThanOrEqual(44)
    expect((await page.getByTestId('own-toggle').boundingBox())!.height).toBeGreaterThanOrEqual(44)
    // the sample is still what is shown, and nothing heavy was requested
    await expect(page.getByTestId('own-banner')).toHaveCount(0)
    await page.waitForTimeout(300)
    expect(heavy).toEqual([])
  })

  // Agreement with the published BiRefNet_HR cut-outs, measured offline with the same model:
  // 0.994 / 0.993 / 0.965, and 0.515 for the glass bottles (the clear bottle is dropped).
  const EXPECTED: Array<[id: string, min: number, max: number]> = [
    ['sneakers', 0.97, 1],
    ['mug', 0.97, 1],
    ['coffee-pot', 0.93, 1],
    ['bottle', 0.35, 0.7],
  ]
  test('the browser cut-out of each sample photo agrees with the published cut-out as measured offline', async ({ page }, info) => {
    test.setTimeout(120_000)
    await loadOnDevice(page)
    const rows: string[] = []
    for (const [id, min, max] of EXPECTED) {
      await cutOutOwn(page, `${id}.webp`, samplePhoto(id))
      await expect(page.getByTestId('own-banner')).toBeVisible()
      const m = await iouAgainstPublished(page, id)
      const diag = (await page.getByTestId('ondevice-diag').textContent()) ?? ''
      rows.push(`${info.project.name} ${id} iou=${m.iou.toFixed(4)} missed=${m.missed.toFixed(4)} extra=${m.extra.toFixed(4)} | ${diag}`)
      expect(m.iou, `${id} IoU`).toBeGreaterThanOrEqual(min)
      expect(m.iou, `${id} IoU`).toBeLessThanOrEqual(max)
    }
    console.log(`\n${rows.join('\n')}`)
  })

  test('the cut-out feeds the same compositor: backgrounds, drag, original view, export, back to the sample', async ({ page }) => {
    test.setTimeout(90_000)
    await loadOnDevice(page)
    const sampleShot = await fingerprint(page)
    await afterRender(page, () => cutOutOwn(page, 'mug.webp', samplePhoto('mug')))
    await expect(page.getByTestId('own-banner')).toContainText('簡易版')
    await expect(page.getByTestId('own-banner').getByTestId('mode-on-device')).toBeVisible()
    await expect(page.getByTestId('studio-note')).toContainText('U²-Netp')
    expect(await fingerprint(page)).not.toBe(sampleShot)
    // a product is drawn in the middle (not the studio backdrop)
    const centre = await pixel(page, 0.5, 0.55)
    const corner = await pixel(page, 0.03, 0.03)
    expect(Math.abs(centre[0]! - corner[0]!) + Math.abs(centre[1]! - corner[1]!) + Math.abs(centre[2]! - corner[2]!)).toBeGreaterThan(40)

    const own = await fingerprint(page)
    await afterRender(page, () => page.getByTestId('bg-dark').click())
    expect(await fingerprint(page)).not.toBe(own)
    await setSlider(page, '大きさ', '0.4')
    expect(await attr(page, 'data-product-size')).toBeCloseTo(0.4, 2)

    await page.getByRole('radio', { name: '元の写真' }).click()
    const before = page.getByTestId('before')
    await expect(before).toContainText('あなたの写真')
    await expect(before.locator('img')).toHaveAttribute('src', /^blob:/)
    await page.getByRole('radio', { name: '仕上がり' }).click()

    const [download] = await Promise.all([page.waitForEvent('download'), page.getByTestId('download-png').click()])
    expect(download.suggestedFilename()).toBe('orimiru-product-studio-my-photo-1x1.png')
    expect(pngSize(readFileSync(await download.path()))).toEqual({ width: 1600, height: 1600 })

    await afterRender(page, () => page.getByTestId('own-banner-back').click())
    await expect(page.getByTestId('own-banner')).toHaveCount(0)
    await expect(page.getByTestId('studio-note')).not.toContainText('U²-Netp')
    // the model stays loaded: another photo needs no new download
    await expect(page.getByTestId('photo-input')).toBeVisible()
  })

  test('a missing model file is reported, can be retried, and leaves the sample working', async ({ page }) => {
    let fail = true
    await page.route('**/models/u2netp.onnx', (route) => (fail ? route.fulfill({ status: 404, body: 'not found' }) : route.continue()))
    await openOwnPanel(page)
    await page.getByTestId('ondevice-load').click()
    const error = page.getByTestId('ondevice-error')
    await expect(error).toHaveAttribute('data-kind', 'notFound', { timeout: 30_000 })
    await expect(error).toContainText('見つかりませんでした')
    await expect(page.getByTestId('ondevice-diag')).toContainText('http 404')
    // the precomputed sample still composes
    await afterRender(page, () => page.getByTestId('bg-white').click())
    await expect(page.getByTestId('own-banner')).toHaveCount(0)
    fail = false
    await page.getByTestId('ondevice-load').click()
    await expect(page.getByTestId('photo-input')).toBeVisible({ timeout: 60_000 })
  })

  test('a host answering with its HTML page instead of the model is refused', async ({ page }) => {
    await page.route('**/models/u2netp.onnx', (route) => route.fulfill({ status: 200, contentType: 'text/html', body: '<!doctype html><title>404</title>' }))
    await openOwnPanel(page)
    await page.getByTestId('ondevice-load').click()
    await expect(page.getByTestId('ondevice-error')).toHaveAttribute('data-kind', 'notFound', { timeout: 30_000 })
  })

  test('a corrupted model file is refused before it reaches the runtime', async ({ page }) => {
    await page.route('**/models/u2netp.onnx', async (route) => {
      const res = await route.fetch()
      const body = await res.body()
      body[1000] = body[1000]! ^ 0xff
      await route.fulfill({ response: res, body })
    })
    await openOwnPanel(page)
    await page.getByTestId('ondevice-load').click()
    const error = page.getByTestId('ondevice-error')
    await expect(error).toHaveAttribute('data-kind', 'integrity', { timeout: 30_000 })
    await expect(page.getByTestId('ondevice-diag')).toContainText('sha256')
  })

  test('a stalled download times out with its own message', async ({ page }) => {
    test.setTimeout(90_000)
    // never answer: no byte arrives
    await page.route('**/models/u2netp.onnx', () => undefined)
    await openOwnPanel(page)
    await page.getByTestId('ondevice-load').click()
    await expect(page.getByTestId('ondevice-progress')).toBeVisible()
    const error = page.getByTestId('ondevice-error')
    await expect(error).toHaveAttribute('data-kind', 'stalled', { timeout: 40_000 })
    await expect(error).toContainText('時間がかかっています')
    await expect(page.getByTestId('ondevice-load')).toBeVisible()
  })

  test('a file that is not an image is reported and the previous state is kept', async ({ page }) => {
    test.setTimeout(90_000)
    await loadOnDevice(page)
    await page.getByTestId('photo-file').setInputFiles({ name: 'photo.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('this is not a jpeg') })
    const failure = page.getByTestId('own-failure')
    await expect(failure).toHaveAttribute('data-kind', 'photo')
    await expect(failure).toContainText('開けませんでした')
    await expect(page.getByTestId('own-banner')).toHaveCount(0)
    await page.getByTestId('photo-file').setInputFiles({ name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('hello') })
    await expect(failure).toHaveAttribute('data-kind', 'photo')
    // a blank image has no product
    const blank = await page.evaluate(async () => {
      const c = document.createElement('canvas')
      c.width = c.height = 64
      const ctx = c.getContext('2d')!
      ctx.fillStyle = '#808080'
      ctx.fillRect(0, 0, 64, 64)
      const blob = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/png'))
      return [...new Uint8Array(await blob!.arrayBuffer())]
    })
    await page.getByTestId('photo-file').setInputFiles({ name: 'blank.png', mimeType: 'image/png', buffer: Buffer.from(blank) })
    await expect(failure).toHaveAttribute('data-kind', /noProduct|photo/, { timeout: 30_000 })
    // and a real photo still works afterwards
    await cutOutOwn(page, 'sneakers.webp', samplePhoto('sneakers'))
    await expect(failure).toHaveCount(0)
  })

  test('english strings for the on-device mode', async ({ page }) => {
    await page.goto(`${DEMO}?lang=en`)
    await ready(page)
    await page.getByTestId('own-toggle').click()
    const panel = page.getByTestId('own-panel')
    await expect(panel).toContainText('Try it with your own photo')
    await expect(panel).toContainText('not uploaded')
    await expect(panel).toContainText('much smaller model')
    await expect(page.getByTestId('own-caveats')).toContainText('Glass')
    await expect(page.getByTestId('ondevice-load')).toHaveText('Load the AI model (19 MB)')
    await expect(panel.getByTestId('mode-on-device')).toHaveText('On-device AI')
  })

  // Visual review (no assertions): PS_SHOTS=1 E2E_PORT=4187 make e2e ARGS="product-studio -g own-shot"
  test('own-shot: screenshots of every sample photo cut out on-device', async ({ page }, info) => {
    test.skip(!process.env.PS_SHOTS, 'set PS_SHOTS=1 to capture screenshots')
    test.setTimeout(180_000)
    const dir = `../outputs/product-studio/ondevice/${info.project.name}`
    await openOwnPanel(page)
    await page.screenshot({ path: `${dir}/00-panel-open.png`, fullPage: true })
    await page.getByTestId('ondevice-load').click()
    await expect(page.getByTestId('photo-input')).toBeVisible({ timeout: 60_000 })
    await page.screenshot({ path: `${dir}/01-ready.png`, fullPage: true })
    for (const id of ['sneakers', 'mug', 'coffee-pot', 'bottle']) {
      await afterRender(page, () => cutOutOwn(page, `${id}.webp`, samplePhoto(id)))
      for (const bg of ['studio', 'dark', 'pastel']) {
        await afterRender(page, () => page.getByTestId(`bg-${bg}`).click()).catch(() => undefined)
        await canvasOf(page).screenshot({ path: `${dir}/${id}-${bg}.png` })
      }
      await afterRender(page, () => page.getByTestId('bg-studio').click()).catch(() => undefined)
    }
    await page.screenshot({ path: `${dir}/02-result-page.png`, fullPage: true })
  })
})
