/**
 * The shared on-device runtime (src/lib/ondevice), exercised through its first user, the
 * Product Studio "your own photo" panel, in the production build under the Pages base path
 * and Content-Security-Policy. See docs/ONDEVICE.md.
 */
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test, type Page, type Request } from '@playwright/test'

const DEMO = './playground/product-studio'
const SNEAKERS = readFileSync(resolve(import.meta.dirname, '../public/demos/product-studio/sneakers/original.webp'))
const HEAVY = /\.wasm(\?|$)|\.onnx(\?|$)|\/worker-[^/]*\.js/

function watchRequests(page: Page): Request[] {
  const seen: Request[] = []
  // context-level: includes requests made by workers
  page.context().on('request', (r) => seen.push(r))
  return seen
}

async function openPanel(page: Page) {
  await page.goto(DEMO)
  await expect(page.getByTestId('studio-canvas')).toHaveAttribute('data-rendered', /\d+/)
  await page.getByTestId('own-toggle').click()
  await expect(page.getByTestId('ondevice-load')).toBeVisible()
}

test('nothing is downloaded before the tap; then the runtime loads, runs, and stays on this origin', async ({ page, baseURL }) => {
  test.slow()
  const requests = watchRequests(page)
  const csp: string[] = []
  page.on('console', (m) => {
    if (/content security policy/i.test(m.text())) csp.push(m.text())
  })
  await openPanel(page)
  // the button states the size (runtime 14.8 MB + model 4.6 MB = 19.4 MB → "19 MB")
  await expect(page.getByTestId('ondevice-load')).toContainText('19 MB')
  await expect(page.getByTestId('ondevice-load-note')).toContainText('19 MB')
  await page.waitForTimeout(500)
  expect(requests.filter((r) => HEAVY.test(r.url())).map((r) => r.url())).toEqual([])

  await page.getByTestId('ondevice-load').click()
  await expect(page.getByTestId('photo-input')).toBeVisible({ timeout: 60_000 })
  await expect(page.getByTestId('photo-privacy')).toBeVisible()
  const diag = page.getByTestId('ondevice-diag')
  await expect(diag).toContainText('ready')
  await expect(diag).toContainText(/wasm ×1 \(ort 1\.31\.1\)/)
  await expect(diag).toContainText(/\d+ ms network \+ \d+ ms init/)

  // exactly the three heavy files, each once, all from this origin
  const heavy = requests.filter((r) => HEAVY.test(r.url())).map((r) => new URL(r.url()).pathname)
  expect(heavy.filter((p) => p.endsWith('.wasm'))).toHaveLength(1)
  expect(heavy.filter((p) => p.endsWith('.onnx'))).toEqual(['/vision-playground/demos/product-studio/models/u2netp.onnx'])
  expect(heavy.filter((p) => /worker-/.test(p))).toHaveLength(1)
  expect(heavy.every((p) => p.startsWith('/vision-playground/'))).toBe(true)

  // run the model once
  await page.getByTestId('photo-file').setInputFiles({ name: 'sneakers.webp', mimeType: 'image/webp', buffer: SNEAKERS })
  await expect(page.getByTestId('own-done')).toBeVisible({ timeout: 60_000 })
  await expect(diag).toContainText(/(推論|inference): \d+ ms/)
  await expect(diag).toContainText(/(直近のエラー|last error): —/)

  // no request to another origin at any point (loading, compiling, inference), and no CSP violation
  const origin = new URL(baseURL!).origin
  const foreign = requests.map((r) => r.url()).filter((u) => /^https?:/.test(u) && new URL(u).origin !== origin)
  expect(foreign).toEqual([])
  expect(csp).toEqual([])
  // the photo itself was never sent anywhere: no request carries a body
  expect(requests.filter((r) => r.method() !== 'GET').map((r) => `${r.method()} ${r.url()}`)).toEqual([])
})

test('a second visit starts from the cache without downloading again', async ({ page, browserName }) => {
  test.slow()
  await openPanel(page)
  await page.getByTestId('ondevice-load').click()
  await expect(page.getByTestId('photo-input')).toBeVisible({ timeout: 60_000 })
  // Cache Storage is written in the background after the download
  await expect
    .poll(() => page.evaluate(async () => (await (await caches.open('orimiru-ondevice-v1')).keys()).length), { timeout: 20_000 })
    .toBe(2)

  // Playwright's WebKit runs an ephemeral session that drops Cache Storage entries when the
  // document is reloaded (the cache name survives, its entries do not), so there the second
  // start is reached by in-app navigation; a real reload is covered in Chromium only.
  if (browserName === 'webkit') {
    await page.getByRole('link', { name: /Playground/ }).first().click()
    await expect.poll(() => page.workers().length, { timeout: 10_000 }).toBe(0)
    await page.goBack()
  } else await page.reload()
  const requests = watchRequests(page)
  await expect(page.getByTestId('studio-canvas')).toHaveAttribute('data-rendered', /\d+/)
  await page.getByTestId('own-toggle').click()
  // the button no longer announces a download
  await expect(page.getByTestId('ondevice-load')).not.toContainText('MB')
  await page.getByTestId('ondevice-load').click()
  await expect(page.getByTestId('photo-input')).toBeVisible({ timeout: 60_000 })
  await expect(page.getByTestId('ondevice-diag')).toContainText(/ms cache \+/)
  expect(requests.filter((r) => /\.wasm(\?|$)|\.onnx(\?|$)/.test(r.url())).map((r) => r.url())).toEqual([])
})

test('leaving the page stops the worker', async ({ page }) => {
  test.slow()
  await openPanel(page)
  await page.getByTestId('ondevice-load').click()
  await expect(page.getByTestId('photo-input')).toBeVisible({ timeout: 60_000 })
  expect(page.workers()).toHaveLength(1)
  await page.getByRole('link', { name: /Playground/ }).first().click()
  await expect.poll(() => page.workers().length, { timeout: 10_000 }).toBe(0)
})

/** A JPEG drawn in the page, returned to Node. */
async function jpegFromCanvas(page: Page, width: number, height: number, product: boolean): Promise<Buffer> {
  const bytes = await page.evaluate(
    async ([w, h, withProduct]) => {
      const c = document.createElement('canvas')
      c.width = w as number
      c.height = h as number
      const ctx = c.getContext('2d')!
      ctx.fillStyle = '#e9e6df'
      ctx.fillRect(0, 0, c.width, c.height)
      if (withProduct) {
        // one solid, opaque object on a plain background
        ctx.fillStyle = '#b3261e'
        ctx.beginPath()
        ctx.ellipse(c.width / 2, c.height / 2, c.width * 0.22, c.height * 0.3, 0, 0, Math.PI * 2)
        ctx.fill()
      } else {
        ctx.fillStyle = '#1e40af'
        ctx.fillRect(0, 0, c.width / 2, c.height)
      }
      const blob = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/jpeg', 0.9))
      const buf = new Uint8Array(await blob!.arrayBuffer())
      let s = ''
      for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode(...buf.subarray(i, i + 0x8000))
      return btoa(s)
    },
    [width, height, product] as const,
  )
  return Buffer.from(bytes, 'base64')
}

/** Insert an EXIF segment that only says "orientation = n" right after the JPEG start marker. */
function withExifOrientation(jpeg: Buffer, orientation: number): Buffer {
  expect(jpeg.subarray(0, 2).toString('hex')).toBe('ffd8')
  const tiff = Buffer.from([0x4d, 0x4d, 0x00, 0x2a, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, orientation, 0, 0, 0, 0, 0, 0])
  const payload = Buffer.concat([Buffer.from('Exif\0\0', 'latin1'), tiff])
  const app1 = Buffer.concat([Buffer.from([0xff, 0xe1, (payload.length + 2) >> 8, (payload.length + 2) & 0xff]), payload])
  return Buffer.concat([jpeg.subarray(0, 2), app1, jpeg.subarray(2)])
}

test('photos are turned upright (EXIF) and large photos are reduced before anything else', async ({ page }) => {
  test.setTimeout(120_000)
  await openPanel(page)
  await page.getByTestId('ondevice-load').click()
  await expect(page.getByTestId('photo-input')).toBeVisible({ timeout: 60_000 })
  const diag = page.getByTestId('ondevice-diag')

  // 40 × 20 pixels stored sideways (orientation 6 = rotate 90° clockwise to display): seen as 20 × 40
  const sideways = withExifOrientation(await jpegFromCanvas(page, 40, 20, false), 6)
  await page.getByTestId('photo-file').setInputFiles({ name: 'sideways.jpg', mimeType: 'image/jpeg', buffer: sideways })
  await expect(diag).toContainText('photo: 20×40→20×40')

  // a 24-megapixel photo: only a ≤ 1024 px working copy is kept, and the cut-out still works
  const large = await jpegFromCanvas(page, 6000, 4000, true)
  await page.getByTestId('photo-file').setInputFiles({ name: 'large.jpg', mimeType: 'image/jpeg', buffer: large })
  await expect(diag).toContainText('photo: 6000×4000→1024×683', { timeout: 60_000 })
  await expect(page.getByTestId('own-done')).toBeVisible({ timeout: 60_000 })
  const own = page.locator('canvas[data-testid="own-cutout"]')
  await expect(own).toHaveAttribute('data-work', '1024,683')
  // the red ellipse (≈ 0.44 × 0.6 of the frame) was found: the cut-out rectangle is about that size
  const [, , bw, bh] = ((await own.getAttribute('data-bbox')) ?? '').split(',').map(Number) as [number, number, number, number]
  expect(bw / 1024).toBeGreaterThan(0.38)
  expect(bw / 1024).toBeLessThan(0.52)
  expect(bh / 683).toBeGreaterThan(0.52)
  expect(bh / 683).toBeLessThan(0.68)
})

test('the licence texts of the runtime and the model are published beside them', async ({ request }) => {
  const text = async (path: string) => {
    const res = await request.get(path)
    expect(res.status(), path).toBe(200)
    return res.text()
  }
  expect(await text('./ondevice/ort/LICENSE.txt')).toMatch(/MIT License[\s\S]*Microsoft Corporation/)
  expect(await text('./ondevice/ort/NOTICE.txt')).toContain('1.31.1')
  expect(await text('./ondevice/ort/ThirdPartyNotices.txt')).toContain('THIRD PARTY')
  expect(await text('./demos/product-studio/models/LICENSE.txt')).toContain('Apache License')
  expect(await text('./demos/product-studio/models/NOTICE.txt')).toContain('309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8')
})
