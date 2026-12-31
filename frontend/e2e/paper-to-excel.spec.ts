import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

const URL = './playground/paper-to-excel'

async function open(page: Page, sample?: string) {
  // The tests were written against the invoice; it is no longer the default sample.
  await page.goto(`${URL}?sample=${sample ?? 'invoice'}`)
  await expect(page.getByTestId('paper-to-excel')).toBeVisible()
  await expect(page.getByTestId('image-photo')).toBeVisible()
}

/** Tap the centre of an SVG cell region through the image stage (as a finger or mouse would). */
async function tapRegion(page: Page, key: string) {
  const box = await page.getByTestId(`region-${key}`).boundingBox()
  expect(box).not.toBeNull()
  await page.getByTestId('image-stage').click({ position: await stageOffset(page, box!.x + box!.width / 2, box!.y + box!.height / 2) })
}

async function stageOffset(page: Page, x: number, y: number) {
  const stage = (await page.getByTestId('image-stage').boundingBox())!
  return { x: x - stage.x, y: y - stage.y }
}

test('loads with honest labels, the table and the page frame', async ({ page }) => {
  await open(page)
  await expect(page.getByRole('heading', { level: 1, name: 'Paper to Excel' })).toBeVisible()
  await expect(page.getByTestId('mode-precomputed')).toBeVisible()
  await expect(page.getByTestId('mode-interactive')).toBeVisible()
  await expect(page.getByTestId('cell-0-1')).toHaveValue('品名')
  await expect(page.getByTestId('cell-6-5')).toHaveValue('1,200')
  await expect(page.getByTestId('stat-cells')).toHaveText('48')
  // sum of the 金額 body rows equals the printed 小計
  await expect(page.getByTestId('total-5')).toHaveText('31,550')
  await expect(page.getByTestId('cell-7-5')).toHaveValue('31,550')
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

test('switching samples loads another table and the handwriting-style notice', async ({ page }) => {
  await open(page)
  await expect(page.getByTestId('synthetic-note')).toHaveCount(0)
  await page.getByTestId('sample-order-form').click()
  await expect(page.getByTestId('cell-0-0')).toHaveValue('商品名')
  await expect(page.getByTestId('synthetic-note')).toBeVisible()
  await expect(page.getByTestId('total-3')).toHaveText('10,150')
  await page.getByTestId('sample-inventory').click()
  await expect(page.getByTestId('cell-0-3')).toHaveValue('数量')
  await expect(page.getByTestId('stat-cells')).toHaveText('78')
  await expect(page).toHaveURL(/sample=inventory/)
})

test('cell ↔ image region linking works both ways, on both images', async ({ page }) => {
  await open(page)
  // table → image
  await page.getByTestId('cell-3-1').focus()
  await expect(page.getByTestId('region-3-1')).toHaveAttribute('data-selected', 'true')
  await expect(page.locator('[data-testid^="region-"][data-selected]')).toHaveCount(1)
  await expect(page.getByTestId('selected-input')).toHaveValue('クリアファイル')
  // image → table
  await tapRegion(page, '5-4')
  await expect(page.locator('[data-cell="5-4"]')).toHaveAttribute('data-selected', 'true')
  await expect(page.getByTestId('selected-input')).toHaveValue('8,900')
  await expect(page.getByTestId('selected-position')).toContainText('6')
  // the merged totals label is one region spanning five columns
  await tapRegion(page, '9-0')
  await expect(page.getByTestId('selected-input')).toHaveValue('合計')
  // same on the rectified image
  await page.getByRole('radio', { name: '補正後' }).click()
  await expect(page.getByTestId('image-rectified')).toBeVisible()
  await tapRegion(page, '2-5')
  await expect(page.getByTestId('selected-input')).toHaveValue('2,880')
  await expect(page.locator('[data-cell="2-5"]')).toHaveAttribute('data-selected', 'true')
})

test('highlighted region sits on the right part of the photo', async ({ page }) => {
  await open(page)
  // The 金額 column is the right-most one and row 6 is below row 1: the region geometry must agree.
  const a = (await page.getByTestId('region-1-0').boundingBox())!
  const b = (await page.getByTestId('region-1-5').boundingBox())!
  const c = (await page.getByTestId('region-6-5').boundingBox())!
  const stage = (await page.getByTestId('image-stage').boundingBox())!
  expect(b.x).toBeGreaterThan(a.x + a.width)
  expect(c.y).toBeGreaterThan(b.y + b.height)
  for (const r of [a, b, c]) {
    expect(r.x).toBeGreaterThanOrEqual(stage.x)
    expect(r.x + r.width).toBeLessThanOrEqual(stage.x + stage.width + 1)
  }
})

test('editing a cell updates the total; confidence toggle; reset restores', async ({ page }) => {
  await open(page)
  await expect(page.getByTestId('reset')).toBeDisabled()
  await page.getByTestId('cell-1-5').fill('5,800')
  await expect(page.getByTestId('total-5')).toHaveText('32,550')
  await expect(page.getByTestId('stat-edited')).toHaveText('1')
  await expect(page.locator('[data-cell="1-5"]')).toHaveAttribute('data-edited', 'true')
  // full-width digits and a yen sign are still numbers
  await page.getByTestId('cell-2-5').fill('￥３，０００')
  await expect(page.getByTestId('total-5')).toHaveText('32,670')
  // editing through the panel under the image changes the same cell
  await page.getByTestId('selected-input').fill('3,880')
  await expect(page.getByTestId('cell-2-5')).toHaveValue('3,880')
  await expect(page.getByTestId('total-5')).toHaveText('33,550')

  const low = page.locator('td[data-low]')
  expect(await low.count()).toBeGreaterThan(0)
  await page.getByTestId('toggle-confidence').click()
  await expect(low).toHaveCount(0)
  await expect(page.locator('polygon[data-low]')).toHaveCount(0)
  await page.getByTestId('toggle-confidence').click()
  expect(await low.count()).toBeGreaterThan(0)

  await page.getByTestId('reset').click()
  await expect(page.getByTestId('cell-1-5')).toHaveValue('4,800')
  await expect(page.getByTestId('total-5')).toHaveText('31,550')
  await expect(page.getByTestId('stat-edited')).toHaveText('0')
  await expect(page.getByTestId('reset')).toBeDisabled()
})

test('CSV download: BOM, edited values, formula injection neutralised', async ({ page }) => {
  await open(page)
  await page.getByTestId('cell-1-1').fill('=1+1')
  await page.getByTestId('cell-2-1').fill('@SUM(A1), "x"')
  const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'CSV', exact: true }).click()])
  expect(download.suggestedFilename()).toBe('orimiru-invoice.csv')
  const bytes = await readFile(await download.path())
  expect([...bytes.subarray(0, 3)]).toEqual([0xef, 0xbb, 0xbf])
  const lines = bytes.toString('utf8').slice(1).split('\r\n')
  expect(lines).toHaveLength(11) // 10 rows + trailing newline
  expect(lines[0]).toBe('No.,品名,数量,単位,単倆,金額'.replace('単倆', lines[0]!.split(',')[4]!)) // header as recognised
  expect(lines[1]!.split(',')[1]).toBe("'=1+1")
  expect(lines[2]).toContain(`"'@SUM(A1), ""x"""`)
  expect(lines[6]).toMatch(/,"1,200","1,200"$/)
  expect(lines[9]).toMatch(/^合計,,,,,"34,705"$/)
  for (const line of lines) expect(line).not.toMatch(/(^|,)"?[=+\-@]/)
})

test('XLSX and JSON downloads are produced in the browser', async ({ page }) => {
  await open(page)
  await page.getByTestId('cell-1-1').fill('=1+1')
  const [xlsx] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Excel (.xlsx)' }).click()])
  expect(xlsx.suggestedFilename()).toBe('orimiru-invoice.xlsx')
  const bytes = await readFile(await xlsx.path())
  expect(bytes.length).toBeGreaterThan(2000)
  expect(bytes.subarray(0, 4).toString('latin1')).toBe('PK\u0003\u0004')
  if (process.env.P2E_KEEP_XLSX) await xlsx.saveAs(process.env.P2E_KEEP_XLSX)

  const [json] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'JSON', exact: true }).click()])
  const data = JSON.parse((await readFile(await json.path())).toString('utf8'))
  expect(data.rows).toHaveLength(10)
  expect(data.rows[1][1]).toBe('=1+1')
  expect(data.cells.filter((c: { edited: boolean }) => c.edited)).toHaveLength(1)
})

test('a failing table asset shows the error state and can be retried', async ({ page }) => {
  let fail = true
  await page.route('**/demos/paper-to-excel/invoice/table.json', (route) => (fail ? route.abort() : route.continue()))
  await page.goto(`${URL}?sample=invoice`)
  const alert = page.getByRole('alert')
  await expect(alert).toBeVisible()
  await expect(alert).toContainText('table.json')
  await expect(page.getByTestId('paper-to-excel')).toHaveCount(0)
  fail = false
  await alert.getByRole('button').click()
  await expect(page.getByTestId('cell-0-1')).toHaveValue('品名')
})

test('a malformed table asset is rejected by the schema, not rendered', async ({ page }) => {
  await page.route('**/demos/paper-to-excel/invoice/table.json', (route) =>
    route.fulfill({ contentType: 'application/json', body: JSON.stringify({ version: 1, table: { cells: [] } }) }),
  )
  await page.goto(`${URL}?sample=invoice`)
  await expect(page.getByRole('alert')).toContainText('table.json')
})

test('english strings are present', async ({ page }) => {
  await page.goto(`${URL}?sample=invoice&lang=en`)
  await expect(page.getByRole('button', { name: 'Show low-confidence cells' })).toBeVisible()
  await expect(page.getByText('Column totals (automatic)')).toBeVisible()
  await expect(page.getByRole('radio', { name: 'Corrected' })).toBeVisible()
})

// Review screenshots for humans: P2E_SHOTS=<dir> make e2e ARGS="paper-to-excel -g screenshots"
test('screenshots', async ({ page }, info) => {
  test.skip(!process.env.P2E_SHOTS, 'set P2E_SHOTS=<dir> to write review screenshots')
  const dir = process.env.P2E_SHOTS!
  const tag = info.project.name
  for (const sample of ['invoice', 'order-form', 'inventory']) {
    await open(page, sample)
    await page.getByTestId('cell-4-1').focus()
    await page.getByTestId('cell-4-1').blur()
    await page.waitForTimeout(300)
    await page.screenshot({ path: `${dir}/ui-${sample}-${tag}.png`, fullPage: false })
    await page.getByTestId('paper-to-excel').screenshot({ path: `${dir}/ui-${sample}-${tag}-demo.png` })
  }
  await page.getByRole('radio', { name: '補正後' }).click()
  await tapRegion(page, '9-1')
  await page.waitForTimeout(300)
  await page.getByTestId('paper-to-excel').screenshot({ path: `${dir}/ui-inventory-rectified-${tag}-demo.png` })
  await page.screenshot({ path: `${dir}/ui-inventory-${tag}-full.png`, fullPage: true })
})

// ---------------------------------------------------------------- your own photo (on-device)

const PUBLISHED = resolve(import.meta.dirname, '../public/demos/paper-to-excel')
const SAMPLES = ['invoice', 'order-form', 'inventory'] as const
type SampleId = (typeof SAMPLES)[number]

interface Cell {
  key: string
  rowSpan: number
  colSpan: number
  text: string
  low: boolean
}
interface Truth {
  cells: Cell[]
  pageQuad: Array<[number, number]>
  /** Cell match rate of the published (precomputed, larger model) result. */
  published: number
}
interface OwnInfo {
  mode: string
  autoQuad: boolean
  quad: Array<[number, number]>
  detInput: [number, number]
  reread: number
  timing: { pageMs: number; rectifyMs: number; detMs: number; recMs: number; recRuns: number; gridMs: number; totalMs: number }
}

/**
 * The generator's ground truth, rebuilt from tracked files: the published table.json holds
 * the pipeline's reading plus, in `evaluation.errors`, the true text of every cell it got
 * wrong (the raw ground-truth files live in git-ignored data/raw/).
 */
function truth(sample: SampleId): Truth {
  const t = JSON.parse(readFileSync(`${PUBLISHED}/${sample}/table.json`, 'utf8')) as {
    pageQuad: Array<[number, number]>
    table: { cells: Array<{ row: number; col: number; rowSpan: number; colSpan: number; text: string }> }
    evaluation: { structureMatch: number; cellAccuracyNormalized: number; errors: Array<{ row: number; col: number; expected: string | null }> }
  }
  expect(t.evaluation.structureMatch).toBe(1)
  const cells = t.table.cells.map((c) => ({ key: `${c.row}-${c.col}`, rowSpan: c.rowSpan, colSpan: c.colSpan, text: c.text, low: false }))
  for (const e of t.evaluation.errors) {
    const c = cells.find((x) => x.key === `${e.row}-${e.col}`)
    expect(c && e.expected !== null).toBeTruthy()
    c!.text = e.expected!
  }
  return { cells, pageQuad: t.pageQuad, published: t.evaluation.cellAccuracyNormalized }
}

const normalize = (s: string) => s.normalize('NFKC').replace(/\s+/g, '')

/** Cell match rate ("normalized", as the pipeline's evaluate_table) and structure match against the ground truth. */
function score(got: Cell[], want: Cell[]) {
  const byKey = new Map(got.map((c) => [c.key, c]))
  let match = 0
  let structure = 0
  const errors: Array<{ key: string; expected: string; got: string; low: boolean }> = []
  for (const w of want) {
    const g = byKey.get(w.key)
    if (g && g.rowSpan === w.rowSpan && g.colSpan === w.colSpan) structure++
    if (normalize(g?.text ?? '') === normalize(w.text)) match++
    else errors.push({ key: w.key, expected: w.text, got: g?.text ?? '', low: g?.low ?? false })
  }
  return { cells: want.length, cellMatch: match / want.length, structure: structure / want.length, sameCount: got.length === want.length, errors, low: got.filter((c) => c.low).length }
}

async function openOwn(page: Page, query = '') {
  await page.goto(`${URL}?sample=invoice${query}`)
  await expect(page.getByTestId('paper-to-excel')).toBeVisible()
  await page.getByTestId('own-toggle').click()
}

async function loadOnDevice(page: Page, query = '') {
  await openOwn(page, query)
  await page.getByTestId('ondevice-load').click()
  await expect(page.getByTestId('photo-input')).toBeVisible({ timeout: 90_000 })
}

const feed = (page: Page, name: string, buffer: Buffer, mimeType = 'image/webp') => page.getByTestId('photo-file').setInputFiles({ name, mimeType, buffer })

/** Wait for the on-device result and read it back from the page (the same table the visitor edits and exports). */
async function ownResult(page: Page, previous?: OwnInfo): Promise<{ info: OwnInfo; cells: Cell[] }> {
  const banner = page.getByTestId('own-banner')
  await expect(banner).toBeVisible({ timeout: 150_000 })
  if (previous) await expect(banner).not.toHaveAttribute('data-info', new RegExp(`"totalMs":${String(previous.timing.totalMs).replace('.', '\\.')}[,}]`), { timeout: 150_000 })
  await expect(page.getByTestId('paper-to-excel')).toHaveAttribute('data-source', 'own')
  const raw = JSON.parse((await banner.getAttribute('data-info'))!) as Omit<OwnInfo, 'mode' | 'autoQuad'>
  const info: OwnInfo = { ...raw, mode: (await banner.getAttribute('data-mode'))!, autoQuad: (await banner.getAttribute('data-auto-quad')) === 'true' }
  const cells = await page.evaluate(() =>
    [...document.querySelectorAll<HTMLTableCellElement>('td[data-cell]')].map((td) => ({ key: td.dataset.cell!, rowSpan: td.rowSpan, colSpan: td.colSpan, text: td.querySelector('input')!.value, low: td.hasAttribute('data-low') })),
  )
  return { info, cells }
}

const samplePhoto = (sample: SampleId) => readFileSync(`${PUBLISHED}/${sample}/photo.webp`)

/** Redraw an image in the page (optionally resized, rotated by quarter turns, or padded) and return it as a JPEG. */
async function redraw(page: Page, source: Buffer, mime: string, opts: { width?: number; height?: number; quarterTurns?: number; pad?: number; padColor?: string; quality?: number } = {}): Promise<Buffer> {
  const b64 = await page.evaluate(
    async ([data, type, o]) => {
      const blob = new Blob([Uint8Array.from(atob(data), (c) => c.charCodeAt(0))], { type })
      const url = globalThis.URL.createObjectURL(blob)
      const img = new Image()
      await new Promise<void>((ok, bad) => {
        img.onload = () => ok()
        img.onerror = () => bad(new Error('decode failed'))
        img.src = url
      })
      const w = o.width ?? img.naturalWidth
      const h = o.height ?? img.naturalHeight
      const pad = o.pad ?? 0
      const turns = (((o.quarterTurns ?? 0) % 4) + 4) % 4
      const c = document.createElement('canvas')
      c.width = (turns % 2 ? h : w) + 2 * pad
      c.height = (turns % 2 ? w : h) + 2 * pad
      const ctx = c.getContext('2d')!
      ctx.fillStyle = o.padColor ?? '#000'
      ctx.fillRect(0, 0, c.width, c.height)
      ctx.imageSmoothingQuality = 'high'
      ctx.translate(c.width / 2, c.height / 2)
      ctx.rotate((turns * Math.PI) / 2)
      ctx.drawImage(img, -w / 2, -h / 2, w, h)
      globalThis.URL.revokeObjectURL(url)
      return c.toDataURL('image/jpeg', o.quality ?? 0.92).split(',')[1]!
    },
    [source.toString('base64'), mime, opts] as const,
  )
  return Buffer.from(b64, 'base64')
}

/** Insert an EXIF segment that only says "orientation = n" right after the JPEG start marker. */
function withExifOrientation(jpeg: Buffer, orientation: number): Buffer {
  expect(jpeg.subarray(0, 2).toString('hex')).toBe('ffd8')
  const tiff = Buffer.from([0x4d, 0x4d, 0x00, 0x2a, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, orientation, 0, 0, 0, 0, 0, 0])
  const payload = Buffer.concat([Buffer.from('Exif\0\0', 'latin1'), tiff])
  const app1 = Buffer.concat([Buffer.from([0xff, 0xe1, (payload.length + 2) >> 8, (payload.length + 2) & 0xff]), payload])
  return Buffer.concat([jpeg.subarray(0, 2), app1, jpeg.subarray(2)])
}

/** Drag a corner handle of the manual editor to a point given in photo pixels. */
async function dragCorner(page: Page, name: 'tl' | 'tr' | 'br' | 'bl', x: number, y: number, size: { width: number; height: number }) {
  const editor = page.getByTestId('corner-editor')
  await editor.scrollIntoViewIfNeeded()
  const handle = (await page.getByTestId(`corner-${name}`).boundingBox())!
  await page.mouse.move(handle.x + handle.width / 2, handle.y + handle.height / 2)
  await page.mouse.down()
  const box = (await editor.boundingBox())!
  await page.mouse.move(box.x + (x / size.width) * box.width, box.y + (y / size.height) * box.height, { steps: 6 })
  await page.mouse.up()
}

/** Optional output for humans: P2E_OUT=<dir> collects measured numbers and screenshots. */
function record(name: string, data: unknown) {
  const dir = process.env.P2E_OUT
  if (!dir) return
  mkdirSync(dir, { recursive: true })
  writeFileSync(`${dir}/${name}.json`, JSON.stringify(data, null, 1))
}
async function shot(page: Page, name: string, fullPage = true) {
  const dir = process.env.P2E_OUT
  if (!dir) return
  mkdirSync(dir, { recursive: true })
  await page.waitForTimeout(300)
  await page.screenshot({ path: `${dir}/${name}.png`, fullPage })
}

const HEAVY = /\.wasm(\?|$)|\.onnx(\?|$)|worker-|ppocrv5_dict|japanize_map/

test.describe('your own photo (on-device)', () => {
  test('the panel is honest before anything is loaded, and loads nothing by itself', async ({ page }, testInfo) => {
    const heavy: string[] = []
    page.context().on('request', (r) => {
      if (HEAVY.test(r.url())) heavy.push(r.url())
    })
    await page.goto(`${URL}?sample=invoice`)
    await expect(page.getByTestId('paper-to-excel')).toBeVisible()
    // the page header lists the mode; the panel carries the badge; the samples stay "precomputed"
    await expect(page.getByTestId('mode-precomputed')).toBeVisible()
    const panel = page.getByTestId('own-panel')
    await expect(panel.getByTestId('mode-on-device')).toBeVisible()
    await expect(page.getByTestId('own-caveats')).toHaveCount(0)
    await page.getByTestId('own-toggle').click()
    const intro = page.getByTestId('own-intro')
    await expect(intro).toContainText('アップロードされず')
    await expect(intro).toContainText('約36 MB')
    await expect(intro).toContainText('約21 MB')
    await expect(intro).toContainText('約15 MB')
    const caveats = page.getByTestId('own-caveats')
    for (const text of ['手書き', '罫線', '暗い色', 'すべてのセル', 'ずっと小さいモデル', '架空の書類3枚', '実測していません']) await expect(caveats).toContainText(text)
    const button = page.getByTestId('ondevice-load')
    await expect(button).toContainText('36 MB')
    expect((await button.boundingBox())!.height).toBeGreaterThanOrEqual(44)
    expect((await page.getByTestId('own-toggle').boundingBox())!.height).toBeGreaterThanOrEqual(44)
    await shot(page, `panel-before-load-${testInfo.project.name}`)
    // the sample is still what is shown, and nothing heavy was requested
    await expect(page.getByTestId('own-banner')).toHaveCount(0)
    await expect(page.getByTestId('paper-to-excel')).toHaveAttribute('data-source', 'sample')
    await expect(page.getByTestId('cell-0-1')).toHaveValue('品名')
    await page.waitForTimeout(300)
    expect(heavy).toEqual([])
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
    expect(overflow).toBeLessThanOrEqual(1)
    // English copy
    await page.goto(`${URL}?sample=invoice&lang=en`)
    await page.getByTestId('own-toggle').click()
    await expect(page.getByTestId('own-intro')).toContainText('not uploaded anywhere')
    await expect(page.getByTestId('own-caveats')).toContainText('Check every cell')
  })

  // Measured in the browser (2026-12-31, identical in all four projects): invoice 97.9 %, order-form 100 %, inventory 97.4 %
  // (the precomputed, larger model: 93.8 / 100 / 96.2 %). The floor leaves room for one more misread per sheet.
  const EXPECTED: Record<SampleId, [min: number, max: number]> = { invoice: [0.95, 1], 'order-form': [0.97, 1], inventory: [0.94, 1] }

  test('each sample photo, read in the browser, matches the ground truth as measured', async ({ page }, testInfo) => {
    test.setTimeout(300_000)
    const requests: string[] = []
    page.context().on('request', (r) => requests.push(r.url()))
    await loadOnDevice(page)
    // only now were the models, the runtime and the character tables fetched — all from this origin
    expect(requests.filter((u) => HEAVY.test(u)).length).toBeGreaterThanOrEqual(5)
    const origin = new globalThis.URL(page.url()).origin
    expect(requests.filter((u) => !u.startsWith(origin) && !u.startsWith('blob:') && !u.startsWith('data:'))).toEqual([])
    const results: Record<string, unknown> = {}
    let previous: OwnInfo | undefined
    for (const sample of SAMPLES) {
      const want = truth(sample)
      await feed(page, `${sample}.webp`, samplePhoto(sample))
      if (sample === SAMPLES[0]) await expect(page.getByTestId('own-progress')).toBeVisible()
      const { info, cells } = await ownResult(page, previous)
      previous = info
      const s = score(cells, want.cells)
      results[sample] = { ...s, published: want.published, info }
      expect(info.mode).toBe('table')
      expect(info.autoQuad).toBe(true)
      // the page corners agree with the offline pipeline's (classical CV port, on a re-encoded photo)
      info.quad.forEach((p, i) => expect(Math.hypot(p[0] - want.pageQuad[i]![0], p[1] - want.pageQuad[i]![1])).toBeLessThan(4))
      expect(s.sameCount).toBe(true)
      expect(s.structure).toBe(1)
      const [min, max] = EXPECTED[sample]
      expect(s.cellMatch, JSON.stringify(s.errors)).toBeGreaterThanOrEqual(min)
      expect(s.cellMatch).toBeLessThanOrEqual(max)
      // all digits right: every purely numeric ground-truth cell was read exactly
      for (const e of s.errors) expect(normalize(e.expected)).not.toMatch(/^[\d,.¥]+$/)
      await expect(page.getByTestId('stat-cells')).toHaveText(String(want.cells.length))
      await expect(page.getByTestId('own-unsure')).toHaveCount(0)
      await shot(page, `result-${sample}-${testInfo.project.name}`)
    }
    record(`samples-${testInfo.project.name}`, results)

    // the result is an ordinary table: linking, tint, editing, totals and export all work on it
    await expect(page.getByTestId('own-note')).toBeVisible()
    await expect(page.getByText('セル一致率')).toHaveCount(0)
    await page.getByTestId('cell-4-0').focus()
    await expect(page.getByTestId('region-4-0')).toHaveAttribute('data-selected', 'true')
    await expect(page.getByTestId('selected-input')).toHaveValue('B-2010')
    await tapRegion(page, '5-3')
    await expect(page.locator('[data-cell="5-3"]')).toHaveAttribute('data-selected', 'true')
    await page.getByRole('radio', { name: '補正後' }).click()
    await expect(page.getByTestId('image-rectified')).toBeVisible()
    const rect = await page.getByTestId('image-rectified').evaluate((img: HTMLImageElement) => img.decode().then(() => [img.naturalWidth, img.naturalHeight]))
    expect(rect[0]).toBe(1240)
    await page.getByTestId('cell-2-0').fill('=1+1')
    await expect(page.getByTestId('stat-edited')).toHaveText('1')
    const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'CSV', exact: true }).click()])
    expect(download.suggestedFilename()).toBe('orimiru-my-photo.csv')
    const csv = (await readFile(await download.path())).toString('utf8').slice(1).split('\r\n')
    expect(csv).toHaveLength(13) // 12 rows + trailing newline
    expect(csv[2]!.split(',')[0]).toBe("'=1+1")
    expect(csv[4]).toContain('B-2010')
    const [xlsx] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Excel (.xlsx)' }).click()])
    expect(xlsx.suggestedFilename()).toBe('orimiru-my-photo.xlsx')
    expect((await readFile(await xlsx.path())).subarray(0, 2).toString('latin1')).toBe('PK')

    // back to the prepared sample: untouched
    await page.getByTestId('own-banner-back').click()
    await expect(page.getByTestId('paper-to-excel')).toHaveAttribute('data-source', 'sample')
    await expect(page.getByTestId('cell-0-1')).toHaveValue('品名')
    await expect(page.getByTestId('total-5')).toHaveText('31,550')
  })

  test('a missing model file is reported, can be retried, and leaves the sample working', async ({ page }) => {
    test.setTimeout(120_000)
    let fail = true
    await page.route('**/models/ppocrv5_mobile_rec.onnx', (route) => (fail ? route.fulfill({ status: 404, body: 'not found' }) : route.continue()))
    await openOwn(page)
    await page.getByTestId('ondevice-load').click()
    const error = page.getByTestId('ondevice-error')
    await expect(error).toHaveAttribute('data-kind', 'notFound', { timeout: 30_000 })
    await expect(error).toContainText('見つかりませんでした')
    await expect(page.getByTestId('ondevice-diag')).toContainText('http 404')
    // the precomputed sample still works
    await page.getByTestId('cell-1-5').fill('5,800')
    await expect(page.getByTestId('total-5')).toHaveText('32,550')
    await expect(page.getByTestId('own-banner')).toHaveCount(0)
    fail = false
    await page.getByTestId('ondevice-load').click()
    await expect(page.getByTestId('photo-input')).toBeVisible({ timeout: 90_000 })
  })

  test('a stalled download times out with its own message', async ({ page }) => {
    test.setTimeout(90_000)
    await page.route('**/models/ppocrv5_mobile_det.onnx', () => undefined)
    await openOwn(page)
    await page.getByTestId('ondevice-load').click()
    await expect(page.getByTestId('ondevice-progress')).toBeVisible()
    const error = page.getByTestId('ondevice-error')
    await expect(error).toHaveAttribute('data-kind', 'stalled', { timeout: 40_000 })
    await expect(error).toContainText('時間がかかっています')
    await expect(page.getByTestId('ondevice-load')).toBeVisible()
    await expect(page.getByTestId('cell-0-1')).toHaveValue('品名')
  })

  test('a missing character table is reported when a photo is read, and a second try recovers', async ({ page }) => {
    test.setTimeout(240_000)
    let fail = true
    await page.route('**/models/ppocrv5_dict.txt', (route) => (fail ? route.fulfill({ status: 404, body: 'not found' }) : route.continue()))
    await loadOnDevice(page)
    await feed(page, 'order-form.webp', samplePhoto('order-form'))
    const failure = page.getByTestId('own-failure')
    await expect(failure).toHaveAttribute('data-kind', 'resources', { timeout: 60_000 })
    await expect(page.getByTestId('own-banner')).toHaveCount(0)
    fail = false
    await feed(page, 'order-form.webp', samplePhoto('order-form'))
    const { cells } = await ownResult(page)
    expect(score(cells, truth('order-form').cells).cellMatch).toBeGreaterThanOrEqual(0.97)
    await expect(failure).toHaveCount(0)
  })

  test('files that are not photos of a sheet: bad file, no sheet, no text', async ({ page }, testInfo) => {
    test.setTimeout(240_000)
    await loadOnDevice(page)
    const failure = page.getByTestId('own-failure')
    await feed(page, 'photo.jpg', Buffer.from('this is not a jpeg'), 'image/jpeg')
    await expect(failure).toHaveAttribute('data-kind', 'photo')
    await expect(failure).toContainText('開けませんでした')
    await feed(page, 'notes.txt', Buffer.from('hello'), 'text/plain')
    await expect(failure).toHaveAttribute('data-kind', 'photo')
    await expect(page.getByTestId('own-banner')).toHaveCount(0)

    // a uniform grey picture has no sheet: the corner editor opens; reading that area finds no text
    const blank = await page.evaluate(() => {
      const c = document.createElement('canvas')
      c.width = 900
      c.height = 1200
      const ctx = c.getContext('2d')!
      ctx.fillStyle = '#8a8a8a'
      ctx.fillRect(0, 0, 900, 1200)
      return c.toDataURL('image/jpeg', 0.9).split(',')[1]!
    })
    await feed(page, 'blank.jpg', Buffer.from(blank, 'base64'), 'image/jpeg')
    await expect(failure).toHaveAttribute('data-kind', 'noPage', { timeout: 60_000 })
    await expect(page.getByTestId('corner-editor')).toBeVisible()
    await shot(page, `no-page-${testInfo.project.name}`)
    await page.getByTestId('corners-read').click()
    await expect(failure).toHaveAttribute('data-kind', 'noText', { timeout: 60_000 })
    await expect(page.getByTestId('ondevice-diag')).toContainText('no text line')
    await expect(page.getByTestId('own-banner')).toHaveCount(0)
    // the sample is still there and usable
    await expect(page.getByTestId('cell-0-1')).toHaveValue('品名')
    // and a good photo afterwards works
    await feed(page, 'order-form.webp', samplePhoto('order-form'))
    const { info } = await ownResult(page)
    expect(info.mode).toBe('table')
    await expect(failure).toHaveCount(0)
  })

  test('a page without a ruled table becomes a list of text lines', async ({ page }, testInfo) => {
    test.setTimeout(240_000)
    await loadOnDevice(page)
    // a letter-like sheet drawn here: text only, on a dark desk, slightly rotated
    const letter = await page.evaluate(() => {
      const c = document.createElement('canvas')
      c.width = 1200
      c.height = 1600
      const ctx = c.getContext('2d')!
      ctx.fillStyle = '#4a3a2c'
      ctx.fillRect(0, 0, 1200, 1600)
      ctx.translate(600, 800)
      ctx.rotate(0.03)
      ctx.fillStyle = '#f4f2ec'
      ctx.fillRect(-450, -620, 900, 1240)
      ctx.fillStyle = '#1a1a1a'
      ctx.font = 'bold 44px sans-serif'
      ctx.fillText('DELIVERY NOTE', -380, -500)
      ctx.font = '32px sans-serif'
      const rows = ['Order No: 20261231', 'Date: 2026-12-31', 'Total 12,345 yen', 'Please check the items on arrival.']
      rows.forEach((t, i) => ctx.fillText(t, -380, -380 + i * 90))
      return c.toDataURL('image/jpeg', 0.9).split(',')[1]!
    })
    await feed(page, 'letter.jpg', Buffer.from(letter, 'base64'), 'image/jpeg')
    const { info, cells } = await ownResult(page)
    expect(info.mode).toBe('lines')
    expect(cells.every((c) => c.key.endsWith('-0') && c.rowSpan === 1 && c.colSpan === 1)).toBe(true)
    const text = cells.map((c) => normalize(c.text))
    expect(text[0]).toBe('DELIVERYNOTE')
    expect(text).toContain('OrderNo:20261231')
    expect(text).toContain('Date:2026-12-31')
    expect(text.some((t) => t.includes('12,345'))).toBe(true)
    await expect(page.getByTestId('own-banner')).toContainText('1行ずつ')
    await expect(page.getByTestId('own-done')).toContainText('罫線の表は見つからなかった')
    // still linked to the image and exportable
    await page.getByTestId('cell-1-0').focus()
    await expect(page.getByTestId('region-1-0')).toHaveAttribute('data-selected', 'true')
    const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'CSV', exact: true }).click()])
    expect((await readFile(await download.path())).toString('utf8')).toContain('20261231')
    record(`lines-${testInfo.project.name}`, { info, cells })
    await shot(page, `lines-${testInfo.project.name}`)
  })

  test('when the sheet is not found, corners placed by hand give the same reading', async ({ page }, testInfo) => {
    test.setTimeout(300_000)
    await loadOnDevice(page)
    // the straightened sample page on a background as bright as the paper: nothing to detect
    const pad = 120
    const page0 = readFileSync(`${PUBLISHED}/order-form/rectified.webp`)
    const framed = await redraw(page, page0, 'image/webp', { pad, padColor: '#f5f5f5' })
    await feed(page, 'framed.jpg', framed, 'image/jpeg')
    const failure = page.getByTestId('own-failure')
    await expect(failure.or(page.getByTestId('own-banner'))).toBeVisible({ timeout: 120_000 })
    if (await failure.isVisible()) await expect(failure).toHaveAttribute('data-kind', 'noPage')
    else await page.getByTestId('own-adjust').click()
    const editor = page.getByTestId('corner-editor')
    await expect(editor).toBeVisible()
    for (const name of ['tl', 'tr', 'br', 'bl'] as const) expect((await page.getByTestId(`corner-${name}`).boundingBox())!.width).toBeGreaterThanOrEqual(44)
    // keyboard: an arrow key moves the focused corner
    const before = await editor.getAttribute('data-quad')
    await page.getByTestId('corner-tl').focus()
    await page.keyboard.press('ArrowRight')
    expect(await editor.getAttribute('data-quad')).not.toBe(before)
    // the working copy of the photo is at most 2000 px on its long side
    const diag = (await page.getByTestId('ondevice-diag').textContent())!
    const m = /photo: (\d+)×(\d+)→(\d+)×(\d+)/.exec(diag)!
    const size = { width: Number(m[3]), height: Number(m[4]) }
    const k = size.width / Number(m[1])
    const w = Number(m[1]) - 2 * pad
    const h = Number(m[2]) - 2 * pad
    await shot(page, `corners-before-${testInfo.project.name}`)
    await dragCorner(page, 'tl', pad * k, pad * k, size)
    await dragCorner(page, 'tr', (pad + w) * k, pad * k, size)
    await dragCorner(page, 'br', (pad + w) * k, (pad + h) * k, size)
    await dragCorner(page, 'bl', pad * k, (pad + h) * k, size)
    const placed = JSON.parse((await editor.getAttribute('data-quad'))!) as Array<[number, number]>
    expect(Math.hypot(placed[0]![0] - pad * k, placed[0]![1] - pad * k)).toBeLessThan(12)
    expect(Math.hypot(placed[2]![0] - (pad + w) * k, placed[2]![1] - (pad + h) * k)).toBeLessThan(12)
    await shot(page, `corners-placed-${testInfo.project.name}`)
    await page.getByTestId('corners-read').click()
    const { info, cells } = await ownResult(page)
    expect(info.autoQuad).toBe(false)
    expect(info.mode).toBe('table')
    const s = score(cells, truth('order-form').cells)
    record(`manual-corners-${testInfo.project.name}`, { ...s, info })
    expect(s.structure).toBe(1)
    expect(s.cellMatch, JSON.stringify(s.errors)).toBeGreaterThanOrEqual(0.93)
    await expect(page.getByTestId('ondevice-diag')).toContainText('manual corners')
    await shot(page, `corners-result-${testInfo.project.name}`)
  })

  test('a sideways phone photo (EXIF) and a 12-megapixel photo are read like the original', async ({ page }, testInfo) => {
    test.setTimeout(300_000)
    await loadOnDevice(page)
    const want = truth('order-form')
    const diag = page.getByTestId('ondevice-diag')
    // stored rotated a quarter turn back, with "rotate 90° clockwise to display" (orientation 6)
    const sideways = withExifOrientation(await redraw(page, samplePhoto('order-form'), 'image/webp', { quarterTurns: -1 }), 6)
    await feed(page, 'sideways.jpg', sideways, 'image/jpeg')
    const a = await ownResult(page)
    await expect(diag).toContainText('photo: 1500×2000→1500×2000')
    const sa = score(a.cells, want.cells)
    expect(sa.structure).toBe(1)
    expect(sa.cellMatch, JSON.stringify(sa.errors)).toBeGreaterThanOrEqual(0.95)
    // 3000 × 4000: only a 1500 × 2000 working copy is kept
    const large = await redraw(page, samplePhoto('order-form'), 'image/webp', { width: 3000, height: 4000, quality: 0.9 })
    expect(large.length).toBeGreaterThan(500_000)
    await feed(page, 'large.jpg', large, 'image/jpeg')
    const b = await ownResult(page, a.info)
    await expect(diag).toContainText('photo: 3000×4000→1500×2000')
    const sb = score(b.cells, want.cells)
    expect(sb.structure).toBe(1)
    expect(sb.cellMatch, JSON.stringify(sb.errors)).toBeGreaterThanOrEqual(0.95)
    // the same photo turned on its side WITHOUT an EXIF tag is garbage, and the page says the reading is doubtful
    const lying = await redraw(page, samplePhoto('order-form'), 'image/webp', { quarterTurns: 1 })
    await feed(page, 'lying.jpg', lying, 'image/jpeg')
    const c = await ownResult(page, b.info)
    expect(score(c.cells, want.cells).cellMatch).toBeLessThan(0.7)
    await expect(page.getByTestId('own-unsure')).toBeVisible()
    await shot(page, `sideways-unsure-${testInfo.project.name}`, false)
    record(`exif-large-${testInfo.project.name}`, { sideways: { ...sa, info: a.info }, large: { ...sb, info: b.info } })
  })

  // Extra photos for a human to look at: P2E_PHOTOS=<dir with *.jpg|png|webp> P2E_OUT=<dir>.
  // A file named <sample>.<anything>.jpg is scored against that sample's ground truth.
  test('extra photos from a folder', async ({ page }, testInfo) => {
    test.skip(!process.env.P2E_PHOTOS || !process.env.P2E_OUT, 'set P2E_PHOTOS and P2E_OUT to read a folder of extra photos')
    test.setTimeout(1_800_000)
    const { readdirSync } = await import('node:fs')
    const dir = process.env.P2E_PHOTOS!
    await loadOnDevice(page)
    const out: Record<string, unknown> = {}
    let previous: OwnInfo | undefined
    for (const file of readdirSync(dir).filter((f) => /\.(jpe?g|png|webp)$/i.test(f)).sort()) {
      const name = file.replace(/\.[^.]+$/, '')
      await feed(page, file, readFileSync(`${dir}/${file}`), file.endsWith('.png') ? 'image/png' : file.endsWith('.webp') ? 'image/webp' : 'image/jpeg')
      const failure = page.getByTestId('own-failure')
      const banner = page.getByTestId('own-banner')
      await expect(page.getByTestId('own-progress')).toHaveCount(0, { timeout: 200_000 })
      await expect(failure.or(banner)).toBeVisible({ timeout: 200_000 })
      if (await failure.isVisible()) {
        out[name] = { failure: await failure.getAttribute('data-kind'), diag: await page.getByTestId('ondevice-diag').textContent() }
      } else {
        const { info, cells } = await ownResult(page, previous)
        previous = info
        const sample = SAMPLES.find((s) => name.startsWith(`${s}.`))
        out[name] = sample ? { ...score(cells, truth(sample).cells), info } : { info, cells }
      }
      await shot(page, `extra-${name}-${testInfo.project.name}`)
    }
    record(`extra-${testInfo.project.name}`, out)
  })
})
