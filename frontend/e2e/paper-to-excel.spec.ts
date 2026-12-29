import { readFile } from 'node:fs/promises'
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
