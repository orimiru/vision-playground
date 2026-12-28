import { describe, expect, it } from 'vitest'
import { BOM, columnWidths, isFormulaLike, neutralizeForCsv, toCsv, toJson, toMatrix, toXlsxBlob, toXlsxRows } from './export'
import { cell } from './fixtures'

const DANGEROUS = [
  '=1+1',
  '=cmd|\' /C calc\'!A0',
  '+1+1',
  '-1+1',
  '-5',
  '@SUM(A1:A2)',
  '\t=1+1',
  '\r=1+1',
  '  =1+1',
  '\u3000=HYPERLINK("http://example.invalid","x")',
  ' \t =1',
  '＝1+1',
  '＋1',
  '－1',
  '＠SUM(1)',
  '=',
  '\n=1+1',
]
const SAFE = ['', 'abc', '1,200', '¥1,200', '100', 'a=b', 'A-1001', '10%', '請求書', "'=1+1", '(=1)', 'ー', '1+1', 'x@example.invalid']

describe('formula injection', () => {
  it.each(DANGEROUS)('flags %j', (v) => {
    expect(isFormulaLike(v)).toBe(true)
    expect(neutralizeForCsv(v)).toBe(`'${v}`)
  })
  it.each(SAFE)('leaves %j alone', (v) => {
    expect(isFormulaLike(v)).toBe(false)
    expect(neutralizeForCsv(v)).toBe(v)
  })
  it('never lets a parsed CSV field begin with a formula character', () => {
    const [dangerous, safe] = parseCsv(toCsv([DANGEROUS, SAFE]).slice(1))
    expect(dangerous).toEqual(DANGEROUS.map((v) => `'${v}`))
    expect(safe).toEqual(SAFE)
    for (const field of [...dangerous!, ...safe!]) expect(field.trimStart()).not.toMatch(/^[=+\-@＝＋－＠]/)
  })
})

/** Minimal RFC 4180 reader, to check what a spreadsheet would actually see in each field. */
function parseCsv(text: string): string[][] {
  const rows: string[][] = [[]]
  let field = ''
  let quoted = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"'
        i++
      } else if (ch === '"') quoted = false
      else field += ch
    } else if (ch === '"') quoted = true
    else if (ch === ',') {
      rows.at(-1)!.push(field)
      field = ''
    } else if (ch === '\r' && text[i + 1] === '\n') {
      rows.at(-1)!.push(field)
      field = ''
      rows.push([])
      i++
    } else field += ch
  }
  if (rows.at(-1)!.length === 0) rows.pop()
  return rows
}

describe('toCsv', () => {
  it('starts with a UTF-8 BOM and uses CRLF', () => {
    const csv = toCsv([
      ['品名', '金額'],
      ['りんご', '120'],
    ])
    expect(csv.charCodeAt(0)).toBe(0xfeff)
    expect(csv).toBe(`${BOM}品名,金額\r\nりんご,120\r\n`)
    expect([...new TextEncoder().encode(csv).slice(0, 3)]).toEqual([0xef, 0xbb, 0xbf])
  })
  it('quotes commas, quotes, newlines and outer spaces; doubles quotes', () => {
    const csv = toCsv([['1,200', 'say "hi"', 'two\nlines', ' padded ', 'plain', 'cr\rhere']])
    expect(csv).toBe(`${BOM}"1,200","say ""hi""","two\nlines"," padded ",plain,"cr\rhere"\r\n`)
  })
  it('quotes a neutralized value that also needs quoting', () => {
    expect(toCsv([['=SUM(1,2)', '=A1&"x"']])).toBe(`${BOM}"'=SUM(1,2)","'=A1&""x"""\r\n`)
  })
  it('keeps empty cells and row lengths', () => {
    expect(toCsv([['', 'a', ''], ['', '', '']])).toBe(`${BOM},a,\r\n,,\r\n`)
  })
})

describe('matrix / json', () => {
  const cells = [cell(0, 0, '数量', { colSpan: 2 }), cell(1, 0, '在庫'), cell(1, 1, '発注点'), cell(2, 0, '5'), cell(2, 1, '6')]
  it('puts merged-cell text in the top-left position and applies edits', () => {
    expect(toMatrix(cells, 3, 2, new Map([['2-1', '7']]))).toEqual([
      ['数量', ''],
      ['在庫', '発注点'],
      ['5', '7'],
    ])
  })
  it('exports JSON with both the edited and the recognised text', () => {
    const out = JSON.parse(toJson('s', cells, 3, 2, ['header', 'header', 'body'], new Map([['2-1', '7']])))
    expect(out.rows[2]).toEqual(['5', '7'])
    const edited = out.cells.find((c: { row: number; col: number }) => c.row === 2 && c.col === 1)
    expect(edited).toMatchObject({ text: '7', recognizedText: '6', edited: true })
    expect(out.cells.filter((c: { edited: boolean }) => c.edited)).toHaveLength(1)
  })
  it('estimates column widths, full-width characters counting double', () => {
    expect(columnWidths([['ab', '請求書です']], 2)).toEqual([{ width: 6 }, { width: 12 }])
  })
})

describe('toXlsxRows', () => {
  const kinds = ['header', 'body', 'body', 'summary'] as const
  const numeric = [false, true]
  const cells = [
    cell(0, 0, '品名'),
    cell(0, 1, '金額'),
    cell(1, 0, '=1+1'),
    cell(1, 1, '1,200'),
    cell(2, 0, '@x'),
    cell(2, 1, '=2*3'),
    cell(3, 0, '合計', { colSpan: 1 }),
    cell(3, 1, '-5'),
  ]
  const rows = toXlsxRows(cells, 4, 2, kinds, numeric, new Map())

  it('writes only String or Number cells — never a formula', () => {
    for (const c of rows.flat()) {
      expect(c).not.toBeNull()
      expect([String, Number]).toContain(c!.type)
      expect(c).not.toHaveProperty('formula')
      expect(typeof c!.value).toBe(c!.type === Number ? 'number' : 'string')
    }
  })
  it('keeps formula-looking text as inert strings, even in a numeric column', () => {
    expect(rows[1]![0]).toMatchObject({ value: '=1+1', type: String })
    expect(rows[2]![0]).toMatchObject({ value: '@x', type: String })
    expect(rows[2]![1]).toMatchObject({ value: '=2*3', type: String })
  })
  it('turns parsable numeric-column cells into numbers, but not header text', () => {
    expect(rows[1]![1]).toMatchObject({ value: 1200, type: Number, format: '#,##0' })
    expect(rows[3]![1]).toMatchObject({ value: -5, type: Number })
    expect(rows[0]![1]).toMatchObject({ value: '金額', type: String, fontWeight: 'bold' })
  })
  it('carries spans and leaves covered positions null', () => {
    const merged = toXlsxRows([cell(0, 0, 'h', { colSpan: 2, rowSpan: 2 }), cell(2, 0, 'a'), cell(2, 1, 'b')], 3, 2, ['header', 'header', 'body'], [false, false], new Map())
    expect(merged[0]![0]).toMatchObject({ columnSpan: 2, rowSpan: 2 })
    expect(merged[0]![1]).toBeNull()
    expect(merged[1]).toEqual([null, null])
  })
  it('produces a real .xlsx (zip) without any formula element', async () => {
    const blob = await toXlsxBlob(rows, columnWidths(toMatrix(cells, 4, 2, new Map()), 2), 'test')
    const bytes = new Uint8Array(await blob.arrayBuffer())
    expect([...bytes.slice(0, 4)]).toEqual([0x50, 0x4b, 0x03, 0x04]) // "PK\x03\x04"
    const { unzipSync, strFromU8 } = await import('fflate')
    const files = unzipSync(bytes)
    const sheet = strFromU8(files['xl/worksheets/sheet1.xml']!)
    expect(sheet).not.toMatch(/<f[ >]/)
    const all = Object.values(files).map((f) => strFromU8(f)).join('')
    expect(all).toContain('=1+1')
  })
})
