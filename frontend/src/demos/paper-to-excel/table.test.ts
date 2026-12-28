import { describe, expect, it } from 'vitest'
import { cell } from './fixtures'
import { applyHomography, bboxToQuad, cellAt, cellKey, cellValue, columnTotals, formatNumber, isLowConfidence, parseNumber, pointInPolygon, toGrid } from './table'
import { manifestDataSchema, tableSchema } from './types'

describe('parseNumber', () => {
  it.each([
    ['1200', 1200],
    ['1,200', 1200],
    ['¥1,200', 1200],
    ['￥１，２００', 1200],
    ['１２００円', 1200],
    [' 3 , 155 ', 3155],
    ['12.5', 12.5],
    ['-30', -30],
    ['−30', -30],
    ['△500', -500],
    ['▲1,000', -1000],
    ['+7', 7],
    ['0', 0],
    ['$15', 15],
  ])('%s → %d', (text, n) => expect(parseNumber(text)).toBe(n))

  it.each(['', '   ', 'abc', 'A-1001', '10%', '1,2,a', '12本', '=1+1', '1-2', '2026年5月8日', '.5', '1.2.3', '--3', 'NaN', 'Infinity', '1e5'])(
    '%s is not a number',
    (text) => expect(parseNumber(text)).toBeNull(),
  )
})

describe('columnTotals', () => {
  const cells = [
    cell(0, 0, '品名'),
    cell(0, 1, '金額'),
    cell(1, 0, 'A'),
    cell(1, 1, '1,200'),
    cell(2, 0, 'B'),
    cell(2, 1, '¥300'),
    cell(3, 0, 'C'),
    cell(3, 1, ''),
    cell(4, 0, '合計'),
    cell(4, 1, '1,500'),
  ]
  const kinds = ['header', 'body', 'body', 'body', 'summary'] as const
  const numeric = [false, true]

  it('sums body rows of numeric columns only', () => {
    expect(columnTotals(cells, kinds, numeric, new Map())).toEqual([{ col: 1, sum: 1500, count: 2, skipped: 0 }])
  })
  it('follows edits and counts unreadable cells instead of adding them', () => {
    const edits = new Map([
      ['1-1', '２，０００'],
      ['3-1', 'abc'],
    ])
    expect(columnTotals(cells, kinds, numeric, edits)).toEqual([{ col: 1, sum: 2300, count: 2, skipped: 1 }])
  })
  it('ignores cells spanning columns and keeps cents exact', () => {
    const c = [cell(0, 0, '0.1'), cell(1, 0, '0.2'), cell(2, 0, '99', { colSpan: 2 })]
    expect(columnTotals(c, ['body', 'body', 'body'], [true, true], new Map())).toEqual([
      { col: 0, sum: 0.3, count: 2, skipped: 0 },
      { col: 1, sum: 0, count: 0, skipped: 0 },
    ])
  })
  it('does not add up a row-number column (1, 2, 3 …)', () => {
    const c = [cell(0, 0, '1'), cell(0, 1, '10'), cell(1, 0, '2'), cell(1, 1, '20'), cell(2, 0, '3'), cell(2, 1, '30')]
    const k = ['body', 'body', 'body'] as const
    expect(columnTotals(c, k, [true, true], new Map()).map((t) => t.col)).toEqual([1])
    // once it stops being a sequence it is a quantity again
    expect(columnTotals(c, k, [true, true], new Map([['1-0', '7']])).map((t) => [t.col, t.sum])).toEqual([
      [0, 11],
      [1, 60],
    ])
  })
  it('formats with thousands separators', () => {
    expect(formatNumber(31550)).toBe('31,550')
    expect(formatNumber(0.3)).toBe('0.3')
  })
})

describe('geometry', () => {
  const skewed = [
    [10, 10],
    [110, 30],
    [100, 130],
    [0, 100],
  ] as const
  it('point-in-polygon on a perspective-skewed quad', () => {
    expect(pointInPolygon(50, 60, skewed)).toBe(true)
    expect(pointInPolygon(105, 20, skewed)).toBe(false)
    expect(pointInPolygon(5, 5, skewed)).toBe(false)
    expect(pointInPolygon(200, 60, skewed)).toBe(false)
  })
  it('finds the cell under a point, or nothing between tables', () => {
    const cells = [cell(0, 0, 'a'), cell(0, 1, 'b'), cell(1, 0, 'wide', { colSpan: 2 })]
    expect(cellAt(150, 50, cells, (c) => c.quad)?.text).toBe('b')
    expect(cellAt(150, 150, cells, (c) => bboxToQuad(c.bbox))?.text).toBe('wide')
    expect(cellAt(500, 500, cells, (c) => c.quad)).toBeUndefined()
  })
  it('applies a row-major homography with perspective divide', () => {
    expect(applyHomography([1, 0, 5, 0, 1, -2, 0, 0, 1], 10, 10)).toEqual([15, 8])
    expect(applyHomography([2, 0, 0, 0, 2, 0, 0, 0, 2], 10, 4)).toEqual([10, 4])
  })
})

describe('grid and values', () => {
  it('lays cells out with nulls under spans', () => {
    const cells = [cell(0, 0, 'h', { rowSpan: 2 }), cell(0, 1, 'x'), cell(1, 1, 'y')]
    const g = toGrid(cells, 2, 2)
    expect(g[0]!.map((c) => c?.text)).toEqual(['h', 'x'])
    expect(g[1]!.map((c) => c?.text ?? null)).toEqual([null, 'y'])
  })
  it('prefers an edit, including an edit to empty', () => {
    const c = cell(2, 3, 'orig')
    expect(cellKey(c)).toBe('2-3')
    expect(cellValue(c, new Map())).toBe('orig')
    expect(cellValue(c, new Map([['2-3', '']]))).toBe('')
  })
  it('flags low confidence but never empty cells', () => {
    expect(isLowConfidence(cell(0, 0, 'a', { confidence: 0.5 }), 0.9)).toBe(true)
    expect(isLowConfidence(cell(0, 0, 'a', { confidence: 0.95 }), 0.9)).toBe(false)
    expect(isLowConfidence(cell(0, 0, ''), 0.9)).toBe(false)
  })
})

describe('schemas', () => {
  const base = {
    version: 1,
    photo: { width: 200, height: 200 },
    rectified: { width: 200, height: 200 },
    pageQuad: [
      [0, 0],
      [200, 0],
      [200, 200],
      [0, 200],
    ],
    homography: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    lowConfidence: 0.9,
    table: {
      nRows: 2,
      nCols: 2,
      bbox: [0, 0, 200, 200],
      rowKinds: ['header', 'body'],
      numericCols: [false, true],
      cells: [cell(0, 0, 'h', { colSpan: 2 }), cell(1, 0, 'a'), cell(1, 1, '1')],
    },
    texts: [],
    fields: [],
    evaluation: { cells: 3, cellAccuracyNormalized: 1, cellAccuracyStrict: 1, cerNormalized: 0, cerStrict: 0, structureMatch: 1 },
  }
  it('accepts a well-formed table', () => {
    expect(tableSchema.safeParse(base).success).toBe(true)
  })
  it('rejects overlapping cells, cells outside the grid and mismatched row kinds', () => {
    const overlap = { ...base, table: { ...base.table, cells: [...base.table.cells, cell(1, 1, 'dup')] } }
    expect(tableSchema.safeParse(overlap).success).toBe(false)
    const outside = { ...base, table: { ...base.table, cells: [cell(0, 0, 'h', { colSpan: 3 })] } }
    expect(tableSchema.safeParse(outside).success).toBe(false)
    expect(tableSchema.safeParse({ ...base, table: { ...base.table, rowKinds: ['header'] } }).success).toBe(false)
    expect(tableSchema.safeParse({ ...base, homography: [1, 2, 3] }).success).toBe(false)
  })
  it('validates manifest.data', () => {
    const ok = { kind: 'printed', rows: 2, cols: 2, cells: 3, lowConfidenceCells: 0, ocrSec: 1, evaluation: base.evaluation }
    expect(manifestDataSchema.safeParse(ok).success).toBe(true)
    expect(manifestDataSchema.safeParse({ ...ok, kind: 'real-handwriting' }).success).toBe(false)
    expect(manifestDataSchema.safeParse(undefined).success).toBe(false)
  })
})
