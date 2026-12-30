import { describe, expect, it } from 'vitest'
import type { Grid, GridCell } from './cv'
import fixtures from './fixtures/cv-fixtures.json'
import { assignLinesToCells, buildLineList, buildTable, cellText, classifyRows, extractFields, looksNumeric, numericColumns, readingOrder, splitAcrossCells, type Box, type PageGeometry, type TextLine } from './structure'
import { tableSchema } from './types'

// Reference values: pipelines/paper-to-excel/postprocess.py through fixtures/make_cv_fixtures.py.

const S = fixtures.structure
const cells: GridCell[] = S.grid.map((c) => ({ row: c[0]!, col: c[1]!, rowSpan: c[2]!, colSpan: c[3]!, bbox: c.slice(4) as Box }))
const lines: TextLine[] = S.lines.map((l) => ({ text: l.text, score: l.score, bbox: [l.poly[0]![0]!, l.poly[0]![1]!, l.poly[2]![0]!, l.poly[2]![1]!] }))
const grid: Grid = { xs: S.xs, ys: S.ys, cells, bbox: S.gridBbox as Box }
const geo: PageGeometry = { photo: { width: 1500, height: 2000 }, rectified: { width: 900, height: 700 }, pageQuad: [[100, 100], [1000, 100], [1000, 800], [100, 800]], homography: [1, 0, -100, 0, 1, -100, 0, 0, 1] }
const EVAL = { cells: 0, cellAccuracyNormalized: 0, cellAccuracyStrict: 0, cerNormalized: 0, cerStrict: 0, structureMatch: 0 }

describe('text → cells matches the Python pipeline', () => {
  const a = assignLinesToCells(cells, lines, S.gridBbox)

  it('assigns lines to cells, and reports lines outside and across borders', () => {
    expect(a.outside.map((l) => lines.indexOf(l))).toEqual(S.outside)
    expect(a.straddling.map((l) => lines.indexOf(l))).toEqual(S.straddling)
    expect(a.straddling).toHaveLength(1)
  })

  it('cell text, confidence, row kinds, numeric columns, fields', () => {
    const got = cells.map((c, i) => ({ row: c.row, col: c.col, rowSpan: c.rowSpan, colSpan: c.colSpan, ...cellText(a.perCell[i]!), bbox: c.bbox }))
    expect(got).toEqual(S.cells)
    const kinds = classifyRows(5, got)
    expect(kinds).toEqual(S.rowKinds)
    expect(numericColumns(4, got, kinds)).toEqual(S.numericCols)
    expect(extractFields(a.outside)).toEqual(S.fields)
  })

  it.each(S.numeric)('looks numeric: %s → %s', (text, want) => {
    expect(looksNumeric(text as string)).toBe(want)
  })

  it('header detection stops at the first numeric row; a totals word or a span marks a summary row', () => {
    const c = (row: number, col: number, text: string, colSpan = 1) => ({ row, col, rowSpan: 1, colSpan, text })
    expect(classifyRows(3, [c(0, 0, '品名'), c(0, 1, '数量'), c(1, 0, 'ペン'), c(1, 1, '3'), c(2, 0, 'Total'), c(2, 1, '3')])).toEqual(['header', 'body', 'summary'])
    expect(classifyRows(2, [c(0, 0, '1'), c(0, 1, '2'), c(1, 0, 'x', 2)])).toEqual(['body', 'summary'])
    expect(classifyRows(2, [c(0, 0, ''), c(1, 0, 'a')])).toEqual(['body', 'body'])
  })
})

describe('table model for the page', () => {
  it('builds a table that the demo schema accepts, with photo coordinates through the inverse homography', () => {
    const a = assignLinesToCells(cells, lines, S.gridBbox)
    const t = buildTable(geo, grid, a.perCell, a.outside, 0.9)
    expect(tableSchema.safeParse({ ...t, evaluation: EVAL }).success).toBe(true)
    expect(t.table.nRows).toBe(5)
    expect(t.table.nCols).toBe(4)
    expect(t.table.rowKinds).toEqual(S.rowKinds)
    const first = t.table.cells[0]!
    expect(first.bbox).toEqual([100, 300, 180, 360])
    expect(first.quad).toEqual([[200, 400], [280, 400], [280, 460], [200, 460]])
    expect(t.table.cells.find((c) => c.row === 3 && c.col === 1)!.confidence).toBe(0.72)
    expect(t.table.cells.find((c) => c.row === 4 && c.col === 0)!.colSpan).toBe(3)
    expect(t.texts.map((x) => x.text)).toContain('請求書')
    expect(t.fields.map((f) => f.label)).toEqual(['発行日', '担当'])
  })

  it('without a grid: one row per line in reading order, still a valid table', () => {
    const mixed: TextLine[] = [
      { text: '右', score: 0.9, bbox: [300, 102, 360, 130] },
      { text: '二行目', score: 0.8, bbox: [20, 150, 200, 180] },
      { text: '左', score: 0.95, bbox: [20, 100, 80, 131] },
      { text: '件名: テスト', score: 0.99, bbox: [20, 200, 200, 230] },
    ]
    expect(readingOrder(mixed).map((l) => l.text)).toEqual(['左', '右', '二行目', '件名: テスト'])
    const t = buildLineList(geo, mixed, 0.9)!
    expect(tableSchema.safeParse({ ...t, evaluation: EVAL }).success).toBe(true)
    expect([t.table.nRows, t.table.nCols]).toEqual([4, 1])
    expect(t.table.cells.map((c) => c.text)).toEqual(['左', '右', '二行目', '件名: テスト'])
    expect(t.table.cells[1]!.bbox).toEqual([300, 102, 360, 130])
    expect(t.table.numericCols).toEqual([false])
    expect(t.fields).toEqual([{ label: '件名', value: 'テスト', line: 3 }])
    expect(buildLineList(geo, [], 0.9)).toBeNull()
  })

  it('a line across a cell border is cut at the border, clear of the ruled line', () => {
    const a = assignLinesToCells(cells, lines, S.gridBbox)
    const parts = splitAcrossCells(a.straddling[0]!, cells)
    expect(parts.map((p) => [cells[p.cell]!.row, cells[p.cell]!.col])).toEqual([[2, 1], [2, 2]])
    expect(parts[0]!.bbox).toEqual([400, 432, 517, 466])
    expect(parts[1]!.bbox).toEqual([523, 432, 637, 466])
    // a sliver of overlap is not worth a re-read
    expect(splitAcrossCells({ text: 'x', score: 1, bbox: [400, 432, 526, 466] }, cells)).toHaveLength(1)
  })
})
