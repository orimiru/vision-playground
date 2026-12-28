import type { RowKind, TableCell } from './types'

export type Point = readonly [number, number]

export function cellKey(c: { row: number; col: number }): string {
  return `${c.row}-${c.col}`
}

/** Current text of a cell: the visitor's edit if there is one, otherwise what the OCR read. */
export function cellValue(c: TableCell, edits: ReadonlyMap<string, string>): string {
  return edits.get(cellKey(c)) ?? c.text
}

/**
 * Tolerant number parsing for OCR'd / hand-typed amounts: "1,200", "¥1,200", "１，２００円",
 * "△500", "- 30". Returns null for anything that is not a plain number (e.g. "10%", "A-1001").
 */
export function parseNumber(text: string): number | null {
  let s = text.normalize('NFKC').replace(/\s+/g, '')
  if (!s) return null
  let sign = 1
  const m = /^([-+−‐–△▲])/.exec(s)
  if (m) {
    if (m[1] !== '+') sign = -1
    s = s.slice(1)
  }
  s = s.replace(/^[¥\\$]/, '').replace(/円$/, '')
  if (!/^\d[\d,]*(\.\d+)?$/.test(s)) return null
  const n = Number(s.replace(/,/g, ''))
  return Number.isFinite(n) ? sign * n : null
}

export interface ColumnTotal {
  col: number
  /** Sum of the body-row cells that parse as numbers. */
  sum: number
  /** Number of cells added up. */
  count: number
  /** Non-empty body cells that could not be read as a number (not included in the sum). */
  skipped: number
}

/**
 * Sum every numeric column over the body rows (header and summary rows are excluded, so a
 * printed "合計" row is not double counted). Cells spanning several columns are ignored, and
 * so is a column that just numbers the rows 1, 2, 3 ….
 */
export function columnTotals(
  cells: readonly TableCell[],
  rowKinds: readonly RowKind[],
  numericCols: readonly boolean[],
  edits: ReadonlyMap<string, string>,
): ColumnTotal[] {
  const totals = new Map<number, ColumnTotal>()
  numericCols.forEach((isNum, col) => {
    if (isNum) totals.set(col, { col, sum: 0, count: 0, skipped: 0 })
  })
  // A running number (1, 2, 3 …) is a row label, not a quantity: adding it up means nothing.
  for (const col of [...totals.keys()]) {
    const vals = cells
      .filter((c) => c.col === col && c.colSpan === 1 && rowKinds[c.row] === 'body')
      .sort((a, b) => a.row - b.row)
      .map((c) => cellValue(c, edits).trim())
      .filter(Boolean)
    if (vals.length >= 2 && vals.every((v, i) => parseNumber(v) === i + 1)) totals.delete(col)
  }
  for (const c of cells) {
    const t = totals.get(c.col)
    if (!t || c.colSpan !== 1 || rowKinds[c.row] !== 'body') continue
    const text = cellValue(c, edits)
    if (!text.trim()) continue
    const n = parseNumber(text)
    if (n === null) t.skipped++
    else {
      // add in integer hundredths to keep 0.1 + 0.2 style sums exact enough for money
      t.sum = Math.round((t.sum + n) * 100) / 100
      t.count++
    }
  }
  return [...totals.values()]
}

export function formatNumber(n: number): string {
  return n.toLocaleString('en-US', { maximumFractionDigits: 2 })
}

export function bboxToQuad(b: readonly [number, number, number, number]): Point[] {
  return [
    [b[0], b[1]],
    [b[2], b[1]],
    [b[2], b[3]],
    [b[0], b[3]],
  ]
}

/** Even-odd point-in-polygon test (works for the perspective-distorted cell quads). */
export function pointInPolygon(x: number, y: number, poly: readonly Point[]): boolean {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i]!
    const [xj, yj] = poly[j]!
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

/** Which cell is at image point (x, y)? `shape` gives each cell's outline in that image. */
export function cellAt<T>(x: number, y: number, cells: readonly T[], shape: (c: T) => readonly Point[]): T | undefined {
  return cells.find((c) => pointInPolygon(x, y, shape(c)))
}

/** Apply a 3x3 row-major homography to a point. */
export function applyHomography(h: readonly number[], x: number, y: number): Point {
  const w = h[6]! * x + h[7]! * y + h[8]!
  return [(h[0]! * x + h[1]! * y + h[2]!) / w, (h[3]! * x + h[4]! * y + h[5]!) / w]
}

/** Rows × columns of cells for rendering; positions covered by a span hold null. */
export function toGrid(cells: readonly TableCell[], nRows: number, nCols: number): (TableCell | null)[][] {
  const grid: (TableCell | null)[][] = Array.from({ length: nRows }, () => Array.from({ length: nCols }, () => null))
  for (const c of cells) grid[c.row]![c.col] = c
  return grid
}

export function isLowConfidence(c: TableCell, threshold: number): boolean {
  return c.confidence !== null && c.confidence < threshold
}
