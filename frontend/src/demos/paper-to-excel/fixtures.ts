import type { TableCell } from './types'

/** Test helper: a cell at (row, col) with a unit-square bbox/quad on a 100 px grid. */
export function cell(row: number, col: number, text: string, extra: Partial<TableCell> = {}): TableCell {
  const rowSpan = extra.rowSpan ?? 1
  const colSpan = extra.colSpan ?? 1
  const x0 = col * 100
  const y0 = row * 100
  const x1 = (col + colSpan) * 100
  const y1 = (row + rowSpan) * 100
  return {
    row,
    col,
    rowSpan,
    colSpan,
    text,
    confidence: text ? 0.99 : null,
    bbox: [x0, y0, x1, y1],
    quad: [
      [x0, y0],
      [x1, y0],
      [x1, y1],
      [x0, y1],
    ],
    ...extra,
  }
}
