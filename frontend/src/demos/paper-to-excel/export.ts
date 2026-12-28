import type { Row } from 'write-excel-file/browser'
import { cellKey, cellValue, parseNumber, toGrid } from './table'
import type { RowKind, TableCell } from './types'

/**
 * Spreadsheet formula injection ("CSV injection"): a cell that starts with = + - @ (or a
 * tab / carriage return) is executed as a formula by Excel, LibreOffice and Google Sheets
 * when the file is opened — and OCR'd or typed text is untrusted input. Full-width forms
 * are included because Japanese Excel accepts them as formula starters too.
 */
const FORMULA_START = /^[\s\u3000]*[=+\-@\t\r＝＋－＠]/

export function isFormulaLike(text: string): boolean {
  return FORMULA_START.test(text)
}

/** For CSV: prefix a single quote so the spreadsheet shows the cell as text. */
export function neutralizeForCsv(text: string): string {
  return isFormulaLike(text) ? `'${text}` : text
}

function csvField(text: string): string {
  const v = neutralizeForCsv(text)
  return /[",\r\n]|^\s|\s$/.test(v) ? `"${v.replace(/"/g, '""')}"` : v
}

/** Text of every grid position; positions covered by a merged cell are empty strings. */
export function toMatrix(cells: readonly TableCell[], nRows: number, nCols: number, edits: ReadonlyMap<string, string>): string[][] {
  return toGrid(cells, nRows, nCols).map((row) => row.map((c) => (c ? cellValue(c, edits) : '')))
}

export const BOM = '\uFEFF'

/** RFC 4180 CSV (CRLF), UTF-8 with BOM so Excel opens Japanese text correctly. */
export function toCsv(matrix: readonly (readonly string[])[]): string {
  return BOM + matrix.map((row) => row.map(csvField).join(',')).join('\r\n') + '\r\n'
}

export interface XlsxCell {
  value: string | number
  type: StringConstructor | NumberConstructor
  columnSpan?: number
  rowSpan?: number
  fontWeight?: 'bold'
  align?: 'left' | 'center' | 'right'
  format?: string
  backgroundColor?: string
}

/**
 * Sheet rows for write-excel-file. Every cell is a typed String or Number — a 'Formula' cell
 * is never produced, so "=1+1" arrives in Excel as inert text. Cells of numeric columns
 * that parse as a number become real numbers (so Excel can add them up); a number cell
 * cannot carry a formula either.
 */
export function toXlsxRows(
  cells: readonly TableCell[],
  nRows: number,
  nCols: number,
  rowKinds: readonly RowKind[],
  numericCols: readonly boolean[],
  edits: ReadonlyMap<string, string>,
): (XlsxCell | null)[][] {
  return toGrid(cells, nRows, nCols).map((row, r) =>
    row.map((c) => {
      if (!c) return null
      const text = cellValue(c, edits)
      const kind = rowKinds[r]
      const lastCol = c.col + c.colSpan - 1
      const n = kind !== 'header' && numericCols[lastCol] && c.colSpan === 1 ? parseNumber(text) : null
      const cell: XlsxCell =
        n !== null
          ? { value: n, type: Number, format: Number.isInteger(n) ? '#,##0' : '#,##0.00', align: 'right' }
          : { value: text, type: String }
      if (c.colSpan > 1) cell.columnSpan = c.colSpan
      if (c.rowSpan > 1) cell.rowSpan = c.rowSpan
      if (kind === 'header') {
        cell.fontWeight = 'bold'
        cell.align = 'center'
        cell.backgroundColor = '#E8EAEE'
      } else if (kind === 'summary') cell.fontWeight = 'bold'
      return cell
    }),
  )
}

/** Rough column widths (in characters) from the longest text in each column. */
export function columnWidths(matrix: readonly (readonly string[])[], nCols: number): { width: number }[] {
  return Array.from({ length: nCols }, (_, c) => {
    let w = 6
    for (const row of matrix) {
      let len = 0
      // full-width characters take about two columns
      for (const ch of row[c] ?? '') len += ch.charCodeAt(0) > 0xff ? 2 : 1
      w = Math.max(w, len + 2)
    }
    return { width: Math.min(w, 48) }
  })
}

export async function toXlsxBlob(rows: (XlsxCell | null)[][], widths: { width: number }[], sheet: string): Promise<Blob> {
  const { default: writeXlsxFile } = await import('write-excel-file/browser')
  // worker:false → no blob: worker, so it also works under a strict Content-Security-Policy
  return writeXlsxFile(rows as Row[], { sheet, columns: widths }, { worker: false }).toBlob()
}

export function toJson(
  sampleId: string,
  cells: readonly TableCell[],
  nRows: number,
  nCols: number,
  rowKinds: readonly RowKind[],
  edits: ReadonlyMap<string, string>,
): string {
  return JSON.stringify(
    {
      source: 'Orimiru Paper to Excel',
      sample: sampleId,
      nRows,
      nCols,
      rowKinds,
      rows: toMatrix(cells, nRows, nCols, edits),
      cells: cells.map((c) => ({
        row: c.row,
        col: c.col,
        rowSpan: c.rowSpan,
        colSpan: c.colSpan,
        text: cellValue(c, edits),
        recognizedText: c.text,
        confidence: c.confidence,
        edited: edits.has(cellKey(c)) && edits.get(cellKey(c)) !== c.text,
      })),
    },
    null,
    2,
  )
}
