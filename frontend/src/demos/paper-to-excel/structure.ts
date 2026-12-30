/**
 * Text lines → table cells → the demo's table model (`TableData` without an evaluation),
 * for the "your own photo" mode. Ports of the rule-based functions in
 * pipelines/paper-to-excel/postprocess.py (`assign_lines_to_cells`, `cell_text`,
 * `classify_rows`, `numeric_columns`, `extract_fields`), checked in structure.test.ts.
 */
import { invert3x3, mapPoint, roundHalfEven, type Grid, type GridCell, type Quad } from './cv'
import type { RowKind, TableData } from './types'

export type Box = [number, number, number, number]

export interface TextLine {
  text: string
  /** Mean probability of the recognised characters, 0–1. */
  score: number
  /** x0, y0, x1, y1 in rectified pixels. */
  bbox: Box
}

/** The demo's table model without the ground-truth comparison, which only the prepared samples have. */
export type OwnTable = Omit<TableData, 'evaluation'>

const overlap = (a0: number, a1: number, b0: number, b1: number) => Math.max(0, Math.min(a1, b1) - Math.max(a0, b0))

export interface Assignment {
  /** Lines per cell, in the order of `cells`. */
  perCell: TextLine[][]
  /** Lines outside the table. */
  outside: TextLine[]
  /** Lines whose box overlaps a second cell by more than 30 % (one detection across a cell border). */
  straddling: TextLine[]
}

/** Put each OCR line into the cell containing most of its box — port of `assign_lines_to_cells`. */
export function assignLinesToCells(cells: readonly GridCell[], lines: readonly TextLine[], gridBbox: readonly number[]): Assignment {
  const [gx0, gy0, gx1, gy1] = gridBbox as Box
  const perCell: TextLine[][] = cells.map(() => [])
  const outside: TextLine[] = []
  const straddling: TextLine[] = []
  for (const ln of lines) {
    const [x0, y0, x1, y1] = ln.bbox
    const cx = (x0 + x1) / 2
    const cy = (y0 + y1) / 2
    if (!(gx0 <= cx && cx <= gx1 && gy0 <= cy && cy <= gy1)) {
      outside.push(ln)
      continue
    }
    const area = Math.max((x1 - x0) * (y1 - y0), 1e-6)
    let best = -1
    let bestShare = 0
    let second = 0
    cells.forEach((cell, i) => {
      const share = (overlap(x0, x1, cell.bbox[0], cell.bbox[2]) * overlap(y0, y1, cell.bbox[1], cell.bbox[3])) / area
      if (share <= 0) return
      if (share > bestShare) {
        second = bestShare
        bestShare = share
        best = i
      } else if (share > second) second = share
    })
    if (best < 0) {
      outside.push(ln)
      continue
    }
    perCell[best]!.push(ln)
    if (second > 0.3) straddling.push(ln)
  }
  return { perCell, outside, straddling }
}

const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2
}

/** Join a cell's lines in reading order; confidence is the lowest line score — port of `cell_text`. */
export function cellText(lines: readonly TextLine[]): { text: string; confidence: number | null } {
  if (lines.length === 0) return { text: '', confidence: null }
  const band = Math.max(median(lines.map((l) => l.bbox[3] - l.bbox[1])) * 0.6, 1)
  const items = [...lines].sort((a, b) => roundHalfEven(a.bbox[1] / band) - roundHalfEven(b.bbox[1] / band) || a.bbox[0] - b.bbox[0])
  return {
    text: items
      .map((l) => l.text.trim())
      .join(' ')
      .trim(),
    confidence: Math.min(...items.map((l) => l.score)),
  }
}

/** All lines in reading order (rows of similar height, then left to right). */
export function readingOrder(lines: readonly TextLine[]): TextLine[] {
  if (lines.length === 0) return []
  const band = Math.max(median(lines.map((l) => l.bbox[3] - l.bbox[1])) * 0.6, 1)
  return [...lines].sort((a, b) => roundHalfEven((a.bbox[1] + a.bbox[3]) / 2 / band) - roundHalfEven((b.bbox[1] + b.bbox[3]) / 2 / band) || a.bbox[0] - b.bbox[0])
}

const NUM_RE = /^[-+−△▲]?[¥￥$]?\s*\d{1,3}(,\d{3})*(\.\d+)?\s*(円|個|本|枚|%)?$|^[-+−△▲]?[¥￥$]?\s*\d+(\.\d+)?\s*(円|個|本|枚|%)?$/
const SUMMARY_WORDS = ['合計', '小計', '総計', '消費税', '税込', '税抜', 'total', 'subtotal', 'tax']

export function looksNumeric(text: string): boolean {
  const t = text.normalize('NFKC').trim()
  return t !== '' && NUM_RE.test(t)
}

interface CellLike {
  row: number
  col: number
  rowSpan: number
  colSpan: number
  text: string
}

/** Label each row 'header', 'body' or 'summary' (a heuristic) — port of `classify_rows`. */
export function classifyRows(nRows: number, cells: readonly CellLike[]): RowKind[] {
  const byRow: CellLike[][] = Array.from({ length: nRows }, () => [])
  for (const c of cells) byRow[c.row]!.push(c)
  const kinds: RowKind[] = Array.from({ length: nRows }, () => 'body')
  let headerEnd = 0
  for (let r = 0; r < nRows; r++) {
    if (r > 0 && r >= headerEnd) break
    const row = byRow[r]!
    if (row.some((c) => looksNumeric(c.text)) || !row.some((c) => c.text)) break
    headerEnd = Math.max(headerEnd, r + 1, ...row.map((c) => c.row + c.rowSpan))
  }
  for (let r = 0; r < Math.min(headerEnd, nRows); r++) kinds[r] = 'header'
  for (let r = headerEnd; r < nRows; r++) {
    const row = [...byRow[r]!].sort((a, b) => a.col - b.col)
    const first = row.find((c) => c.text)?.text ?? ''
    const norm = first.normalize('NFKC').toLowerCase().replaceAll(' ', '')
    if (SUMMARY_WORDS.some((w) => norm.startsWith(w)) || row.some((c) => c.colSpan > 1)) kinds[r] = 'summary'
  }
  return kinds
}

/** A column is numeric when most of its non-empty body cells parse as numbers — port of `numeric_columns`. */
export function numericColumns(nCols: number, cells: readonly CellLike[], rowKinds: readonly RowKind[]): boolean[] {
  return Array.from({ length: nCols }, (_, col) => {
    const vals = cells.filter((c) => c.col === col && c.colSpan === 1 && rowKinds[c.row] === 'body' && c.text).map((c) => c.text)
    return vals.length > 0 && vals.filter(looksNumeric).length / vals.length >= 0.6
  })
}

const FIELD_RE = /^\s*([^:：]{1,12})[:：]\s*(.+?)\s*$/

/** 'label: value' pairs among the text outside the table — port of `extract_fields`. */
export function extractFields(lines: readonly { text: string }[]): Array<{ label: string; value: string; line: number }> {
  const out: Array<{ label: string; value: string; line: number }> = []
  lines.forEach((ln, i) => {
    const m = FIELD_RE.exec(ln.text)
    if (m) out.push({ label: m[1]!.trim(), value: m[2]!, line: i })
  })
  return out
}

/**
 * Where to re-read a line that was detected across a cell border: its box cut at the
 * borders of every cell it overlaps by more than `min` px, pulled in by `inset` px so the
 * ruled line itself is not read as a character.
 */
export function splitAcrossCells(line: TextLine, cells: readonly GridCell[], min = 8, inset = 3): Array<{ cell: number; bbox: Box }> {
  const [x0, y0, x1, y1] = line.bbox
  const parts: Array<{ cell: number; bbox: Box }> = []
  cells.forEach((c, i) => {
    if (overlap(x0, x1, c.bbox[0], c.bbox[2]) <= min || overlap(y0, y1, c.bbox[1], c.bbox[3]) <= min) return
    const bx0 = Math.max(x0, c.bbox[0] + inset)
    const bx1 = Math.min(x1, c.bbox[2] - inset)
    const by0 = Math.max(y0, c.bbox[1] + inset)
    const by1 = Math.min(y1, c.bbox[3] - inset)
    if (bx1 - bx0 >= 4 && by1 - by0 >= 4) parts.push({ cell: i, bbox: [bx0, by0, bx1, by1] })
  })
  return parts
}

const r1 = (v: number) => Math.round(v * 10) / 10
const r3 = (v: number) => Math.round(v * 1000) / 1000
const boxR1 = (b: readonly number[]): Box => [r1(b[0]!), r1(b[1]!), r1(b[2]!), r1(b[3]!)]

export interface PageGeometry {
  photo: { width: number; height: number }
  rectified: { width: number; height: number }
  pageQuad: Quad
  /** photo px → rectified px. */
  homography: number[]
}

function quadOnPhoto(hinv: readonly number[], b: readonly number[]): [[number, number], [number, number], [number, number], [number, number]] {
  const p = (x: number, y: number): [number, number] => {
    const [u, v] = mapPoint(hinv, x, y)
    return [r1(u), r1(v)]
  }
  return [p(b[0]!, b[1]!), p(b[2]!, b[1]!), p(b[2]!, b[3]!), p(b[0]!, b[3]!)]
}

function common(geo: PageGeometry, lowConfidence: number) {
  return {
    version: 1 as const,
    photo: geo.photo,
    rectified: geo.rectified,
    pageQuad: geo.pageQuad.map(([x, y]) => [r1(x), r1(y)]) as OwnTable['pageQuad'],
    homography: geo.homography,
    lowConfidence,
  }
}

/** The table model for a page with a ruled grid (same fields as the pipeline's table.json). */
export function buildTable(geo: PageGeometry, grid: Grid, perCell: readonly TextLine[][], outside: readonly TextLine[], lowConfidence: number): OwnTable {
  const hinv = invert3x3(geo.homography)
  const cells = grid.cells.map((c, i) => {
    const { text, confidence } = cellText(perCell[i] ?? [])
    return { row: c.row, col: c.col, rowSpan: c.rowSpan, colSpan: c.colSpan, text, confidence: confidence === null ? null : r3(confidence), bbox: boxR1(c.bbox), quad: quadOnPhoto(hinv, c.bbox) }
  })
  const nRows = grid.ys.length - 1
  const nCols = grid.xs.length - 1
  const rowKinds = classifyRows(nRows, cells)
  const texts = outside.map((l) => ({ text: l.text, confidence: r3(l.score), bbox: boxR1(l.bbox), quad: quadOnPhoto(hinv, l.bbox) }))
  return {
    ...common(geo, lowConfidence),
    table: { nRows, nCols, bbox: boxR1([grid.xs[0]!, grid.ys[0]!, grid.xs[nCols]!, grid.ys[nRows]!]), rowKinds, numericCols: numericColumns(nCols, cells, rowKinds), cells },
    texts,
    fields: extractFields(texts),
  }
}

/**
 * Fallback when the page has no ruled grid: one row per text line, in reading order, in a
 * single column — so the same editor, image linking and export still apply.
 */
export function buildLineList(geo: PageGeometry, lines: readonly TextLine[], lowConfidence: number): OwnTable | null {
  const ordered = readingOrder(lines)
  if (ordered.length === 0) return null
  const hinv = invert3x3(geo.homography)
  const cells = ordered.map((l, row) => ({ row, col: 0, rowSpan: 1, colSpan: 1, text: l.text, confidence: r3(l.score), bbox: boxR1(l.bbox), quad: quadOnPhoto(hinv, l.bbox) }))
  const x0 = Math.min(...cells.map((c) => c.bbox[0]))
  const y0 = Math.min(...cells.map((c) => c.bbox[1]))
  const x1 = Math.max(...cells.map((c) => c.bbox[2]))
  const y1 = Math.max(...cells.map((c) => c.bbox[3]))
  return {
    ...common(geo, lowConfidence),
    table: { nRows: cells.length, nCols: 1, bbox: [x0, y0, x1, y1], rowKinds: cells.map(() => 'body' as const), numericCols: [false], cells },
    texts: [],
    fields: extractFields(ordered),
  }
}
