import { z } from 'zod'

const point = z.tuple([z.number(), z.number()])
const bbox = z.tuple([z.number(), z.number(), z.number(), z.number()])
const quad = z.tuple([point, point, point, point])
const size = z.object({ width: z.number().positive(), height: z.number().positive() })

const cellSchema = z.object({
  row: z.number().int().nonnegative(),
  col: z.number().int().nonnegative(),
  rowSpan: z.number().int().positive(),
  colSpan: z.number().int().positive(),
  text: z.string(),
  /** Lowest recognition score of the text lines in the cell; null when the cell is empty. */
  confidence: z.number().min(0).max(1).nullable(),
  /** [x0, y0, x1, y1] in rectified-image pixels. */
  bbox,
  /** TL, TR, BR, BL in original-photo pixels. */
  quad,
})

const rowKind = z.enum(['header', 'body', 'summary'])

/** table.json — written by pipelines/paper-to-excel/pipeline.py (conventions in the manifest notes). */
export const tableSchema = z
  .object({
    version: z.literal(1),
    photo: size,
    rectified: size,
    pageQuad: quad,
    /** 3x3 row-major, photo px → rectified px. */
    homography: z.array(z.number()).length(9),
    lowConfidence: z.number().min(0).max(1),
    table: z.object({
      nRows: z.number().int().positive(),
      nCols: z.number().int().positive(),
      bbox,
      rowKinds: z.array(rowKind),
      numericCols: z.array(z.boolean()),
      cells: z.array(cellSchema).min(1),
    }),
    texts: z.array(z.object({ text: z.string(), confidence: z.number(), bbox, quad })),
    fields: z.array(z.object({ label: z.string(), value: z.string(), line: z.number().int() })),
    evaluation: z.object({
      cells: z.number().int(),
      cellAccuracyNormalized: z.number(),
      cellAccuracyStrict: z.number(),
      cerNormalized: z.number(),
      cerStrict: z.number(),
      structureMatch: z.number(),
    }),
  })
  .superRefine((t, ctx) => {
    const { nRows, nCols, rowKinds, numericCols, cells } = t.table
    if (rowKinds.length !== nRows) ctx.addIssue({ code: 'custom', message: 'rowKinds length must equal nRows' })
    if (numericCols.length !== nCols) ctx.addIssue({ code: 'custom', message: 'numericCols length must equal nCols' })
    const seen = new Set<number>()
    for (const c of cells) {
      if (c.row + c.rowSpan > nRows || c.col + c.colSpan > nCols) {
        ctx.addIssue({ code: 'custom', message: `cell r${c.row}c${c.col} lies outside the grid` })
        return
      }
      for (let r = c.row; r < c.row + c.rowSpan; r++)
        for (let k = c.col; k < c.col + c.colSpan; k++) {
          if (seen.has(r * nCols + k)) {
            ctx.addIssue({ code: 'custom', message: `cells overlap at r${r}c${k}` })
            return
          }
          seen.add(r * nCols + k)
        }
    }
  })

export type TableData = z.infer<typeof tableSchema>
export type TableCell = z.infer<typeof cellSchema>
export type RowKind = z.infer<typeof rowKind>

/** manifest.data — a small summary so the page can show facts before table.json arrives. */
export const manifestDataSchema = z.object({
  kind: z.enum(['printed', 'handwriting-style']),
  rows: z.number().int().positive(),
  cols: z.number().int().positive(),
  cells: z.number().int().positive(),
  lowConfidenceCells: z.number().int().nonnegative(),
  ocrSec: z.number().nonnegative(),
  evaluation: z.object({
    cellAccuracyNormalized: z.number(),
    cellAccuracyStrict: z.number(),
    cerNormalized: z.number(),
    cerStrict: z.number(),
    structureMatch: z.number(),
  }),
})
export type ManifestData = z.infer<typeof manifestDataSchema>
