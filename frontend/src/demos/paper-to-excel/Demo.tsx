import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { DownloadButton, ResetButton, Segmented, Stat } from '@/components/Controls'
import { ImageStage } from '@/components/ImageStage'
import { InferenceModeBadge } from '@/components/InferenceModeBadge'
import { ErrorState, LoadingState } from '@/components/States'
import { AssetError, fetchJson } from '@/lib/assets'
import type { DemoProps } from '@/types/demo'
import { columnWidths, toCsv, toJson, toMatrix, toXlsxBlob, toXlsxRows } from './export'
import { bboxToQuad, cellAt, cellKey, cellValue, columnTotals, formatNumber, isLowConfidence, toGrid, type Point } from './table'
import OwnPhotoPanel, { type OwnResult } from './OwnPhotoPanel'
import type { OwnTable } from './structure'
import { manifestDataSchema, tableSchema, type TableCell, type TableData } from './types'

type View = 'photo' | 'rectified'
type Load = { state: 'loading' } | { state: 'error'; detail: string } | { state: 'ready'; table: TableData }

const K = 'demos.paper-to-excel.ui'
const XLSX_MIME = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'

function displayWidth(s: string): number {
  let w = 0
  for (const ch of s) w += ch.charCodeAt(0) > 0xff ? 2 : 1
  return w
}

/** Name used for the files exported from the visitor's own photo. */
const OWN_PHOTO_ID = 'my-photo'
/** Share of low-confidence cells (among cells with text) from which an on-device reading is flagged as doubtful as a whole. */
const UNSURE_SHARE = 0.3

export default function Demo(props: DemoProps) {
  // the visitor's own photo, read on this device; null = a prepared sample is shown
  const [own, setOwn] = useState<OwnResult | null>(null)
  return (
    <div className="flex flex-col gap-4">
      <OwnPhotoPanel result={own} onResult={setOwn} />
      {own ? (
        <Workbench key={`own-${own.id}`} table={own.table} sampleId={OWN_PHOTO_ID} photoUrl={own.photoUrl} rectifiedUrl={own.rectifiedUrl} handwritingStyle={false} own={own} onBack={() => setOwn(null)} />
      ) : (
        <SampleView {...props} />
      )}
    </div>
  )
}

function SampleView({ manifest, assetBase }: DemoProps) {
  const { t } = useTranslation()
  // Results are tagged with the request they belong to, so a retry or a new sample shows
  // "loading" again without resetting state inside the effect.
  const [result, setResult] = useState<{ key: string; load: Load } | null>(null)
  const [attempt, setAttempt] = useState(0)
  const tablePath = manifest?.assets.table?.path
  const requestKey = `${assetBase}${tablePath ?? ''}#${attempt}`

  useEffect(() => {
    if (!tablePath) return
    const ac = new AbortController()
    fetchJson(assetBase + tablePath, ac.signal)
      .then((raw) => {
        const r = tableSchema.safeParse(raw)
        if (!r.success) throw new Error(`table.json: ${r.error.issues[0]?.message ?? 'invalid'}`)
        setResult({ key: requestKey, load: { state: 'ready', table: r.data } })
      })
      .catch((e: unknown) => {
        if (ac.signal.aborted) return
        const detail = e instanceof AssetError ? `${e.message} (${e.url})` : e instanceof Error ? e.message : String(e)
        setResult({ key: requestKey, load: { state: 'error', detail } })
      })
    return () => ac.abort()
  }, [assetBase, tablePath, requestKey])

  if (!manifest) return null
  const summary = manifestDataSchema.safeParse(manifest.data)
  const photo = manifest.assets.photo
  const rectified = manifest.assets.rectified
  if (!summary.success || !photo || !rectified || !tablePath) return <ErrorState detail={t(`${K}.badManifest`)} />
  const load: Load = result?.key === requestKey ? result.load : { state: 'loading' }
  if (load.state === 'loading') return <LoadingState />
  if (load.state === 'error') return <ErrorState detail={load.detail} onRetry={() => setAttempt((n) => n + 1)} />
  return (
    <Workbench
      table={load.table}
      sampleId={manifest.sampleId}
      photoUrl={assetBase + photo.path}
      rectifiedUrl={assetBase + rectified.path}
      handwritingStyle={summary.data.kind === 'handwriting-style'}
    />
  )
}

function Workbench({
  table,
  sampleId,
  photoUrl,
  rectifiedUrl,
  handwritingStyle,
  own,
  onBack,
}: {
  /** A prepared sample (with its comparison against the ground truth) or the visitor's own page (without). */
  table: OwnTable & { evaluation?: TableData['evaluation'] }
  sampleId: string
  photoUrl: string
  rectifiedUrl: string
  handwritingStyle: boolean
  /** Set when the table was read on this device from the visitor's photo. */
  own?: OwnResult
  onBack?: () => void
}) {
  const { t } = useTranslation()
  const { cells, nRows, nCols, rowKinds, numericCols } = table.table
  const [view, setView] = useState<View>('photo')
  const [selected, setSelected] = useState<string | null>(null)
  const [edits, setEdits] = useState<ReadonlyMap<string, string>>(() => new Map())
  const [showConfidence, setShowConfidence] = useState(true)
  const scroller = useRef<HTMLDivElement>(null)
  const banner = useRef<HTMLDivElement>(null)
  // a fresh on-device result appears below a long panel: bring it into view
  useEffect(() => {
    banner.current?.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }, [])

  const grid = useMemo(() => toGrid(cells, nRows, nCols), [cells, nRows, nCols])
  const byKey = useMemo(() => new Map(cells.map((c) => [cellKey(c), c])), [cells])
  const totals = useMemo(() => columnTotals(cells, rowKinds, numericCols, edits), [cells, rowKinds, numericCols, edits])
  const lowCount = useMemo(() => cells.filter((c) => isLowConfidence(c, table.lowConfidence)).length, [cells, table.lowConfidence])
  const editedCount = useMemo(() => cells.filter((c) => edits.has(cellKey(c)) && edits.get(cellKey(c)) !== c.text).length, [cells, edits])
  // many doubtful cells = the whole reading is doubtful (blurred, dark or sideways photo)
  const unsure = !!own && lowCount >= UNSURE_SHARE * Math.max(1, cells.filter((c) => c.confidence !== null).length)
  const colSize = useMemo(
    () =>
      Array.from({ length: nCols }, (_, col) =>
        Math.min(24, Math.max(3, ...cells.filter((c) => c.col === col && c.colSpan === 1).map((c) => displayWidth(c.text)))),
      ),
    [cells, nCols],
  )

  const shape = useCallback((c: TableCell): readonly Point[] => (view === 'photo' ? c.quad : bboxToQuad(c.bbox)), [view])
  const image = view === 'photo' ? { url: photoUrl, ...table.photo } : { url: rectifiedUrl, ...table.rectified }
  const sel = selected ? byKey.get(selected) : undefined

  const setValue = (c: TableCell, value: string) =>
    setEdits((prev) => {
      const next = new Map(prev)
      if (value === c.text) next.delete(cellKey(c))
      else next.set(cellKey(c), value)
      return next
    })

  /** Bring a cell into view inside the table's own scroller, without scrolling the page. */
  const reveal = (key: string) => {
    const box = scroller.current
    const td = box?.querySelector<HTMLElement>(`[data-cell="${key}"]`)
    if (!box || !td) return
    const b = box.getBoundingClientRect()
    const r = td.getBoundingClientRect()
    if (r.left < b.left) box.scrollLeft += r.left - b.left - 8
    else if (r.right > b.right) box.scrollLeft += r.right - b.right + 8
    if (r.top < b.top) box.scrollTop += r.top - b.top - 8
    else if (r.bottom > b.bottom) box.scrollTop += r.bottom - b.bottom + 8
  }

  const onTap = (x: number, y: number) => {
    const hit = cellAt(x, y, cells, shape)
    setSelected(hit ? cellKey(hit) : null)
    if (hit) reveal(cellKey(hit))
  }

  const matrix = () => toMatrix(cells, nRows, nCols, edits)
  const labelCol = numericCols.findIndex((n) => !n)
  const position = (c: TableCell) => t(`${K}.position`, { row: c.row + 1, col: c.col + 1 })

  return (
    <div className="flex flex-col gap-4" data-testid="paper-to-excel" data-source={own ? 'own' : 'sample'}>
      {own && (
        <div
          className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl border border-line px-3 py-2.5"
          data-testid="own-banner"
          style={{ scrollMarginTop: '5rem' }}
          data-mode={own.mode}
          data-auto-quad={own.autoQuad}
          data-info={JSON.stringify(own.info)}
          data-unsure={unsure || undefined}
          ref={banner}
        >
          <InferenceModeBadge mode="on-device" />
          <div className="flex min-w-0 flex-1 basis-56 flex-col gap-1.5 text-sm leading-relaxed text-muted">
            <p>
              {t(`${K}.own.banner`)}
              {own.mode === 'lines' && ` ${t(`${K}.own.bannerLines`)}`}
            </p>
            {unsure && (
              <p className="text-warn" role="alert" data-testid="own-unsure">
                {t(`${K}.own.bannerUnsure`)}
              </p>
            )}
          </div>
          <button type="button" className="btn" onClick={onBack} data-testid="own-banner-back">
            {t(`${K}.own.backToSample`)}
          </button>
        </div>
      )}
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="flex min-w-0 flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Segmented<View>
              label={t(`${K}.viewLabel`)}
              value={view}
              onChange={setView}
              options={[
                { value: 'photo', label: t(`${K}.viewPhoto`) },
                { value: 'rectified', label: t(`${K}.viewRectified`) },
              ]}
            />
            <span className="text-xs text-faint">{t(`${K}.tapHint`)}</span>
          </div>
          <ImageStage width={image.width} height={image.height} onTap={onTap} label={t(`${K}.imageLabel`)} maxHeight="68dvh">
            <img src={image.url} alt="" draggable={false} data-testid={`image-${view}`} />
            <svg viewBox={`0 0 ${image.width} ${image.height}`} preserveAspectRatio="none" aria-hidden="true">
              {cells.map((c) => {
                const key = cellKey(c)
                const low = showConfidence && isLowConfidence(c, table.lowConfidence)
                const isSel = key === selected
                return (
                  <polygon
                    key={key}
                    data-testid={`region-${key}`}
                    data-selected={isSel || undefined}
                    data-low={low || undefined}
                    points={shape(c).map((p) => p.join(',')).join(' ')}
                    vectorEffect="non-scaling-stroke"
                    fill={isSel ? 'rgba(34,211,238,0.28)' : low ? 'rgba(251,191,36,0.3)' : 'transparent'}
                    stroke={isSel ? '#22d3ee' : low ? '#f59e0b' : 'rgba(34,211,238,0.35)'}
                    strokeWidth={isSel ? 3 : 1}
                  />
                )
              })}
            </svg>
          </ImageStage>

          <div className="card flex flex-col gap-2 p-3" data-testid="selected-panel">
            {sel ? (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                  <span className="font-medium" data-testid="selected-position">
                    {position(sel)}
                  </span>
                  <span className={`font-mono text-xs ${isLowConfidence(sel, table.lowConfidence) ? 'text-warn' : 'text-muted'}`}>
                    {sel.confidence === null ? t(`${K}.noText`) : t(`${K}.confidenceValue`, { pct: Math.round(sel.confidence * 100) })}
                  </span>
                </div>
                <input
                  type="text"
                  data-testid="selected-input"
                  aria-label={t(`${K}.editLabel`, { position: position(sel) })}
                  className="min-h-11 w-full rounded-lg border border-line-strong bg-ink px-3 text-base text-text"
                  value={cellValue(sel, edits)}
                  onChange={(e) => setValue(sel, e.target.value)}
                  autoComplete="off"
                  spellCheck={false}
                />
                {edits.has(cellKey(sel)) && (
                  <p className="text-xs text-faint">{t(`${K}.recognized`, { text: sel.text || t(`${K}.emptyCell`) })}</p>
                )}
              </>
            ) : (
              <p className="text-sm text-muted">{t(`${K}.selectedNone`)}</p>
            )}
          </div>
        </div>

        <div className="flex min-w-0 flex-col gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              className="btn"
              aria-pressed={showConfidence}
              data-testid="toggle-confidence"
              onClick={() => setShowConfidence((v) => !v)}
            >
              <span aria-hidden="true" className="h-2.5 w-2.5 rounded-sm bg-warn" />
              {t(`${K}.confidenceToggle`)}
            </button>
            <ResetButton
              onClick={() => {
                setEdits(new Map())
                setSelected(null)
              }}
              disabled={edits.size === 0}
            />
          </div>

          <div ref={scroller} className="stage max-h-[62dvh] overflow-auto" data-testid="table-scroller">
            <table className="w-max min-w-full border-collapse text-sm" aria-label={t(`${K}.tableLabel`)}>
              <tbody>
                {grid.map((row, r) => (
                  <tr key={r} data-kind={rowKinds[r]}>
                    {row.map((c) => {
                      if (!c) return null
                      const key = cellKey(c)
                      const low = showConfidence && isLowConfidence(c, table.lowConfidence)
                      const edited = edits.has(key)
                      const isSel = key === selected
                      const kind = rowKinds[r]
                      return (
                        <td
                          key={key}
                          rowSpan={c.rowSpan}
                          colSpan={c.colSpan}
                          data-cell={key}
                          data-selected={isSel || undefined}
                          data-low={low || undefined}
                          data-edited={edited || undefined}
                          className={`relative border border-line p-0 ${kind === 'header' ? 'bg-raised font-medium' : kind === 'summary' ? 'bg-surface font-medium' : ''} ${
                            low ? 'bg-warn/15' : ''
                          } ${isSel ? 'outline outline-2 -outline-offset-2 outline-accent' : ''}`}
                        >
                          <input
                            type="text"
                            data-testid={`cell-${key}`}
                            aria-label={position(c)}
                            style={c.colSpan === 1 ? { width: `${(colSize[c.col] ?? 4) * 0.56 + 1.3}em` } : undefined}
                            className={`block min-h-11 w-full min-w-full bg-transparent px-2 text-text focus:outline-none ${
                              kind === 'header' ? 'text-center' : c.colSpan === 1 && numericCols[c.col] ? 'text-right tabular-nums' : ''
                            } ${low ? 'pb-3' : ''}`}
                            value={cellValue(c, edits)}
                            onFocus={() => setSelected(key)}
                            onChange={(e) => setValue(c, e.target.value)}
                            autoComplete="off"
                            spellCheck={false}
                          />
                          {low && c.confidence !== null && (
                            <span className="pointer-events-none absolute bottom-0 left-1.5 font-mono text-[0.62rem] leading-4 text-warn">
                              {Math.round(c.confidence * 100)}%
                            </span>
                          )}
                          {edited && <span aria-hidden="true" className="pointer-events-none absolute right-1 top-1 h-1.5 w-1.5 rounded-full bg-accent" />}
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
              {totals.length > 0 && (
                <tfoot>
                  <tr className="bg-raised text-accent-soft" data-testid="totals-row">
                    {Array.from({ length: nCols }, (_, col) => {
                      const tot = totals.find((x) => x.col === col)
                      return (
                        <td key={col} className="border border-line px-2 py-2 text-right font-mono tabular-nums">
                          {tot ? (
                            <span data-testid={`total-${col}`} title={tot.skipped ? t(`${K}.skipped`, { count: tot.skipped }) : undefined}>
                              {formatNumber(tot.sum)}
                              {tot.skipped > 0 && <span className="ml-1 text-warn">*</span>}
                            </span>
                          ) : col === labelCol ? (
                            <span className="block text-left font-sans text-xs">{t(`${K}.totals`)}</span>
                          ) : null}
                        </td>
                      )
                    })}
                  </tr>
                </tfoot>
              )}
            </table>
          </div>
          {totals.some((x) => x.skipped > 0) && <p className="text-xs text-warn">{t(`${K}.skippedNote`)}</p>}

          <div className="flex flex-wrap gap-2" data-testid="downloads">
            <DownloadButton
              filename={`orimiru-${sampleId}.xlsx`}
              getBlob={async () => {
                const blob = await toXlsxBlob(toXlsxRows(cells, nRows, nCols, rowKinds, numericCols, edits), columnWidths(matrix(), nCols), sampleId)
                return blob.type ? blob : new Blob([blob], { type: XLSX_MIME })
              }}
            >
              {t(`${K}.downloadXlsx`)}
            </DownloadButton>
            <DownloadButton filename={`orimiru-${sampleId}.csv`} getBlob={() => new Blob([toCsv(matrix())], { type: 'text/csv;charset=utf-8' })}>
              {t(`${K}.downloadCsv`)}
            </DownloadButton>
            <DownloadButton
              filename={`orimiru-${sampleId}.json`}
              getBlob={() => new Blob([toJson(sampleId, cells, nRows, nCols, rowKinds, edits)], { type: 'application/json' })}
            >
              {t(`${K}.downloadJson`)}
            </DownloadButton>
          </div>
          <p className="text-xs text-faint">{t(`${K}.downloadNote`)}</p>
        </div>
      </div>

      <div className={`card grid grid-cols-2 gap-4 p-4 ${table.evaluation ? 'sm:grid-cols-4' : 'sm:grid-cols-3'}`}>
        <Stat label={t(`${K}.statCells`)} value={<span data-testid="stat-cells">{cells.length}</span>} />
        <Stat label={t(`${K}.statLow`)} value={<span data-testid="stat-low">{lowCount}</span>} />
        <Stat label={t(`${K}.statEdited`)} value={<span data-testid="stat-edited">{editedCount}</span>} />
        {table.evaluation && <Stat label={t(`${K}.statAccuracy`)} value={(table.evaluation.cellAccuracyNormalized * 100).toFixed(1)} unit="%" />}
      </div>
      {table.evaluation ? (
        <p className="text-xs text-faint">{t(`${K}.accuracyNote`, { cells: table.evaluation.cells, cer: (table.evaluation.cerNormalized * 100).toFixed(1) })}</p>
      ) : (
        <p className="text-xs leading-relaxed text-faint" data-testid="own-note">
          {t(`${K}.own.note`)}
        </p>
      )}
      {handwritingStyle && (
        <p className="rounded-lg border border-line-strong px-3 py-2 text-xs text-muted" data-testid="synthetic-note">
          {t(`${K}.syntheticHandwriting`)}
        </p>
      )}

      {table.fields.length > 0 && (
        <div className="card p-4">
          <p className="text-sm font-medium">{t(`${K}.fieldsTitle`)}</p>
          <dl className="mt-2 grid gap-x-6 gap-y-1 text-sm sm:grid-cols-[10rem_1fr]">
            {table.fields.map((f) => (
              <div key={f.line} className="contents">
                <dt className="text-faint">{f.label}</dt>
                <dd className="break-words">{f.value}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
    </div>
  )
}
