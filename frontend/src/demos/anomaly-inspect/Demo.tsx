import { useEffect, useMemo, useRef, useState } from 'react'
import { ParameterSlider, ResetButton, Segmented, Stat } from '@/components/Controls'
import { ImageStage } from '@/components/ImageStage'
import { ErrorBoundary, ErrorState, LoadingState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import { fetchBinary, fetchJson } from '@/lib/assets'
import { ManifestError, typedArrayFor } from '@/lib/manifest'
import type { DemoProps } from '@/types/demo'
import { AXIS_END, axisX, dotPlot, initialIndex, isFlagged, LINEAR_END, outcomeOf, paintHeat, polysToPath, tally, upsample, type Outcome } from './logic'
import OwnPhotosPanel from './OwnPhotosPanel'
import { itemsFileSchema, sampleDataSchema, type Item, type SampleData } from './types'

type View = 'heat' | 'answer' | 'photo'

interface Loaded {
  meta: SampleData
  items: Item[]
  all: { scores: number[]; defect: boolean[] }
  heat: Uint8Array
  /** At the default threshold at least 15 % of the defective products are missed. */
  hardAtDefault: boolean
}

const BIN = 2.5
const UP = 4 // heat maps are interpolated to 4× the patch grid before colouring
const PX = 3 // svg units per score point
const DOT = 6.6 // svg units per stacked dot

const OUTCOME_TONE: Record<Outcome, string> = {
  caught: 'text-positive',
  passed: 'text-positive',
  missed: 'text-warn',
  falseAlarm: 'text-warn',
}

function ScorePlot({ all, threshold, label }: { all: Loaded['all']; threshold: number; label: string }) {
  const dots = useMemo(() => dotPlot(all.scores, all.defect, BIN), [all])
  const maxScore = useMemo(() => all.scores.reduce((m, s) => Math.max(m, s), LINEAR_END), [all])
  const maxLevel = (defect: boolean) => dots.reduce((m, d) => (d.defect === defect ? Math.max(m, d.level + 1) : m), 1)
  const hDefect = maxLevel(true) * DOT + 6
  const hGood = maxLevel(false) * DOT + 6
  const plotH = hDefect + hGood + 4
  const width = AXIS_END * PX
  const tx = axisX(threshold, maxScore) * PX
  const ticks = [0, 50, 100, ...(maxScore > LINEAR_END + 5 ? [Math.round(maxScore)] : [])]
  return (
    <svg viewBox={`0 0 ${width} ${plotH + 14}`} className="w-full" role="img" aria-label={label} data-testid="score-plot">
      <rect x={tx} y={0} width={width - tx} height={plotH} className="fill-danger" opacity={0.1} />
      <line x1={0} x2={width} y1={hDefect} y2={hDefect} className="stroke-line-strong" strokeWidth={1} />
      <line x1={0} x2={width} y1={plotH - 1} y2={plotH - 1} className="stroke-line-strong" strokeWidth={1} />
      {dots.map((d, i) => (
        <circle key={i} cx={d.x * PX} cy={(d.defect ? hDefect : plotH - 1) - DOT / 2 - 1 - d.level * DOT} r={2.7} className={d.defect ? 'fill-warn' : 'fill-accent'} />
      ))}
      <line x1={tx} x2={tx} y1={0} y2={plotH} className="stroke-text" strokeWidth={1.5} />
      {ticks.map((v, i) => (
        <text key={v} x={axisX(v, maxScore) * PX} y={plotH + 11} fontSize={9} textAnchor={i === 0 ? 'start' : i === ticks.length - 1 ? 'end' : 'middle'} className="fill-faint font-mono">
          {v}
        </text>
      ))}
    </svg>
  )
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('anomaly-inspect')
  const lang = ui.lang.startsWith('ja') ? 'ja' : 'en'
  const [data, setData] = useState<Loaded | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [selected, setSelected] = useState(0)
  const [threshold, setThreshold] = useState(50)
  const [view, setView] = useState<View>('heat')
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const width = manifest?.conventions.imageWidth ?? 1
  const height = manifest?.conventions.imageHeight ?? 1

  useEffect(() => {
    if (!manifest) return
    const ac = new AbortController()
    setError(null)
    ;(async () => {
      const meta = sampleDataSchema.parse(manifest.data)
      const heatEntry = manifest.assets.heat
      const itemsEntry = manifest.assets.items
      if (!heatEntry || !itemsEntry || !manifest.assets.thumbs || !manifest.assets.good) throw new ManifestError('manifest lacks heat/items/thumbs/good')
      const [rawItems, buf] = await Promise.all([fetchJson(assetBase + itemsEntry.path, ac.signal), fetchBinary(assetBase + heatEntry.path, ac.signal)])
      const file = itemsFileSchema.parse(rawItems)
      const heat = typedArrayFor(heatEntry, buf)
      if (!(heat instanceof Uint8Array) || heat.length !== file.items.length * meta.grid[0] * meta.grid[1]) throw new ManifestError('heat maps do not match items')
      if (file.all.scores.length !== file.all.defect.length) throw new ManifestError('scores and labels differ in length')
      for (const it of file.items) if (!manifest.assets[it.file]) throw new ManifestError(`missing photo ${it.file}`)
      const items = [...file.items].sort((a, b) => b.score - a.score)
      // keep heat rows aligned with the sorted items
      const order = items.map((it) => file.items.indexOf(it))
      const n = meta.grid[0] * meta.grid[1]
      const sorted = new Uint8Array(heat.length)
      order.forEach((src, dst) => sorted.set(heat.subarray(src * n, (src + 1) * n), dst * n))
      setThreshold(meta.defaultThreshold)
      setSelected(initialIndex(items, meta.defaultThreshold))
      const atDefault = tally(file.all.scores, file.all.defect, meta.defaultThreshold)
      setData({ meta, items, all: file.all, heat: sorted, hardAtDefault: atDefault.missed >= 0.15 * Math.max(1, meta.testDefect) })
    })().catch((e: unknown) => {
      if (!ac.signal.aborted) setError(e instanceof Error ? e.message : String(e))
    })
    return () => ac.abort()
  }, [manifest, assetBase, attempt])

  const item = data?.items[selected]

  // heat map: painted at patch resolution, then scaled up smoothly by the canvas
  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx || !data) return
    ctx.clearRect(0, 0, width, height)
    if (view === 'photo') return
    const [gw, gh] = data.meta.grid
    const fine = upsample(data.heat.subarray(selected * gw * gh, (selected + 1) * gw * gh), gw, gh, UP)
    const small = document.createElement('canvas')
    small.width = gw * UP
    small.height = gh * UP
    const sctx = small.getContext('2d')
    if (!sctx) return
    sctx.putImageData(new ImageData(paintHeat(fine, threshold), gw * UP, gh * UP), 0, 0)
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(small, 0, 0, width, height)
  }, [data, selected, threshold, view, width, height])

  const counts = useMemo(() => (data ? tally(data.all.scores, data.all.defect, threshold) : null), [data, threshold])

  if (!manifest) return null
  if (error) return <ErrorState detail={error} onRetry={() => setAttempt((n) => n + 1)} />
  if (!data || !item || !counts) return <LoadingState />

  const { meta } = data
  const flagged = isFlagged(item.score, threshold)
  const outcome = outcomeOf(item.score, item.defect, threshold)
  const rows = Math.ceil(data.items.length / meta.thumb.columns)
  const thumbsUrl = assetBase + manifest.assets.thumbs!.path
  const typeText = item.types.map((t) => t[lang]).join(lang === 'ja' ? '・' : ', ')

  return (
    <div className="flex flex-col gap-4">
      <section className="card flex flex-col gap-3 p-4 sm:flex-row sm:items-center" data-testid="training">
        <div className="sm:w-80 sm:shrink-0">
          <p className="eyebrow">{ui('trainEyebrow')}</p>
          <p className="mt-1 font-medium">{ui('trainTitle', { n: meta.trainGood })}</p>
          <p className="mt-1 text-sm text-muted">{ui('trainBody')}</p>
        </div>
        <img src={assetBase + manifest.assets.good!.path} alt={ui('trainAlt')} className="w-full min-w-0 rounded-lg sm:max-w-2xl" draggable={false} />
      </section>

      <div className="grid gap-4 lg:grid-cols-[1fr_22rem]">
        <div className="order-1 flex min-w-0 flex-col gap-3 lg:col-start-1 lg:row-start-1">
          <ImageStage width={width} height={height} label={ui('stageLabel')} maxHeight="62dvh">
            <img src={assetBase + manifest.assets[item.file]!.path} alt="" draggable={false} data-testid="photo" />
            <canvas ref={canvasRef} width={width} height={height} data-testid="heat" />
            <svg viewBox={`0 0 ${width} ${height}`} data-testid="truth" aria-hidden>
              {view === 'answer' && <path d={polysToPath(item.truth)} fill="none" stroke="#22d3ee" strokeWidth={Math.max(2, width / 220)} strokeLinejoin="round" />}
            </svg>
          </ImageStage>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Segmented
              label={ui('view')}
              value={view}
              onChange={setView}
              options={[
                { value: 'heat', label: ui('viewHeat') },
                { value: 'answer', label: ui('viewAnswer') },
                { value: 'photo', label: ui('viewPhoto') },
              ]}
            />
            {view === 'answer' && (
              <span className="text-xs text-faint" data-testid="answer-note">
                {item.defect ? ui('answerNote') : ui('answerNoteGood')}
              </span>
            )}
          </div>
        </div>

        <div className="order-3 min-w-0 lg:col-start-1 lg:row-start-2">
          <div>
            <p className="mb-2 text-sm text-muted">{ui('galleryTitle', { n: data.items.length })}</p>
            <div className="grid grid-cols-4 gap-1.5 sm:grid-cols-6" role="listbox" aria-label={ui('galleryTitle', { n: data.items.length })}>
              {data.items.map((it, i) => {
                const f = isFlagged(it.score, threshold)
                const o = outcomeOf(it.score, it.defect, threshold)
                const wrong = o === 'missed' || o === 'falseAlarm'
                return (
                  <button
                    key={it.file}
                    type="button"
                    role="option"
                    aria-selected={i === selected}
                    aria-label={ui('itemLabel', { score: Math.round(it.score), verdict: ui(f ? 'flagShort' : 'passShort'), truth: ui(it.defect ? 'truthDefect' : 'truthGood') })}
                    data-testid={`item-${i}`}
                    data-outcome={o}
                    onClick={() => setSelected(i)}
                    className={`relative min-h-11 overflow-hidden rounded-lg border-2 bg-surface ${i === selected ? 'border-text' : f ? 'border-danger/70' : 'border-line'}`}
                    style={{
                      aspectRatio: `${meta.thumb.width} / ${meta.thumb.height}`,
                      backgroundImage: `url(${thumbsUrl})`,
                      backgroundSize: `${meta.thumb.columns * 100}% ${rows * 100}%`,
                      backgroundPosition: `${meta.thumb.columns > 1 ? ((Number(it.file.slice(3)) % meta.thumb.columns) / (meta.thumb.columns - 1)) * 100 : 0}% ${rows > 1 ? (Math.floor(Number(it.file.slice(3)) / meta.thumb.columns) / (rows - 1)) * 100 : 0}%`,
                    }}
                  >
                    <span className={`absolute inset-x-0 bottom-0 flex items-center justify-between bg-ink/80 px-1 font-mono text-[11px] leading-5 ${f ? 'text-danger' : 'text-positive'}`}>
                      <span>{Math.round(it.score)}</span>
                      <span>{ui(f ? 'flagShort' : 'passShort')}</span>
                    </span>
                    {wrong && <span className="absolute right-0 top-0 rounded-bl-lg bg-warn px-1 text-[11px] font-semibold leading-5 text-ink">{ui(o === 'missed' ? 'missShort' : 'falseShort')}</span>}
                  </button>
                )
              })}
            </div>
            <p className="mt-2 text-xs leading-relaxed text-faint">{ui('galleryNote', { shown: data.items.length, total: meta.testGood + meta.testDefect })}</p>
          </div>
        </div>

        <div className="contents min-w-0 lg:col-start-2 lg:row-span-2 lg:row-start-1 lg:flex lg:flex-col lg:gap-4">
          <div className="card order-2 flex flex-col gap-3 p-4" aria-live="polite">
            <div className="flex items-end justify-between gap-3">
              <div className="flex flex-col">
                <span className="text-xs text-faint">{ui('verdict')}</span>
                <span className={`text-2xl font-semibold leading-tight ${flagged ? 'text-danger' : 'text-positive'}`} data-testid="verdict" data-flagged={flagged}>
                  {ui(flagged ? 'flag' : 'pass')}
                </span>
              </div>
              <Stat label={ui('score')} value={<span data-testid="score">{Math.round(item.score)}</span>} unit={`/ ${Math.round(threshold)}`} />
            </div>
            <p className="text-sm text-muted">
              {ui('truth')}: <span className="text-text" data-testid="truth-label">{ui(item.defect ? 'truthDefect' : 'truthGood')}</span>
              {typeText && <span> ({typeText})</span>}
              <span className={`ml-2 font-medium ${OUTCOME_TONE[outcome]}`} data-testid="outcome" data-outcome={outcome}>
                → {ui(`outcome.${outcome}`)}
              </span>
            </p>
            <ParameterSlider label={ui('threshold')} value={threshold} min={0} max={100} step={1} onChange={setThreshold} />
            <div className="flex items-center justify-between gap-3">
              <p className="text-xs leading-relaxed text-faint">{ui('thresholdNote', { n: meta.calibrationImages })}</p>
              <div className="shrink-0 whitespace-nowrap">
                <ResetButton onClick={() => setThreshold(meta.defaultThreshold)} disabled={threshold === meta.defaultThreshold} />
              </div>
            </div>
          </div>

          <div className="card order-4 flex flex-col gap-3 p-4" data-testid="tally">
            <p className="text-sm text-muted">{ui('tallyTitle', { total: meta.testGood + meta.testDefect })}</p>
            <div className="grid grid-cols-2 gap-x-4 gap-y-3">
              <Stat label={ui('caught', { n: meta.testDefect })} value={<span data-testid="tally-caught">{counts.caught}</span>} />
              <Stat label={ui('missed')} value={<span data-testid="tally-missed" className={counts.missed > 0 ? 'text-warn' : ''}>{counts.missed}</span>} />
              <Stat label={ui('passed', { n: meta.testGood })} value={<span data-testid="tally-passed">{counts.passed}</span>} />
              <Stat label={ui('falseAlarm')} value={<span data-testid="tally-false" className={counts.falseAlarm > 0 ? 'text-warn' : ''}>{counts.falseAlarm}</span>} />
            </div>
            {data.hardAtDefault && <p className="text-sm text-warn" data-testid="hard-note">{ui('hardNote')}</p>}
            <div>
              <ScorePlot all={data.all} threshold={threshold} label={ui('plotLabel')} />
              <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
                <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-warn" />{ui('legendDefect')}</span>
                <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-accent" />{ui('legendGood')}</span>
                <span><span className="mr-1 inline-block h-3 w-px bg-text align-middle" />{ui('legendThreshold')}</span>
              </div>
            </div>
            <p className="text-xs leading-relaxed text-faint" data-testid="metrics">
              {ui('metrics', { auroc: meta.imageAuroc.toFixed(3), pixel: meta.pixelAuroc.toFixed(3) })}
            </p>
          </div>
        </div>
      </div>
      <p className="text-xs leading-relaxed text-faint" data-testid="attribution">{ui('attribution')}</p>
      {/* On-device AI, an addition: a failure inside it must not take the samples above with it */}
      <ErrorBoundary>
        <OwnPhotosPanel />
      </ErrorBoundary>
    </div>
  )
}
