import { useEffect, useMemo, useRef, useState } from 'react'
import { ParameterSlider, ResetButton, Segmented, Stat } from '@/components/Controls'
import { ImageStage } from '@/components/ImageStage'
import { ErrorState, LoadingState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import { fetchBinary, fetchJson } from '@/lib/assets'
import { decodeFloat16, ManifestError, typedArrayFor } from '@/lib/manifest'
import type { DemoProps } from '@/types/demo'
import {
  baselinesFor,
  bestRegion,
  buildOverlapIndex,
  candidatesAt,
  filterQueries,
  heatColor,
  queryVector,
  rankMatches,
  scoreRegions,
  topQueriesForRegion,
} from './search'
import { SemanticMap } from './SemanticMap'
import { candidatesFileSchema, queriesFileSchema, sampleDataSchema, type Calibration, type Candidate, type Query, type QueryLang } from './types'

type View = 'mask' | 'bbox' | 'heat'

interface Loaded {
  candidates: Candidate[]
  overlaps: number[][]
  queries: Query[]
  regions: Float32Array
  queryEmb: Float32Array
  /** [2 languages, regions] baseline logits. */
  baselines: Float32Array
  dim: number
  cal: Calibration
}

const LIST_MAX = 8

const pct = (v: number) => `${Math.round(v * 100)}%`

function tracePolys(ctx: CanvasRenderingContext2D, c: Candidate) {
  ctx.beginPath()
  for (const p of c.polys) {
    ctx.moveTo(p[0]!, p[1]!)
    for (let i = 2; i < p.length; i += 2) ctx.lineTo(p[i]!, p[i + 1]!)
    ctx.closePath()
  }
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('find-anything')
  const lang: QueryLang = ui.lang === 'ja' ? 'ja' : 'en'
  const [data, setData] = useState<Loaded | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [typed, setTyped] = useState('')
  const [active, setActive] = useState<number | null>(null)
  const [focused, setFocused] = useState<number | null>(null)
  const [threshold, setThreshold] = useState<number | null>(null)
  const [view, setView] = useState<View>('mask')
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const lastTap = useRef<{ hits: string; cycle: number }>({ hits: '', cycle: 0 })

  const width = manifest?.conventions.imageWidth ?? 1
  const height = manifest?.conventions.imageHeight ?? 1

  useEffect(() => {
    if (!manifest) return
    const ac = new AbortController()
    ;(async () => {
      const meta = sampleDataSchema.parse(manifest.data)
      const { candidates: candEntry, queries: queryEntry, regionEmbeddings: regEntry, queryEmbeddings: qEmbEntry, baselines: baseEntry } = manifest.assets
      if (!candEntry || !queryEntry || !regEntry || !qEmbEntry || !baseEntry) throw new ManifestError('manifest lacks candidates/queries/embeddings')
      if (regEntry.dtype !== 'float16' || qEmbEntry.dtype !== 'float16') throw new ManifestError('embeddings must be float16')
      const [rawCands, rawQueries, regBuf, qBuf, baseBuf] = await Promise.all([
        fetchJson(assetBase + candEntry.path, ac.signal),
        fetchJson(assetBase + queryEntry.path, ac.signal),
        fetchBinary(assetBase + regEntry.path, ac.signal),
        fetchBinary(assetBase + qEmbEntry.path, ac.signal),
        fetchBinary(assetBase + baseEntry.path, ac.signal),
      ])
      const file = candidatesFileSchema.parse(rawCands)
      const queries = queriesFileSchema.parse(rawQueries).queries
      const regions = decodeFloat16(regBuf)
      const queryEmb = decodeFloat16(qBuf)
      if (regions.length !== file.candidates.length * meta.dim) throw new ManifestError('region embeddings do not match candidates')
      if (queryEmb.length !== 2 * queries.length * meta.dim) throw new ManifestError('query embeddings do not match queries')
      const baselines = typedArrayFor(baseEntry, baseBuf)
      if (!(baselines instanceof Float32Array) || baselines.length !== 2 * file.candidates.length) throw new ManifestError('baselines do not match candidates')
      setData({ candidates: file.candidates, overlaps: buildOverlapIndex(file.candidates.length, file.overlaps), queries, regions, queryEmb, baselines, dim: meta.dim, cal: meta.calibration })
    })().catch((e: unknown) => {
      if (!ac.signal.aborted) setError(e instanceof Error ? e.message : String(e))
    })
    return () => ac.abort()
  }, [manifest, assetBase, attempt])

  const thr = threshold ?? data?.cal.defaultThreshold ?? 0.8

  const scores = useMemo(
    () => (data && active !== null ? scoreRegions(data.regions, data.dim, queryVector(data.queryEmb, data.dim, data.queries.length, lang, active), data.cal.scale, baselinesFor(data.baselines, data.candidates.length, lang))
        : null),
    [data, active, lang],
  )
  const matches = useMemo(() => (data && scores ? rankMatches(scores, data.overlaps, thr) : []), [data, scores, thr])
  const matchSet = useMemo(() => new Set(matches), [matches])
  const best = useMemo(() => (scores ? bestRegion(scores) : null), [scores])
  const visible = useMemo(() => (data ? filterQueries(data.queries, typed) : []), [data, typed])
  const reverse = useMemo(
    () => (data && focused !== null ? topQueriesForRegion(data.regions, data.queryEmb, data.dim, data.queries.length, lang, focused, data.cal.scale, baselinesFor(data.baselines, data.candidates.length, lang)[focused]!, 3)
        : []),
    [data, focused, lang],
  )
  const mapPoints = useMemo(() => data?.candidates.map((c) => c.map) ?? [], [data])

  // overlay, drawn in image pixel coordinates
  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx || !data) return
    ctx.clearRect(0, 0, width, height)
    const lw = Math.max(1.5, width / 420)
    if (!scores) {
      // nothing searched yet: hint which regions the AI cut out
      ctx.strokeStyle = 'rgba(255,255,255,0.3)'
      ctx.lineWidth = lw * 0.6
      for (const c of data.candidates) {
        tracePolys(ctx, c)
        ctx.stroke()
      }
    } else if (view === 'heat') {
      ctx.fillStyle = 'rgba(4,6,10,0.72)'
      ctx.fillRect(0, 0, width, height)
      const order = data.candidates.map((_, i) => i).sort((a, b) => scores[a]! - scores[b]!)
      ctx.globalAlpha = 0.9
      for (const i of order) {
        tracePolys(ctx, data.candidates[i]!)
        ctx.fillStyle = heatColor(scores[i]!)
        ctx.fill()
      }
      ctx.globalAlpha = 1
    } else {
      ctx.fillStyle = 'rgba(4,6,10,0.5)'
      ctx.fillRect(0, 0, width, height)
      matches.forEach((i, rank) => {
        const c = data.candidates[i]!
        ctx.strokeStyle = '#22d3ee'
        ctx.lineWidth = rank === 0 ? lw * 1.5 : lw
        if (view === 'bbox') {
          ctx.clearRect(c.bbox[0], c.bbox[1], c.bbox[2], c.bbox[3])
          ctx.strokeRect(c.bbox[0], c.bbox[1], c.bbox[2], c.bbox[3])
        } else {
          tracePolys(ctx, c)
          ctx.save()
          ctx.globalCompositeOperation = 'destination-out'
          ctx.fill()
          ctx.restore()
          ctx.fillStyle = 'rgba(34,211,238,0.14)'
          ctx.fill()
          ctx.stroke()
        }
      })
    }
    if (focused !== null && data.candidates[focused]) {
      const c = data.candidates[focused]
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = lw * 1.8
      ctx.setLineDash([lw * 4, lw * 2.5])
      if (view === 'bbox') ctx.strokeRect(c.bbox[0], c.bbox[1], c.bbox[2], c.bbox[3])
      else {
        tracePolys(ctx, c)
        ctx.stroke()
      }
      ctx.setLineDash([])
    }
  }, [data, scores, matches, focused, view, width, height])

  if (!manifest) return null
  if (error) return <ErrorState detail={error} onRetry={() => {
          setError(null)
          setAttempt((n) => n + 1)
        }} />
  if (!data) return <LoadingState />

  const pickQuery = (q: number) => {
    setActive(q)
    setFocused(null)
    setThreshold(null)
  }

  const onTap = (x: number, y: number) => {
    const hits = candidatesAt(x, y, data.candidates)
    if (hits.length === 0) {
      setFocused(null)
      return
    }
    // tapping the same spot again steps from the smallest region to larger ones
    const key = hits.join(',')
    const cycle = lastTap.current.hits === key ? (lastTap.current.cycle + 1) % hits.length : 0
    lastTap.current = { hits: key, cycle }
    setFocused(hits[cycle]!)
  }

  const reset = () => {
    setTyped('')
    setActive(null)
    setFocused(null)
    setThreshold(null)
    setView('mask')
    lastTap.current = { hits: '', cycle: 0 }
  }

  const activeQuery = active !== null ? data.queries[active]! : null
  const dirty = active !== null || focused !== null || typed !== '' || view !== 'mask'
  const chip = (qi: number) => {
    const q = data.queries[qi]!
    return (
      <button
        key={q.id}
        type="button"
        className="btn !min-h-11 !px-3"
        aria-pressed={active === qi}
        data-testid={`query-${q.id}`}
        data-group={q.group}
        onClick={() => pickQuery(qi)}
      >
        {q[lang]}
      </button>
    )
  }
  const present = visible.filter((i) => data.queries[i]!.group === 'present')
  const absent = visible.filter((i) => data.queries[i]!.group === 'absent')

  return (
    <div className="flex flex-col gap-4 lg:grid lg:grid-cols-[1fr_22rem]">
      {/* On phones the two columns dissolve (display: contents) so the order can be: photo → words → results → controls → map. */}
      <div className="contents min-w-0 lg:flex lg:flex-col lg:gap-4">
        <div className="relative order-1">
          <ImageStage width={width} height={height} onTap={onTap} label={ui('stageLabel')}>
            <img src={assetBase + manifest.assets.image!.path} alt="" draggable={false} />
            <canvas ref={canvasRef} width={width} height={height} data-testid="overlay" />
          </ImageStage>
          {!activeQuery && focused === null && (
            <p className="pointer-events-none absolute left-1/2 top-3 max-w-[92%] -translate-x-1/2 rounded-full bg-ink/85 px-4 py-2 text-center text-sm backdrop-blur" data-testid="hint">
              {ui('pickHint')}
            </p>
          )}
        </div>

        {focused !== null && (
          <div className="card order-2 flex flex-col gap-2 p-4" data-testid="reverse">
            <div className="flex items-center justify-between gap-3">
              <span className="text-sm text-muted">{ui('reverseTitle')}</span>
              <button type="button" className="btn !min-h-11 !px-3" onClick={() => setFocused(null)}>
                {ui('clearFocus')}
              </button>
            </div>
            <ul className="flex flex-wrap gap-2">
              {reverse.map((r) => (
                <li key={r.query}>
                  <button type="button" className="btn !min-h-11 !px-3" aria-pressed={active === r.query} onClick={() => setActive(r.query)}>
                    {data.queries[r.query]![lang]}
                    <span className="font-mono text-xs text-faint">{pct(r.score)}</span>
                  </button>
                </li>
              ))}
            </ul>
            <p className="text-xs leading-relaxed text-faint">{ui('reverseNote')}</p>
          </div>
        )}

        <div className="card order-6 flex flex-col gap-2 p-4">
          <span className="text-sm text-muted">{ui('mapTitle')}</span>
          <SemanticMap
            points={mapPoints}
            scores={scores}
            matches={matchSet}
            focused={focused}
            queryPoint={activeQuery ? activeQuery.map[lang] : null}
            queryLabel={activeQuery ? activeQuery[lang] : null}
            onPick={setFocused}
            label={ui('mapLabel')}
          />
          <p className="text-xs leading-relaxed text-faint">{ui('mapNote')}</p>
        </div>
      </div>

      <div className="contents min-w-0 lg:flex lg:flex-col lg:gap-4">
        <div className="card order-3 flex flex-col gap-3 p-4">
          <label className="flex flex-col gap-1.5">
            <span className="text-sm text-muted">{ui('searchLabel')}</span>
            <input
              type="search"
              value={typed}
              onChange={(e) => setTyped(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && typed.trim() && visible.length > 0) pickQuery(visible[0]!)
              }}
              placeholder={ui('searchPlaceholder')}
              autoComplete="off"
              enterKeyHint="search"
              data-testid="query-input"
              className="min-h-11 w-full rounded-[10px] border border-line-strong bg-raised px-3 text-base text-text placeholder:text-faint"
            />
          </label>
          <p className="text-xs leading-relaxed text-faint" data-testid="list-only-note">
            {ui('listOnly', { n: data.queries.length })}
          </p>
          {visible.length === 0 ? (
            <p className="rounded-[10px] border border-line px-3 py-3 text-sm text-muted" role="status" data-testid="no-such-query">
              {ui('noSuchQuery')}
            </p>
          ) : (
            <>
              {present.length > 0 && <div className="flex flex-wrap gap-2" data-testid="chips-present">{present.map(chip)}</div>}
              {absent.length > 0 && (
                <div className="flex flex-col gap-1.5">
                  <span className="text-xs text-faint">{ui('absentGroup')}</span>
                  <div className="flex flex-wrap gap-2" data-testid="chips-absent">{absent.map(chip)}</div>
                </div>
              )}
            </>
          )}
        </div>

        <div className="card order-4 flex flex-col gap-3 p-4" aria-live="polite">
          <div className="flex items-end justify-between gap-4">
            <Stat label={activeQuery ? ui('foundFor', { q: activeQuery[lang] }) : ui('found')} value={<span data-testid="count">{scores ? matches.length : '–'}</span>} unit={scores ? ui('unit') : undefined} />
            <ResetButton onClick={reset} disabled={!dirty} />
          </div>
          {scores && matches.length === 0 && best && (
            <p className="rounded-[10px] border border-line px-3 py-3 text-sm text-muted" data-testid="empty">
              {ui('empty')} <span className="text-faint">{ui('emptyBest', { score: pct(best.score), thr: pct(thr) })}</span>
            </p>
          )}
          {scores && matches.length > 0 && (
            <ol className="flex flex-col gap-1.5" data-testid="ranking">
              {matches.slice(0, LIST_MAX).map((i, rank) => (
                <li key={i}>
                  <button
                    type="button"
                    className="flex min-h-11 w-full items-center gap-3 rounded-[10px] border border-line px-3 text-left text-sm aria-pressed:border-accent"
                    aria-pressed={focused === i}
                    onClick={() => setFocused(focused === i ? null : i)}
                  >
                    <span className="w-5 font-mono text-faint">{rank + 1}</span>
                    <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-raised">
                      <span className="block h-full rounded-full bg-accent" style={{ width: `${Math.round(scores[i]! * 100)}%` }} />
                    </span>
                    <span className="font-mono tabular-nums text-text">{pct(scores[i]!)}</span>
                  </button>
                </li>
              ))}
              {matches.length > LIST_MAX && <li className="text-xs text-faint">{ui('more', { n: matches.length - LIST_MAX })}</li>}
            </ol>
          )}
          {!scores && <p className="text-sm text-faint">{ui('noQueryYet')}</p>}
        </div>

        <div className="card order-5 flex flex-col gap-4 p-4">
          <ParameterSlider label={ui('threshold')} value={thr} min={0.05} max={0.99} step={0.01} onChange={setThreshold} format={pct} />
          <div className="flex flex-col gap-1.5">
            <span className="text-sm text-muted">{ui('view')}</span>
            <Segmented
              label={ui('view')}
              value={view}
              onChange={setView}
              options={[
                { value: 'mask', label: ui('mask') },
                { value: 'bbox', label: ui('bbox') },
                { value: 'heat', label: ui('heat') },
              ]}
            />
          </div>
        </div>
        <p className="order-7 text-xs leading-relaxed text-faint">{ui('note', { n: data.candidates.length })}</p>
      </div>
    </div>
  )
}
