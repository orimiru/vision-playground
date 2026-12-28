import { useEffect, useMemo, useRef, useState } from 'react'
import { ParameterSlider, ResetButton, Segmented, Stat } from '@/components/Controls'
import { ImageStage } from '@/components/ImageStage'
import { ErrorState, LoadingState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import { fetchBinary, fetchJson } from '@/lib/assets'
import { decodeFloat16, ManifestError } from '@/lib/manifest'
import type { DemoProps } from '@/types/demo'
import { buildOverlapIndex, candidatesAt, EXCLUDED, heatColor, scoreCandidates, selectCandidates, suggestThreshold } from './scoring'
import { candidatesFileSchema, sampleDataSchema, type Candidate } from './types'

type View = 'mask' | 'bbox' | 'heat'
type TapMode = 'positive' | 'negative'
type CountMode = 'threshold' | 'topk'

interface Loaded {
  candidates: Candidate[]
  overlaps: number[][]
  features: Float32Array
  dim: number
}

function tracePolys(ctx: CanvasRenderingContext2D, c: Candidate) {
  ctx.beginPath()
  for (const p of c.polys) {
    ctx.moveTo(p[0]!, p[1]!)
    for (let i = 2; i < p.length; i += 2) ctx.lineTo(p[i]!, p[i + 1]!)
    ctx.closePath()
  }
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('count-anything')
  const [data, setData] = useState<Loaded | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [positives, setPositives] = useState<number[]>([])
  const [negatives, setNegatives] = useState<number[]>([])
  const [threshold, setThreshold] = useState(0.6)
  const [topK, setTopK] = useState(10)
  const [view, setView] = useState<View>('mask')
  const [tapMode, setTapMode] = useState<TapMode>('positive')
  const [countMode, setCountMode] = useState<CountMode>('threshold')
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const lastTap = useRef<{ hits: string; cycle: number }>({ hits: '', cycle: 0 })

  const width = manifest?.conventions.imageWidth ?? 1
  const height = manifest?.conventions.imageHeight ?? 1

  useEffect(() => {
    if (!manifest) return
    const ac = new AbortController()
    setError(null)
    ;(async () => {
      const meta = sampleDataSchema.parse(manifest.data)
      const featEntry = manifest.assets.features
      const candEntry = manifest.assets.candidates
      if (!featEntry || !candEntry) throw new ManifestError('manifest lacks features/candidates')
      const [rawCands, buf] = await Promise.all([
        fetchJson(assetBase + candEntry.path, ac.signal),
        fetchBinary(assetBase + featEntry.path, ac.signal),
      ])
      const file = candidatesFileSchema.parse(rawCands)
      const features = featEntry.dtype === 'float16' ? decodeFloat16(buf) : new Float32Array(buf)
      if (features.length !== file.candidates.length * meta.featureDim) throw new ManifestError('feature matrix does not match candidates')
      setData({ candidates: file.candidates, overlaps: buildOverlapIndex(file.candidates.length, file.overlaps), features, dim: meta.featureDim })
    })().catch((e: unknown) => {
      if (!ac.signal.aborted) setError(e instanceof Error ? e.message : String(e))
    })
    return () => ac.abort()
  }, [manifest, assetBase, attempt])

  const scores = useMemo(() => (data ? scoreCandidates(data.features, data.dim, positives, negatives) : null), [data, positives, negatives])

  const selection = useMemo(() => {
    if (!data || !scores || positives.length === 0) return []
    return selectCandidates(scores, data.overlaps, { threshold, topK: countMode === 'topk' ? topK : undefined, positives }).indices
  }, [data, scores, positives, threshold, topK, countMode])

  // draw overlay in image pixel coordinates
  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx || !data) return
    ctx.clearRect(0, 0, width, height)
    const lw = Math.max(1.5, width / 420)
    if (view === 'heat' && scores && positives.length > 0) {
      ctx.fillStyle = 'rgba(4,6,10,0.72)'
      ctx.fillRect(0, 0, width, height)
      const order = data.candidates.map((_, i) => i).sort((a, b) => scores[a]! - scores[b]!)
      for (const i of order) {
        if (scores[i]! <= EXCLUDED) continue
        tracePolys(ctx, data.candidates[i]!)
        ctx.fillStyle = heatColor(scores[i]!)
        ctx.globalAlpha = 0.9
        ctx.fill()
      }
      ctx.globalAlpha = 1
    } else if (positives.length === 0) {
      // before the first tap: hint which regions are tappable
      ctx.strokeStyle = 'rgba(255,255,255,0.35)'
      ctx.lineWidth = lw * 0.6
      for (const c of data.candidates) {
        tracePolys(ctx, c)
        ctx.stroke()
      }
    } else {
      ctx.fillStyle = 'rgba(4,6,10,0.45)'
      ctx.fillRect(0, 0, width, height)
      for (const i of selection) {
        const c = data.candidates[i]!
        const isPos = positives.includes(i)
        ctx.strokeStyle = isPos ? '#ffffff' : '#22d3ee'
        ctx.lineWidth = isPos ? lw * 1.6 : lw
        if (view === 'bbox') {
          ctx.strokeRect(c.bbox[0], c.bbox[1], c.bbox[2], c.bbox[3])
        } else {
          tracePolys(ctx, c)
          ctx.fillStyle = 'rgba(34,211,238,0.2)'
          ctx.fill()
          ctx.stroke()
        }
      }
    }
    ctx.strokeStyle = '#f87171'
    ctx.lineWidth = lw
    ctx.setLineDash([lw * 3, lw * 2])
    for (const i of negatives) {
      tracePolys(ctx, data.candidates[i]!)
      ctx.stroke()
    }
    ctx.setLineDash([])
  }, [data, scores, selection, positives, negatives, view, width, height])

  if (!manifest) return null
  if (error) return <ErrorState detail={error} onRetry={() => setAttempt((n) => n + 1)} />
  if (!data) return <LoadingState />

  const onTap = (x: number, y: number) => {
    const hits = candidatesAt(x, y, data.candidates)
    if (hits.length === 0) return
    // tapping the same spot again cycles from the smallest region to larger ones
    const key = hits.join(',')
    const cycle = lastTap.current.hits === key ? (lastTap.current.cycle + 1) % hits.length : 0
    const prev = lastTap.current.hits === key ? hits[lastTap.current.cycle] : undefined
    lastTap.current = { hits: key, cycle }
    const pick = hits[cycle]!
    const without = (arr: number[]) => arr.filter((i) => i !== pick && i !== prev)
    if (tapMode === 'positive') {
      const next = [...without(positives), pick]
      setNegatives(without(negatives))
      setPositives(next)
      if (positives.length === 0) {
        const s = scoreCandidates(data.features, data.dim, next, [])
        setThreshold(Math.round(suggestThreshold(s, next) * 100) / 100)
      }
    } else {
      setPositives(without(positives))
      setNegatives([...without(negatives), pick])
    }
  }

  const reset = () => {
    setPositives([])
    setNegatives([])
    setThreshold(0.6)
    setTopK(10)
    setView('mask')
    setTapMode('positive')
    setCountMode('threshold')
    lastTap.current = { hits: '', cycle: 0 }
  }

  const started = positives.length > 0
  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_20rem]">
      <div className="relative">
        <ImageStage width={width} height={height} onTap={onTap} label={ui('stageLabel')}>
          <img src={assetBase + manifest.assets.image!.path} alt="" draggable={false} />
          <canvas ref={canvasRef} width={width} height={height} data-testid="overlay" />
        </ImageStage>
        {!started && (
          <p className="pointer-events-none absolute left-1/2 top-3 -translate-x-1/2 whitespace-nowrap rounded-full bg-ink/85 px-4 py-2 text-sm backdrop-blur" data-testid="hint">
            {ui('tapHint')}
          </p>
        )}
      </div>

      <div className="flex flex-col gap-4">
        <div className="card flex items-end justify-between gap-4 p-4" aria-live="polite">
          <Stat label={ui('count')} value={<span data-testid="count">{started ? selection.length : '–'}</span>} unit={started ? ui('unit') : undefined} />
          <ResetButton onClick={reset} disabled={!started && negatives.length === 0} />
        </div>

        <div className="card flex flex-col gap-4 p-4">
          <div className="flex flex-col gap-1.5">
            <span className="text-sm text-muted">{ui('tapMode')}</span>
            <Segmented
              label={ui('tapMode')}
              value={tapMode}
              onChange={setTapMode}
              options={[
                { value: 'positive', label: ui('positive') },
                { value: 'negative', label: ui('negative') },
              ]}
            />
            <span className="text-xs text-faint">{ui('examples', { pos: positives.length, neg: negatives.length })}</span>
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="text-sm text-muted">{ui('countMode')}</span>
            <Segmented
              label={ui('countMode')}
              value={countMode}
              onChange={setCountMode}
              options={[
                { value: 'threshold', label: ui('byThreshold') },
                { value: 'topk', label: ui('byTopK') },
              ]}
            />
          </div>
          {countMode === 'threshold' ? (
            <ParameterSlider label={ui('threshold')} value={threshold} min={0} max={0.99} step={0.01} onChange={setThreshold} format={(v) => v.toFixed(2)} />
          ) : (
            <ParameterSlider label={ui('topK')} value={topK} min={1} max={Math.min(60, data.candidates.length)} step={1} onChange={setTopK} />
          )}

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
        <p className="text-xs leading-relaxed text-faint">{ui('note', { n: data.candidates.length })}</p>
      </div>
    </div>
  )
}
