import { useEffect, useMemo, useRef, useState } from 'react'
import { ResetButton, Segmented, Stat } from '@/components/Controls'
import { ImageStage } from '@/components/ImageStage'
import { useDemoText } from '@/hooks/useDemoText'
import { DEMO_ID, type Urls } from './constants'
import { KindBadge } from './parts'
import { formatTime, scoreRegions, scoreTaps, tapMargin } from './scoring'
import type { SampleData, Truth } from './types'

type Phase = 'idle' | 'playing' | 'revealed'
type Base = 'before' | 'after'
const MAX_TAPS = 12

/**
 * Find the differences yourself, then compare with the AI. Both are scored against the
 * same answer key (truth.json), which was written by the photo-editing script — not by
 * the AI — so the AI's misses and false alarms show up too.
 */
export function GameView({ urls, data, truth, aiSeconds }: { urls: Urls; data: SampleData; truth: Truth; aiSeconds?: number }) {
  const ui = useDemoText(DEMO_ID)
  const [width, height] = data.imageSize
  const [phase, setPhase] = useState<Phase>('idle')
  const [base, setBase] = useState<Base>('before')
  const [taps, setTaps] = useState<Array<[number, number]>>([])
  const [elapsed, setElapsed] = useState(0)
  const startedAt = useRef(0)
  const margin = tapMargin(width)

  useEffect(() => {
    if (phase !== 'playing') return
    const id = window.setInterval(() => setElapsed(performance.now() - startedAt.current), 250)
    return () => window.clearInterval(id)
  }, [phase])

  const start = () => {
    startedAt.current = performance.now()
    setElapsed(0)
    setTaps([])
    setPhase('playing')
  }
  const reveal = () => {
    setElapsed(performance.now() - startedAt.current)
    setPhase('revealed')
  }
  const reset = () => {
    setPhase('idle')
    setTaps([])
    setElapsed(0)
    setBase('before')
  }
  const onTap = (x: number, y: number) => {
    if (phase !== 'playing') return
    setTaps((prev) => {
      // tapping an existing marker takes it back
      const near = prev.findIndex(([px, py]) => Math.hypot(px - x, py - y) < margin * 1.2)
      if (near >= 0) return prev.filter((_, i) => i !== near)
      return prev.length >= MAX_TAPS ? prev : [...prev, [x, y]]
    })
  }

  const result = useMemo(() => {
    if (phase !== 'revealed') return null
    return {
      you: scoreTaps(taps, truth.changes, margin),
      feature: scoreRegions(data.methods.feature.regions.map((r) => r.bbox), truth.changes),
      rgb: scoreRegions(data.methods.rgb.regions.map((r) => r.bbox), truth.changes),
    }
  }, [phase, taps, truth, data, margin])

  const r = Math.max(10, width / 60)
  const stroke = Math.max(2, width / 320)
  const mark = (ok: boolean) => (ok ? '✓' : '–')

  return (
    <div className="flex flex-col gap-3">
      <ImageStage width={width} height={height} label={ui('gameStageLabel')} onTap={phase === 'playing' ? onTap : undefined}>
        <img src={base === 'before' ? urls.before : urls.afterAligned} alt="" draggable={false} data-testid="game-image" />
        <svg viewBox={`0 0 ${width} ${height}`} className="pointer-events-none" aria-hidden="true">
          {result &&
            truth.changes.flatMap((t) =>
              t.parts.map((p) => (
                <rect
                  key={`${t.id}-${p.role}`}
                  x={p.bbox[0]}
                  y={p.bbox[1]}
                  width={p.bbox[2]}
                  height={p.bbox[3]}
                  rx={stroke * 2}
                  fill="none"
                  stroke={result.you.found.includes(t.id) ? 'var(--color-positive)' : 'var(--color-danger)'}
                  strokeWidth={stroke * 1.6}
                  data-testid="truth-box"
                />
              )),
            )}
          {result &&
            data.methods.feature.regions.map((g) => (
              <rect key={g.id} x={g.bbox[0]} y={g.bbox[1]} width={g.bbox[2]} height={g.bbox[3]} fill="none" stroke="var(--color-accent)" strokeWidth={stroke} strokeDasharray={`${stroke * 3} ${stroke * 2.5}`} />
            ))}
          {taps.map(([x, y], i) => {
            const wrong = result?.you.falseAlarms.includes(i)
            return (
              <g key={`${x}-${y}`} data-testid="tap-marker">
                <circle cx={x} cy={y} r={r} fill="rgba(8,9,11,0.55)" stroke={wrong ? 'var(--color-danger)' : 'var(--color-text)'} strokeWidth={stroke} />
                <text x={x} y={y} textAnchor="middle" dominantBaseline="central" fontSize={r * 1.1} fill="var(--color-text)" fontFamily="var(--font-mono)">
                  {i + 1}
                </text>
              </g>
            )
          })}
        </svg>
      </ImageStage>

      <div className="card flex flex-col gap-4 p-4">
        <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
          <Stat label={ui('time')} value={<span data-testid="timer">{formatTime(elapsed)}</span>} />
          <Stat label={ui('yourMarks')} value={<span data-testid="tap-count">{taps.length}</span>} unit={`/ ${ui('differences', { n: truth.changes.length })}`} />
          <Segmented
            label={ui('baseImage')}
            value={base}
            onChange={setBase}
            options={[
              { value: 'before', label: ui('before') },
              { value: 'after', label: ui('after') },
            ]}
          />
        </div>
        <p className="text-sm text-muted" data-testid="game-hint">
          {ui(phase === 'idle' ? 'gameIdle' : phase === 'playing' ? 'gamePlaying' : 'gameRevealed')}
        </p>
        <div className="flex flex-wrap gap-2">
          {phase === 'idle' && (
            <button type="button" className="btn btn-primary" onClick={start} data-testid="game-start">
              {ui('gameStart')}
            </button>
          )}
          {phase === 'playing' && (
            <button type="button" className="btn btn-primary" onClick={reveal} data-testid="game-reveal">
              {ui('gameReveal')}
            </button>
          )}
          <ResetButton onClick={reset} disabled={phase === 'idle'} />
        </div>
      </div>

      {result && (
        <div className="card flex flex-col gap-4 p-4" data-testid="game-result">
          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <Stat label={ui('you')} value={<span data-testid="score-you">{`${result.you.found.length} / ${result.you.items}`}</span>} />
              <p className="mt-1 text-xs text-muted">
                {ui('wrongTaps', { n: result.you.falseAlarms.length })} · {formatTime(elapsed)}
              </p>
            </div>
            <div>
              <Stat label={ui('aiFeature')} value={<span data-testid="score-ai">{`${result.feature.found.length} / ${result.feature.items}`}</span>} />
              <p className="mt-1 text-xs text-muted">
                {ui('falseAlarms', { n: result.feature.falseAlarms.length })}
                {aiSeconds !== undefined && ` · ${ui('aiTime', { sec: aiSeconds.toFixed(1) })}`}
              </p>
            </div>
            <div>
              <Stat label={ui('aiRgb')} value={<span data-testid="score-rgb">{`${result.rgb.found.length} / ${result.rgb.items}`}</span>} />
              <p className="mt-1 text-xs text-muted">{ui('falseAlarms', { n: result.rgb.falseAlarms.length })}</p>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[20rem] text-left text-sm">
              <thead className="text-xs text-faint">
                <tr>
                  <th className="py-1 pr-2 font-normal">{ui('answer')}</th>
                  <th className="px-2 py-1 text-center font-normal">{ui('you')}</th>
                  <th className="px-2 py-1 text-center font-normal">{ui('aiFeatureShort')}</th>
                  <th className="px-2 py-1 text-center font-normal">{ui('aiRgbShort')}</th>
                </tr>
              </thead>
              <tbody>
                {truth.changes.map((t) => (
                  <tr key={t.id} className="border-t border-line">
                    <td className="py-2 pr-2">
                      <span className="mr-2">{ui.lang === 'ja' ? t.label.ja : t.label.en}</span>
                      <KindBadge kind={t.kind} />
                    </td>
                    <td className="px-2 text-center font-mono">{mark(result.you.found.includes(t.id))}</td>
                    <td className="px-2 text-center font-mono">{mark(result.feature.found.includes(t.id))}</td>
                    <td className="px-2 text-center font-mono">{mark(result.rgb.found.includes(t.id))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-faint">{ui('keyNote')}</p>
        </div>
      )}
    </div>
  )
}
