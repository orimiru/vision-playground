/**
 * Manual fallback for page detection: the visitor drags four handles onto the corners of
 * the sheet. Handles are 44 px touch targets, also movable with the arrow keys.
 */
import { useRef, type KeyboardEvent, type PointerEvent } from 'react'
import { useDemoText } from '@/hooks/useDemoText'
import type { Pt, Quad } from './cv'

const NAMES = ['tl', 'tr', 'br', 'bl'] as const

export function CornerEditor({ url, width, height, quad, onChange }: { url: string; width: number; height: number; quad: Quad; onChange: (q: Quad) => void }) {
  const ui = useDemoText('paper-to-excel')
  const box = useRef<HTMLDivElement>(null)
  const drag = useRef<number | null>(null)

  const move = (i: number, p: Pt) => {
    const next = quad.map((q) => [...q]) as Quad
    next[i] = [Math.min(width, Math.max(0, p[0])), Math.min(height, Math.max(0, p[1]))]
    onChange(next)
  }
  const onPointerMove = (i: number) => (e: PointerEvent<HTMLButtonElement>) => {
    if (drag.current !== i || !box.current) return
    const r = box.current.getBoundingClientRect()
    move(i, [((e.clientX - r.left) / r.width) * width, ((e.clientY - r.top) / r.height) * height])
  }
  const onKeyDown = (i: number) => (e: KeyboardEvent<HTMLButtonElement>) => {
    const step = (e.shiftKey ? 20 : 4) * (width / 1000)
    const d: Record<string, Pt> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }
    const v = d[e.key]
    if (!v) return
    e.preventDefault()
    move(i, [quad[i]![0] + v[0], quad[i]![1] + v[1]])
  }

  return (
    <div ref={box} className="relative mx-auto w-full max-w-md select-none overflow-hidden rounded-xl border border-line" data-testid="corner-editor" data-quad={JSON.stringify(quad)}>
      <img src={url} alt={ui('own.corners.imageAlt')} draggable={false} className="block h-auto w-full" style={{ aspectRatio: `${width} / ${height}` }} />
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true" className="pointer-events-none absolute inset-0 h-full w-full">
        <polygon points={quad.map((p) => p.join(',')).join(' ')} fill="rgba(34,211,238,0.14)" stroke="#22d3ee" strokeWidth={2} vectorEffect="non-scaling-stroke" />
      </svg>
      {quad.map((p, i) => (
        <button
          key={NAMES[i]}
          type="button"
          aria-label={ui(`own.corners.${NAMES[i]!}`)}
          data-testid={`corner-${NAMES[i]!}`}
          className="absolute flex h-11 w-11 -translate-x-1/2 -translate-y-1/2 cursor-grab touch-none items-center justify-center rounded-full focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent active:cursor-grabbing"
          style={{ left: `${(p[0] / width) * 100}%`, top: `${(p[1] / height) * 100}%` }}
          onPointerDown={(e) => {
            drag.current = i
            e.currentTarget.setPointerCapture(e.pointerId)
          }}
          onPointerMove={onPointerMove(i)}
          onPointerUp={() => (drag.current = null)}
          onPointerCancel={() => (drag.current = null)}
          onKeyDown={onKeyDown(i)}
        >
          <span className="h-5 w-5 rounded-full border-2 border-accent bg-ink/70" />
        </button>
      ))}
    </div>
  )
}
