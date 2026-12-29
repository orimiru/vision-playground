import { useEffect, useRef } from 'react'
import { ImageStage } from '@/components/ImageStage'
import { cellColor, EMPTY_COLOR, rectCorners, type Rect } from './fill'

export type MapLayer = 'estimate' | 'truth' | 'diff'

/** Pixels per cell so that the canvas is at least ~640 px wide. */
const cellPixels = (nx: number) => Math.max(4, Math.ceil(640 / nx))

/**
 * Top view of the height map. The canvas is drawn with +y up, so the side nearest to the
 * overview camera is at the bottom, like in the photo. Tap → floor position in metres.
 */
export function HeightMapView({
  layer,
  height,
  truth,
  seen,
  nx,
  ny,
  cell,
  limit,
  threshold,
  rects,
  selected,
  onPick,
  label,
}: {
  layer: MapLayer
  height: Uint16Array
  truth: Uint16Array
  seen: Uint8Array
  nx: number
  ny: number
  cell: number
  limit: number
  threshold: number
  rects: Rect[]
  selected: number | null
  onPick: (x: number, y: number) => void
  label: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const s = cellPixels(nx)
  const w = nx * s
  const h = ny * s

  useEffect(() => {
    const ctx = ref.current?.getContext('2d')
    if (!ctx) return
    ctx.fillStyle = '#0b0d10'
    ctx.fillRect(0, 0, w, h)
    const src = layer === 'truth' ? truth : height
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i
        const y = (ny - 1 - j) * s
        if (layer === 'diff') {
          const d = (height[k]! - truth[k]!) / 1000
          const a = Math.min(1, Math.abs(d) / 0.3)
          if (a < 0.08) continue
          ctx.fillStyle = d > 0 ? `rgba(248,113,113,${a})` : `rgba(96,165,250,${a})`
          ctx.fillRect(i * s, y, s, s)
          continue
        }
        const m = src[k]! / 1000
        const [r, g, b] = cellColor(m, threshold, limit)
        const empty = m <= threshold
        ctx.fillStyle = empty ? `rgba(${EMPTY_COLOR[0]},${EMPTY_COLOR[1]},${EMPTY_COLOR[2]},0.2)` : `rgb(${r},${g},${b})`
        ctx.fillRect(i * s, y, s, s)
        // cells no camera measured: a small dark dot, so inferred heights are not passed off as measured
        if (layer === 'estimate' && !seen[k]) {
          ctx.fillStyle = 'rgba(8,9,11,0.55)'
          ctx.fillRect(i * s + s * 0.3, y + s * 0.3, s * 0.4, s * 0.4)
        }
      }
    }
  }, [layer, height, truth, seen, nx, ny, s, w, h, limit, threshold])

  const toPx = ([x, y]: [number, number]) => `${(x / cell) * s},${h - (y / cell) * s}`

  return (
    <ImageStage width={w} height={h} label={label} onTap={(px, py) => onPick((px / s) * cell, ((h - py) / s) * cell)}>
      <canvas ref={ref} width={w} height={h} data-testid="heightmap" data-layer={layer} />
      <svg viewBox={`0 0 ${w} ${h}`} aria-hidden="true" data-testid="heightmap-rects">
        {layer !== 'diff' &&
          rects.map((r, i) => (
            <polygon
              key={i}
              points={rectCorners(r).map(toPx).join(' ')}
              fill={i === selected ? 'rgba(255,255,255,0.18)' : 'none'}
              stroke={i === selected ? '#ffffff' : 'rgba(8,9,11,0.55)'}
              strokeWidth={i === selected ? Math.max(2, w / 260) : Math.max(1, w / 640)}
            />
          ))}
      </svg>
    </ImageStage>
  )
}
