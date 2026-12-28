import { useEffect, useRef, useState } from 'react'
import { heatColor, mapToCanvas, nearestMapPoint, type MapFrame } from './search'

const PAD = 14

/**
 * 2-D scatter of the region embeddings (PCA). Regions that look alike to the model sit
 * close together. With a query selected, points are coloured by score and the query word
 * is drawn as a diamond. Tapping a point reports the nearest region.
 */
export function SemanticMap({
  points,
  scores,
  matches,
  focused,
  queryPoint,
  queryLabel,
  onPick,
  label,
}: {
  points: ReadonlyArray<readonly [number, number]>
  scores: Float32Array | null
  matches: ReadonlySet<number>
  focused: number | null
  queryPoint: readonly [number, number] | null
  queryLabel: string | null
  onPick: (region: number) => void
  label: string
}) {
  const wrap = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState(320)

  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const update = () => setSize(Math.max(200, Math.min(520, Math.round(el.clientWidth))))
    update()
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const height = Math.round(size * 0.72)

  useEffect(() => {
    const c = canvas.current
    const ctx = c?.getContext('2d')
    if (!c || !ctx) return
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    c.width = size * dpr
    c.height = height * dpr
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, size, height)
    const f: MapFrame = { width: size, height, pad: PAD }
    const order = points.map((_, i) => i)
    if (scores) order.sort((a, b) => scores[a]! - scores[b]!)
    for (const i of order) {
      const [x, y] = mapToCanvas(points[i]!, f)
      const hit = matches.has(i)
      ctx.beginPath()
      ctx.arc(x, y, hit ? 5 : 3.2, 0, Math.PI * 2)
      ctx.fillStyle = scores ? heatColor(scores[i]!) : 'rgba(125,211,252,0.7)'
      ctx.fill()
      if (hit) {
        ctx.strokeStyle = '#22d3ee'
        ctx.lineWidth = 1.5
        ctx.stroke()
      }
    }
    if (focused !== null && points[focused]) {
      const [x, y] = mapToCanvas(points[focused], f)
      ctx.beginPath()
      ctx.arc(x, y, 8, 0, Math.PI * 2)
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 2
      ctx.stroke()
    }
    if (queryPoint) {
      const [x, y] = mapToCanvas(queryPoint, f)
      ctx.beginPath()
      ctx.moveTo(x, y - 8)
      ctx.lineTo(x + 8, y)
      ctx.lineTo(x, y + 8)
      ctx.lineTo(x - 8, y)
      ctx.closePath()
      ctx.fillStyle = '#fbbf24'
      ctx.fill()
      ctx.strokeStyle = '#08090b'
      ctx.lineWidth = 1.5
      ctx.stroke()
      if (queryLabel) {
        ctx.font = '12px ui-sans-serif, system-ui, sans-serif'
        const w = ctx.measureText(queryLabel).width
        const tx = Math.min(size - w - 4, Math.max(4, x + 12))
        const ty = Math.min(height - 6, Math.max(14, y + 4))
        ctx.fillStyle = 'rgba(8,9,11,0.8)'
        ctx.fillRect(tx - 3, ty - 12, w + 6, 16)
        ctx.fillStyle = '#fbbf24'
        ctx.fillText(queryLabel, tx, ty)
      }
    }
  }, [points, scores, matches, focused, queryPoint, queryLabel, size, height])

  return (
    <div ref={wrap} className="w-full">
      <canvas
        ref={canvas}
        role="img"
        aria-label={label}
        data-testid="semantic-map"
        style={{ width: size, height, touchAction: 'manipulation' }}
        className="mx-auto block cursor-pointer rounded-[10px] bg-[#050607]"
        onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect()
          const i = nearestMapPoint(e.clientX - r.left, e.clientY - r.top, points, { width: size, height, pad: PAD }, 22)
          if (i >= 0) onPick(i)
        }}
      />
    </div>
  )
}
