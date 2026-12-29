import { useCallback, useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { clamp } from '@/lib/vec'

interface View {
  scale: number
  x: number
  y: number
}
const IDENTITY: View = { scale: 1, x: 0, y: 0 }
const MAX_SCALE = 8

/** Map a client-space point to image pixel coordinates given the transformed layer's rect. */
export function clientToImage(clientX: number, clientY: number, rect: { left: number; top: number; width: number; height: number }, width: number, height: number) {
  return { x: ((clientX - rect.left) / rect.width) * width, y: ((clientY - rect.top) / rect.height) * height }
}

/**
 * Image-space stage with pinch zoom, drag pan and tap picking.
 * Children are stacked layers (img / canvas / svg) that fill the stage; they should
 * draw in image pixel coordinates (origin top-left) via viewBox or canvas size.
 * At scale 1 a one-finger vertical drag still scrolls the page.
 */
export function ImageStage({
  width,
  height,
  onTap,
  children,
  label,
  maxHeight = '70dvh',
}: {
  width: number
  height: number
  onTap?: (x: number, y: number) => void
  children: ReactNode
  label: string
  maxHeight?: string
}) {
  const outer = useRef<HTMLDivElement>(null)
  const inner = useRef<HTMLDivElement>(null)
  const [view, setView] = useState<View>(IDENTITY)
  const viewRef = useRef(view)
  viewRef.current = view
  const pointers = useRef(new Map<number, { x: number; y: number }>())
  const gesture = useRef<{ startX: number; startY: number; t: number; moved: boolean; pinchDist?: number } | null>(null)

  useEffect(() => setView(IDENTITY), [width, height])

  const apply = useCallback((next: View) => {
    const el = outer.current
    if (!el) return
    const scale = clamp(next.scale, 1, MAX_SCALE)
    const w = el.clientWidth
    const h = el.clientHeight
    setView({ scale, x: clamp(next.x, w - w * scale, 0), y: clamp(next.y, h - h * scale, 0) })
  }, [])

  const zoomAt = useCallback(
    (factor: number, cx?: number, cy?: number) => {
      const el = outer.current
      if (!el) return
      const r = el.getBoundingClientRect()
      const px = cx === undefined ? r.width / 2 : cx - r.left
      const py = cy === undefined ? r.height / 2 : cy - r.top
      const v = viewRef.current
      const scale = clamp(v.scale * factor, 1, MAX_SCALE)
      const k = scale / v.scale
      apply({ scale, x: px - (px - v.x) * k, y: py - (py - v.y) * k })
    },
    [apply],
  )

  useEffect(() => {
    const el = outer.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return // plain wheel keeps scrolling the page
      e.preventDefault()
      zoomAt(Math.exp(-e.deltaY * 0.01), e.clientX, e.clientY)
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [zoomAt])

  const onPointerDown = (e: React.PointerEvent) => {
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    if (pointers.current.size === 1) gesture.current = { startX: e.clientX, startY: e.clientY, t: performance.now(), moved: false }
    else if (gesture.current) gesture.current.moved = true
    if (viewRef.current.scale > 1 || pointers.current.size > 1) outer.current?.setPointerCapture(e.pointerId)
  }

  const onPointerMove = (e: React.PointerEvent) => {
    const prev = pointers.current.get(e.pointerId)
    if (!prev || !gesture.current) return
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    const g = gesture.current
    if (Math.hypot(e.clientX - g.startX, e.clientY - g.startY) > 8) g.moved = true
    const pts = [...pointers.current.values()]
    if (pts.length >= 2) {
      const [a, b] = pts as [{ x: number; y: number }, { x: number; y: number }]
      const dist = Math.hypot(a.x - b.x, a.y - b.y)
      if (g.pinchDist) zoomAt(dist / g.pinchDist, (a.x + b.x) / 2, (a.y + b.y) / 2)
      g.pinchDist = dist
    } else if (viewRef.current.scale > 1) {
      const v = viewRef.current
      apply({ scale: v.scale, x: v.x + e.clientX - prev.x, y: v.y + e.clientY - prev.y })
    }
  }

  const onPointerUp = (e: React.PointerEvent) => {
    const g = gesture.current
    pointers.current.delete(e.pointerId)
    if (pointers.current.size < 2 && g) g.pinchDist = undefined
    if (pointers.current.size > 0 || !g) return
    gesture.current = null
    if (e.type === 'pointercancel' || g.moved || performance.now() - g.t > 600 || !onTap || !inner.current) return
    const p = clientToImage(e.clientX, e.clientY, inner.current.getBoundingClientRect(), width, height)
    if (p.x >= 0 && p.y >= 0 && p.x < width && p.y < height) onTap(p.x, p.y)
  }

  const zoomed = view.scale > 1.001
  const style: CSSProperties = {
    aspectRatio: `${width} / ${height}`,
    maxHeight,
    touchAction: zoomed ? 'none' : 'pan-y',
    cursor: onTap ? 'crosshair' : zoomed ? 'grab' : 'default',
  }

  return (
    <div className="stage mx-auto w-full select-none" style={{ maxWidth: `calc(${maxHeight} * ${width / height})` }}>
      <div
        ref={outer}
        role="img"
        aria-label={label}
        data-testid="image-stage"
        className="relative w-full overflow-hidden"
        style={style}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      >
        <div
          ref={inner}
          className="absolute inset-0 origin-top-left will-change-transform [&>*]:absolute [&>*]:inset-0 [&>*]:h-full [&>*]:w-full"
          style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}
        >
          {children}
        </div>
      </div>
      {/* Below the image, not over it: on a phone an overlay hid objects and swallowed taps meant for them. */}
      <div className="flex justify-end gap-1 border-t border-line p-1.5">
        {zoomed && (
          <button type="button" aria-label="Reset zoom" className="btn !min-h-11 !px-3" onClick={() => setView(IDENTITY)}>
            1×
          </button>
        )}
        <button type="button" aria-label="Zoom out" className="btn !min-h-11 !w-11 !px-0" onClick={() => zoomAt(1 / 1.6)} disabled={!zoomed}>
          −
        </button>
        <button type="button" aria-label="Zoom in" className="btn !min-h-11 !w-11 !px-0" onClick={() => zoomAt(1.6)}>
          +
        </button>
      </div>
    </div>
  )
}
