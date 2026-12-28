import { useEffect, useRef, useState } from 'react'

/**
 * Magnified view of the picture around an image point, with a crosshair on the point.
 * `span` is how many image pixels the loupe shows across.
 */
export function LoupeCanvas({
  image,
  overlay,
  x,
  y,
  span,
  size,
  ok,
}: {
  image: HTMLImageElement | null
  /** Optional second layer (the depth preview) blended on top. */
  overlay?: HTMLImageElement | null
  x: number
  y: number
  span: number
  size: number
  ok: boolean
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [loads, setLoads] = useState(0)
  useEffect(() => {
    const pending = [image, overlay].filter((i): i is HTMLImageElement => !!i && !i.complete)
    const bump = () => setLoads((n) => n + 1)
    for (const i of pending) i.addEventListener('load', bump, { once: true })
    return () => pending.forEach((i) => i.removeEventListener('load', bump))
  }, [image, overlay])
  useEffect(() => {
    const canvas = ref.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return
    const px = canvas.width
    ctx.fillStyle = '#050607'
    ctx.fillRect(0, 0, px, px)
    const k = px / span
    ctx.imageSmoothingEnabled = k < 6
    const draw = (img: HTMLImageElement | null | undefined, alpha: number) => {
      if (!img || !img.complete || img.naturalWidth === 0) return
      ctx.globalAlpha = alpha
      // draw the whole picture shifted and scaled so that (x, y) lands in the centre
      ctx.drawImage(img, px / 2 - x * k, px / 2 - y * k, img.naturalWidth * k, img.naturalHeight * k)
      ctx.globalAlpha = 1
    }
    draw(image, 1)
    draw(overlay, 0.6)
    const c = px / 2
    ctx.lineWidth = Math.max(2, px / 80)
    for (const [color, w] of [['rgba(8,9,11,0.9)', 2.4], [ok ? '#22d3ee' : '#f87171', 1]] as const) {
      ctx.strokeStyle = color
      ctx.lineWidth = Math.max(1, (px / 110) * w)
      ctx.beginPath()
      ctx.moveTo(c - px * 0.28, c)
      ctx.lineTo(c - px * 0.06, c)
      ctx.moveTo(c + px * 0.06, c)
      ctx.lineTo(c + px * 0.28, c)
      ctx.moveTo(c, c - px * 0.28)
      ctx.lineTo(c, c - px * 0.06)
      ctx.moveTo(c, c + px * 0.06)
      ctx.lineTo(c, c + px * 0.28)
      ctx.stroke()
    }
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(c - 1, c - 1, 2, 2)
  }, [image, overlay, x, y, span, ok, loads])
  return <canvas ref={ref} width={size * 2} height={size * 2} style={{ width: size, height: size }} className="block" data-testid="loupe-canvas" />
}

export const LOUPE_SIZE = 116

/** Floating loupe that follows the finger (above it) or the mouse cursor (beside it). */
export function FloatingLoupe({
  left,
  top,
  touch,
  boundsWidth,
  caption,
  ok,
  children,
}: {
  left: number
  top: number
  touch: boolean
  boundsWidth: number
  caption: string
  ok: boolean
  children: React.ReactNode
}) {
  const half = LOUPE_SIZE / 2
  const gap = touch ? 56 : 22
  let x = touch ? left - half : left + gap
  if (!touch && x + LOUPE_SIZE > boundsWidth) x = left - gap - LOUPE_SIZE
  x = Math.min(Math.max(x, 4), Math.max(4, boundsWidth - LOUPE_SIZE - 4))
  let y = top - gap - LOUPE_SIZE
  if (y < 4) y = top + gap + (touch ? 12 : 0)
  return (
    <div className="pointer-events-none absolute z-10 flex flex-col items-center gap-1" style={{ left: x, top: y, width: LOUPE_SIZE }} data-testid="loupe" aria-hidden="true">
      <div className={`overflow-hidden rounded-full border-2 shadow-lg shadow-black/60 ${ok ? 'border-accent' : 'border-danger'}`}>{children}</div>
      <span className={`whitespace-nowrap rounded-full bg-ink/90 px-2 py-0.5 font-mono text-[0.7rem] ${ok ? 'text-text' : 'text-danger'}`}>{caption}</span>
    </div>
  )
}
