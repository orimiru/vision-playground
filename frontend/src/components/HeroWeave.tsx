import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'

/**
 * Concept animation for the hero: several coarse, misaligned observations of one
 * scene are registered and merged into a sharp image. Purely procedural — this is an
 * illustration of the burst super-resolution idea, NOT the output of an SR model,
 * and the caption says so.
 */
const W = 320
const H = 200
const FRAMES = 5
const CELL = 10 // low-res pixel size
const DURATION = 5200

function drawScene(ctx: CanvasRenderingContext2D) {
  ctx.fillStyle = '#07090b'
  ctx.fillRect(0, 0, W, H)
  // woven threads
  ctx.lineWidth = 1.2
  for (let i = -H; i < W; i += 14) {
    ctx.strokeStyle = 'rgba(125,211,252,0.28)'
    ctx.beginPath()
    ctx.moveTo(i, 0)
    ctx.lineTo(i + H, H)
    ctx.stroke()
    ctx.strokeStyle = 'rgba(34,211,238,0.2)'
    ctx.beginPath()
    ctx.moveTo(i + H, 0)
    ctx.lineTo(i, H)
    ctx.stroke()
  }
  // fine detail a single coarse frame cannot resolve
  ctx.strokeStyle = '#f4f4f2'
  ctx.lineWidth = 1.5
  for (let r = 14; r <= 62; r += 8) {
    ctx.beginPath()
    ctx.arc(W * 0.3, H * 0.52, r, 0, Math.PI * 2)
    ctx.stroke()
  }
  ctx.fillStyle = '#22d3ee'
  ctx.fillRect(W * 0.3 - 5, H * 0.52 - 5, 10, 10)
  ctx.fillStyle = '#f4f4f2'
  ctx.font = '600 34px ui-sans-serif, system-ui, sans-serif'
  ctx.textBaseline = 'middle'
  ctx.fillText('織 見', W * 0.56, H * 0.4)
  ctx.font = '500 11px ui-monospace, monospace'
  ctx.fillStyle = '#9aa1ab'
  ctx.fillText('ORI · MIRU', W * 0.565, H * 0.62)
  for (let i = 0; i < 9; i++) ctx.fillRect(W * 0.565 + i * 9, H * 0.72, i % 2 ? 2 : 5, 12)
}

function lowRes(scene: HTMLCanvasElement, dx: number, dy: number): HTMLCanvasElement {
  const small = document.createElement('canvas')
  small.width = W / CELL
  small.height = H / CELL
  const s = small.getContext('2d')!
  s.imageSmoothingEnabled = true
  s.drawImage(scene, dx, dy, W, H, 0, 0, small.width, small.height)
  return small
}

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2)

export function HeroWeave() {
  const { t } = useTranslation()
  const ref = useRef<HTMLCanvasElement>(null)
  const [run, setRun] = useState(0)

  useEffect(() => {
    const canvas = ref.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = W * dpr
    canvas.height = H * dpr
    ctx.scale(dpr, dpr)

    const scene = document.createElement('canvas')
    scene.width = W
    scene.height = H
    drawScene(scene.getContext('2d')!)
    // each observation samples the scene with a different sub-cell shift
    const shifts = Array.from({ length: FRAMES }, (_, i) => ({ dx: ((i * 37) % CELL) - CELL / 2, dy: ((i * 53) % CELL) - CELL / 2 }))
    const frames = shifts.map((s) => lowRes(scene, s.dx, s.dy))
    const scatter = shifts.map((_, i) => {
      const a = (i / FRAMES) * Math.PI * 2 + 0.6
      return { x: Math.cos(a) * 46, y: Math.sin(a) * 26, rot: (i - 2) * 0.035 }
    })

    const draw = (p: number) => {
      const align = ease(Math.min(1, p / 0.55))
      const merge = ease(Math.min(1, Math.max(0, (p - 0.5) / 0.4)))
      ctx.globalAlpha = 1
      ctx.fillStyle = '#07090b'
      ctx.fillRect(0, 0, W, H)
      ctx.imageSmoothingEnabled = false
      frames.forEach((f, i) => {
        const s = scatter[i]!
        const sh = shifts[i]!
        ctx.save()
        ctx.globalAlpha = (1 - merge) * (0.35 + 0.65 / FRAMES)
        ctx.translate(W / 2 + s.x * (1 - align), H / 2 + s.y * (1 - align))
        ctx.rotate(s.rot * (1 - align))
        ctx.drawImage(f, -W / 2 - sh.dx * align, -H / 2 - sh.dy * align, W, H)
        ctx.restore()
      })
      ctx.imageSmoothingEnabled = true
      ctx.globalAlpha = merge
      ctx.drawImage(scene, 0, 0)
      ctx.globalAlpha = 1
    }

    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      draw(1)
      return
    }
    let raf = 0
    const start = performance.now()
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / DURATION)
      draw(p)
      if (p < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [run])

  return (
    <figure className="w-full">
      <div className="stage">
        <canvas ref={ref} className="block w-full" style={{ aspectRatio: `${W} / ${H}` }} role="img" aria-label={t('home.heroCaption')} />
        <button type="button" onClick={() => setRun((n) => n + 1)} className="btn absolute bottom-2 right-2 !min-h-9 bg-ink/70 text-xs backdrop-blur">
          {t('home.heroReplay')}
        </button>
      </div>
      <figcaption className="mt-2 text-xs leading-relaxed text-faint">{t('home.heroCaption')}</figcaption>
    </figure>
  )
}
