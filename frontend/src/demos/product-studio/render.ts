/**
 * Canvas 2D rendering of the composed product image. One function draws both the on-screen
 * preview and the full-resolution export; everything is sized relative to the canvas.
 *
 * No ctx.filter (unsupported in Safari): the shadow is a silhouette drawn into a small
 * off-screen buffer, blurred there with a box blur in JS, and scaled back up.
 */
import { BACKGROUND_IDS, HORIZON, luminance, parseHex, seededRandom, type BackgroundId } from './backgrounds'
import {
  blurRadius,
  boxBlur,
  castShadowMatrix,
  groundContact,
  multiply,
  productMatrix,
  scaleMat,
  shadowBufferScale,
  type Mat,
  type Placement,
  type Shadow,
  type Size,
} from './compose'

export interface Scene {
  background: BackgroundId
  customColor: string
  placement: Placement
  shadow: Shadow
}

export interface StudioAssets {
  cutout: CanvasImageSource
  cutoutSize: Size
  /** Contact-line points + convex hull, fractions of the cut-out size. */
  outline: ReadonlyArray<readonly [number, number]>
}

export function isBackgroundId(v: string): v is BackgroundId {
  return (BACKGROUND_IDS as readonly string[]).includes(v)
}

type Ctx = CanvasRenderingContext2D

function fillGradient(ctx: Ctx, g: CanvasGradient, w: number, h: number) {
  ctx.fillStyle = g
  ctx.fillRect(0, 0, w, h)
}

function vertical(ctx: Ctx, h: number, stops: Array<[number, string]>, y0 = 0): CanvasGradient {
  const g = ctx.createLinearGradient(0, y0, 0, h)
  for (const [o, c] of stops) g.addColorStop(o, c)
  return g
}

function radial(ctx: Ctx, cx: number, cy: number, r0: number, r1: number, stops: Array<[number, string]>): CanvasGradient {
  const g = ctx.createRadialGradient(cx, cy, r0, cx, cy, r1)
  for (const [o, c] of stops) g.addColorStop(o, c)
  return g
}

let noiseTile: HTMLCanvasElement | null = null
function getNoiseTile(): HTMLCanvasElement {
  if (noiseTile) return noiseTile
  const size = 160
  const c = document.createElement('canvas')
  c.width = c.height = size
  const ctx = c.getContext('2d')
  if (ctx) {
    const img = ctx.createImageData(size, size)
    const rnd = seededRandom(20261228)
    for (let i = 0; i < size * size; i++) {
      const v = rnd()
      img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v < 0.5 ? 0 : 255
      img.data[i * 4 + 3] = Math.round(Math.abs(v - 0.5) * 2 * 26) // faint: alpha 0–26
    }
    ctx.putImageData(img, 0, 0)
  }
  noiseTile = c
  return c
}

function drawNoise(ctx: Ctx, w: number, h: number, strength: number) {
  const pattern = ctx.createPattern(getNoiseTile(), 'repeat')
  if (!pattern) return
  const k = Math.max(w, h) / 1100 // texture scales with the output so preview and export match
  ctx.save()
  ctx.scale(k, k)
  ctx.globalAlpha = strength
  ctx.fillStyle = pattern
  ctx.fillRect(0, 0, w / k + 1, h / k + 1)
  ctx.restore()
}

export function drawBackground(ctx: Ctx, size: Size, id: BackgroundId, customColor: string): void {
  const { width: w, height: h } = size
  const r = Math.hypot(w, h) / 2
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  ctx.globalAlpha = 1
  ctx.globalCompositeOperation = 'source-over'
  switch (id) {
    case 'white':
      ctx.fillStyle = '#ffffff'
      ctx.fillRect(0, 0, w, h)
      break
    case 'studio': {
      // seamless paper sweep: darker wall, soft bend, bright floor
      const y = HORIZON.studio
      fillGradient(ctx, vertical(ctx, h, [[0, '#c6cace'], [y - 0.14, '#dfe2e5'], [y + 0.04, '#eff0f1'], [1, '#f9f9f9']]), w, h)
      fillGradient(ctx, radial(ctx, w / 2, h * 0.5, 0, r, [[0, 'rgba(255,255,255,0.35)'], [0.55, 'rgba(255,255,255,0)'], [1, 'rgba(20,24,32,0.10)']]), w, h)
      break
    }
    case 'tabletop': {
      const y = Math.round(h * HORIZON.tabletop)
      ctx.fillStyle = vertical(ctx, y, [[0, '#f1ece3'], [1, '#e4dccf']])
      ctx.fillRect(0, 0, w, y)
      ctx.fillStyle = vertical(ctx, h, [[0, '#b4865a'], [1, '#cda477']], y)
      ctx.fillRect(0, y, w, h - y)
      // wood grain: thin horizontal streaks, denser towards the back (perspective)
      const rnd = seededRandom(8)
      for (let i = 0; i < 90; i++) {
        const t = rnd() ** 1.6
        const gy = y + t * (h - y)
        const gh = Math.max(1, (0.0012 + 0.004 * t * rnd()) * h)
        const x0 = rnd() * w * 0.6 - w * 0.1
        const gw = w * (0.3 + rnd() * 0.9)
        ctx.fillStyle = rnd() < 0.5 ? `rgba(96,58,28,${(0.05 + rnd() * 0.1).toFixed(3)})` : `rgba(255,236,205,${(0.04 + rnd() * 0.08).toFixed(3)})`
        ctx.fillRect(x0, gy, gw, gh)
      }
      // the wall meets the table: a soft occlusion shadow on both sides of the seam
      ctx.fillStyle = vertical(ctx, y, [[0, 'rgba(60,40,20,0)'], [1, 'rgba(60,40,20,0.16)']], y - h * 0.06)
      ctx.fillRect(0, y - h * 0.06, w, h * 0.06)
      ctx.fillStyle = vertical(ctx, y + h * 0.05, [[0, 'rgba(40,22,8,0.28)'], [1, 'rgba(40,22,8,0)']], y)
      ctx.fillRect(0, y, w, h * 0.05)
      fillGradient(ctx, radial(ctx, w / 2, h * 0.55, r * 0.35, r, [[0, 'rgba(0,0,0,0)'], [1, 'rgba(30,18,8,0.2)']]), w, h)
      drawNoise(ctx, w, h, 0.5)
      break
    }
    case 'pastel': {
      const g = ctx.createLinearGradient(0, 0, w, h)
      g.addColorStop(0, '#f7dde3')
      g.addColorStop(1, '#dce5f7')
      fillGradient(ctx, g, w, h)
      fillGradient(ctx, radial(ctx, w / 2, h * 0.45, 0, r * 0.9, [[0, 'rgba(255,255,255,0.4)'], [1, 'rgba(255,255,255,0)']]), w, h)
      break
    }
    case 'paper':
      ctx.fillStyle = '#efe8da'
      ctx.fillRect(0, 0, w, h)
      drawNoise(ctx, w, h, 1)
      fillGradient(ctx, radial(ctx, w / 2, h / 2, r * 0.4, r, [[0, 'rgba(0,0,0,0)'], [1, 'rgba(70,50,20,0.14)']]), w, h)
      break
    case 'dark':
      fillGradient(ctx, vertical(ctx, h, [[0, '#3b3e45'], [0.62, '#25272c'], [1, '#141518']]), w, h)
      fillGradient(ctx, radial(ctx, w / 2, h * 0.5, 0, r * 0.8, [[0, 'rgba(255,255,255,0.10)'], [1, 'rgba(255,255,255,0)']]), w, h)
      break
    case 'custom':
      ctx.fillStyle = parseHex(customColor) ? customColor : '#ffffff'
      ctx.fillRect(0, 0, w, h)
      break
  }
}

/** How strongly a black shadow reads on this background: lighter on dark backdrops. */
function shadowGain(id: BackgroundId, customColor: string): number {
  if (id === 'dark') return 1.5
  if (id === 'custom') {
    const rgb = parseHex(customColor)
    return rgb && luminance(rgb) < 0.2 ? 1.5 : 1
  }
  return 1
}

let buffer: HTMLCanvasElement | null = null

/**
 * Draw `silhouette` (anything opaque) blurred and tinted black at `opacity`.
 * The silhouette is rasterised at a reduced scale, its alpha channel is box-blurred in JS
 * and the result is stretched back over the canvas.
 */
function drawBlurred(ctx: Ctx, size: Size, blurPx: number, opacity: number, silhouette: (b: Ctx, k: Mat) => void): void {
  if (opacity <= 0.002) return
  const k = shadowBufferScale(size, blurPx)
  const bw = Math.max(2, Math.ceil(size.width * k))
  const bh = Math.max(2, Math.ceil(size.height * k))
  buffer ??= document.createElement('canvas')
  if (buffer.width !== bw || buffer.height !== bh) {
    buffer.width = bw
    buffer.height = bh
  }
  const b = buffer.getContext('2d', { willReadFrequently: true })
  if (!b) return
  b.setTransform(1, 0, 0, 1, 0, 0)
  b.globalAlpha = 1
  b.clearRect(0, 0, bw, bh)
  silhouette(b, scaleMat(k))
  b.setTransform(1, 0, 0, 1, 0, 0)
  const img = b.getImageData(0, 0, bw, bh)
  const alpha = new Float32Array(bw * bh)
  for (let i = 0; i < alpha.length; i++) alpha[i] = img.data[i * 4 + 3]!
  boxBlur(alpha, bw, bh, Math.max(1, blurPx * k * 0.6))
  const a = Math.min(1, opacity)
  for (let i = 0; i < alpha.length; i++) {
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = 0
    img.data[i * 4 + 3] = alpha[i]! * a
  }
  b.putImageData(img, 0, 0)
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(buffer, 0, 0, bw, bh, 0, 0, size.width, size.height)
}

function set(ctx: Ctx, m: Mat) {
  ctx.setTransform(m[0], m[1], m[2], m[3], m[4], m[5])
}

export function drawShadow(ctx: Ctx, size: Size, scene: Scene, assets: StudioAssets, m: Mat): void {
  const { strength, angle, blur } = scene.shadow
  if (strength <= 0) return
  const gain = shadowGain(scene.background, scene.customColor)
  const ground = groundContact(m, assets.outline, assets.cutoutSize)
  const px = blurRadius(blur, size)
  const { width: cw, height: ch } = assets.cutoutSize
  // cast shadow: the silhouette laid onto the ground, hinged at the product's foot
  const cast = multiply(castShadowMatrix(ground.y, angle), m)
  drawBlurred(ctx, size, px, strength * 0.7 * gain, (b, k) => {
    set(b, multiply(k, cast))
    b.drawImage(assets.cutout, 0, 0, cw, ch)
  })
  // contact shadow: a tight dark ellipse where the product touches the ground
  const short = Math.min(size.width, size.height)
  const rx = Math.max((ground.right - ground.left) / 2, short * 0.02) * 1.03
  const ry = Math.max(rx * 0.11, short * 0.008)
  drawBlurred(ctx, size, px * 0.4 + short * 0.004, strength * 0.95 * gain, (b, k) => {
    set(b, k)
    b.fillStyle = '#000'
    b.beginPath()
    b.ellipse((ground.left + ground.right) / 2, ground.y - ry * 0.25, rx, ry, 0, 0, Math.PI * 2)
    b.fill()
  })
}

/** Background → shadow → product, onto a canvas of the given pixel size. */
export function renderScene(ctx: Ctx, size: Size, scene: Scene, assets: StudioAssets): void {
  drawBackground(ctx, size, scene.background, scene.customColor)
  const m = productMatrix(scene.placement, assets.cutoutSize, size)
  drawShadow(ctx, size, scene, assets, m)
  set(ctx, m)
  ctx.globalAlpha = 1
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(assets.cutout, 0, 0, assets.cutoutSize.width, assets.cutoutSize.height)
  ctx.setTransform(1, 0, 0, 1, 0, 0)
}

export function canvasToBlob(canvas: HTMLCanvasElement, type: string, quality?: number): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('canvas export failed'))), type, quality)
  })
}

/** Does this browser really encode WebP from a canvas? (Older Safari silently returns PNG.) */
export async function canEncodeWebp(): Promise<boolean> {
  try {
    const c = document.createElement('canvas')
    c.width = c.height = 2
    c.getContext('2d')?.fillRect(0, 0, 2, 2)
    return (await canvasToBlob(c, 'image/webp', 0.8)).type === 'image/webp'
  } catch {
    return false
  }
}
