/**
 * Getting a visitor's photo into a model: decode + downscale safely, then deterministic
 * (browser-independent) resampling and tensor layout in plain TypeScript.
 */
import { errorText, OnDeviceError } from './errors'

export interface Size {
  width: number
  height: number
}

/** Largest size with the same aspect ratio whose long side is ≤ maxSide (never upscaled). */
export function fitWithin(width: number, height: number, maxSide: number): Size {
  const k = Math.min(1, maxSide / Math.max(width, height))
  return { width: Math.max(1, Math.round(width * k)), height: Math.max(1, Math.round(height * k)) }
}

export interface DecodedPhoto {
  /** The photo, upright, long side ≤ maxSide. The only full-colour copy that is kept. */
  canvas: HTMLCanvasElement
  width: number
  height: number
  /** Size of the file's image after EXIF rotation, before downscaling. */
  originalWidth: number
  originalHeight: number
}

/**
 * Decode a picked / captured / dropped image file and draw it, downscaled, into a canvas.
 *
 * - EXIF orientation: `<img>` decoding applies it in every browser this site supports
 *   (Safari ≥ 13.1, Chrome ≥ 81), and `naturalWidth/Height` and `drawImage` follow it.
 * - Large photos (12–48 MP): the full-size bitmap lives only inside the browser's image
 *   decoder and is dropped right after one `drawImage`; no full-size canvas is ever created
 *   (a 48 MP canvas is 192 MB and fails on phones).
 * - HEIC: decoded where the browser can (Safari); elsewhere the decode fails and the caller
 *   shows the `photo` message. iOS converts HEIC to JPEG for `accept="image/*"` pickers anyway.
 */
export async function decodePhoto(file: Blob, maxSide: number): Promise<DecodedPhoto> {
  if (file.size === 0) throw new OnDeviceError('photo', 'the file is empty')
  if (file.type && !file.type.startsWith('image/')) throw new OnDeviceError('photo', `not an image (${file.type})`)
  const url = URL.createObjectURL(file)
  const img = new Image()
  img.decoding = 'async'
  try {
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve()
      img.onerror = () => reject(new OnDeviceError('photo', `this browser could not decode the image (${file.type || 'unknown type'}, ${file.size} B)`))
      img.src = url
    })
    const ow = img.naturalWidth
    const oh = img.naturalHeight
    if (!ow || !oh) throw new OnDeviceError('photo', 'the image has no size')
    const { width, height } = fitWithin(ow, oh, maxSide)
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new OnDeviceError('photo', 'no 2d canvas context (out of memory?)')
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(img, 0, 0, width, height)
    return { canvas, width, height, originalWidth: ow, originalHeight: oh }
  } catch (e) {
    if (e instanceof OnDeviceError) throw e
    throw new OnDeviceError('photo', errorText(e))
  } finally {
    URL.revokeObjectURL(url)
    img.src = ''
  }
}

/** RGBA pixels of a canvas. */
export function readPixels(canvas: HTMLCanvasElement): ImageData {
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new OnDeviceError('photo', 'no 2d canvas context')
  return ctx.getImageData(0, 0, canvas.width, canvas.height)
}

interface Taps {
  /** first source index per destination index */
  start: Int32Array
  /** number of taps per destination index */
  count: Int32Array
  /** weights, `maxTaps` per destination index */
  weight: Float32Array
  maxTaps: number
}

/** Per-axis resampling table: exact area average when shrinking (OpenCV INTER_AREA), linear when enlarging. */
function axisTaps(src: number, dst: number): Taps {
  const scale = src / dst
  const maxTaps = scale > 1 ? Math.ceil(scale) + 1 : 2
  const start = new Int32Array(dst)
  const count = new Int32Array(dst)
  const weight = new Float32Array(dst * maxTaps)
  for (let i = 0; i < dst; i++) {
    if (scale > 1) {
      const a = i * scale
      const b = Math.min(src, (i + 1) * scale)
      const first = Math.floor(a)
      let n = 0
      for (let s = first; s < b - 1e-9 && s < src && n < maxTaps; s++) weight[i * maxTaps + n++] = (Math.min(b, s + 1) - Math.max(a, s)) / scale
      start[i] = first
      count[i] = n
    } else {
      // pixel centres aligned (OpenCV INTER_LINEAR), edges clamped
      const c = (i + 0.5) * scale - 0.5
      const f = Math.floor(c)
      const t = c - f
      const s0 = Math.min(src - 1, Math.max(0, f))
      const s1 = Math.min(src - 1, Math.max(0, f + 1))
      start[i] = s0
      if (s1 === s0) {
        weight[i * maxTaps] = 1
        count[i] = 1
      } else {
        weight[i * maxTaps] = 1 - t
        weight[i * maxTaps + 1] = t
        count[i] = 2
      }
    }
  }
  return { start, count, weight, maxTaps }
}

/**
 * Resample an interleaved image (`channels` per pixel, any numeric typed array) to
 * `dw × dh`, returning float32 with `keep` channels per pixel (e.g. RGBA in, RGB out).
 * Shrinking averages over the exact source area (same result as OpenCV INTER_AREA);
 * enlarging interpolates linearly (OpenCV INTER_LINEAR).
 */
export function resample(src: ArrayLike<number>, sw: number, sh: number, channels: number, dw: number, dh: number, keep = channels): Float32Array {
  const tx = axisTaps(sw, dw)
  const ty = axisTaps(sh, dh)
  // horizontal pass: sh rows × dw columns
  const tmp = new Float32Array(sh * dw * keep)
  for (let y = 0; y < sh; y++) {
    const row = y * sw * channels
    for (let x = 0; x < dw; x++) {
      const s0 = tx.start[x]!
      const n = tx.count[x]!
      const o = (y * dw + x) * keep
      for (let k = 0; k < n; k++) {
        const w = tx.weight[x * tx.maxTaps + k]!
        const p = row + (s0 + k) * channels
        for (let c = 0; c < keep; c++) tmp[o + c]! += w * src[p + c]!
      }
    }
  }
  const out = new Float32Array(dw * dh * keep)
  for (let y = 0; y < dh; y++) {
    const s0 = ty.start[y]!
    const n = ty.count[y]!
    for (let k = 0; k < n; k++) {
      const w = ty.weight[y * ty.maxTaps + k]!
      const row = (s0 + k) * dw * keep
      const o = y * dw * keep
      for (let i = 0; i < dw * keep; i++) out[o + i]! += w * tmp[row + i]!
    }
  }
  return out
}

export interface NormalizeOptions {
  /** Value that maps to 1 before mean/std (255 for 8-bit input). Default 255. */
  scale?: number
  mean?: readonly [number, number, number]
  std?: readonly [number, number, number]
  /** Emit channels as B, G, R (PaddleOCR-style models). */
  bgr?: boolean
}

/** Interleaved RGB (3 per pixel) → planar NCHW float32 tensor data, `(v / scale − mean) / std`. */
export function rgbToCHW(rgb: ArrayLike<number>, width: number, height: number, opts: NormalizeOptions = {}): Float32Array {
  const scale = opts.scale ?? 255
  const mean = opts.mean ?? [0, 0, 0]
  const std = opts.std ?? [1, 1, 1]
  const n = width * height
  const out = new Float32Array(3 * n)
  for (let c = 0; c < 3; c++) {
    const from = opts.bgr ? 2 - c : c
    const m = mean[c]!
    const s = std[c]!
    const plane = c * n
    for (let i = 0; i < n; i++) out[plane + i] = (rgb[i * 3 + from]! / scale - m) / s
  }
  return out
}

export const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const
export const IMAGENET_STD = [0.229, 0.224, 0.225] as const
