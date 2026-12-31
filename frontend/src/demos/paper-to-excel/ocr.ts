/**
 * Pre- and post-processing around the two small OCR models of the "your own photo" mode
 * (PP-OCRv5 mobile: text-line detection + recognition), in plain TypeScript. Port of the
 * evaluation reference (outputs/ondevice-eval/ocr/light_ocr.py; the functions are copied
 * into fixtures/make_cv_fixtures.py, which ocr.test.ts checks against) and of the two fixed
 * text clean-up rules of the offline pipeline.
 */
import { resample } from '@/lib/ondevice/image'
import { connectedComponents, roundHalfEven, type Planes } from './cv'

export const DET_MEAN = [0.485, 0.456, 0.406] as const
export const DET_STD = [0.229, 0.224, 0.225] as const
export const DET_CONFIG = { thresh: 0.3, boxThresh: 0.6, unclip: 1.5 } as const
export const REC_HEIGHT = 48
export const REC_MIN_WIDTH = 320
export const REC_MAX_WIDTH = 3200

/** Detector input size: long side ≤ `longSide`, both sides a multiple of 32. */
export function detSize(w: number, h: number, longSide: number): [number, number] {
  const sc = Math.min(1, longSide / Math.max(w, h))
  return [Math.max(32, roundHalfEven((w * sc) / 32) * 32), Math.max(32, roundHalfEven((h * sc) / 32) * 32)]
}

/** Detector tensor (1 × 3 × nh × nw, channels B, G, R, ImageNet mean / std applied in that order, as PaddleOCR does). */
export function detInput(page: Planes, nw: number, nh: number): Float32Array<ArrayBuffer> {
  const n = nw * nh
  const out = new Float32Array(new ArrayBuffer(12 * n))
  const src = [page.b, page.g, page.r]
  for (let c = 0; c < 3; c++) {
    const plane = resample(src[c]!, page.width, page.height, 1, nw, nh)
    const m = DET_MEAN[c]!
    const s = DET_STD[c]!
    for (let i = 0; i < n; i++) out[c * n + i] = (plane[i]! / 255 - m) / s
  }
  return out
}

export interface DetBox {
  /** x0, y0, x1, y1 in page pixels. */
  bbox: [number, number, number, number]
  score: number
}

/**
 * Probability map → text-line boxes: threshold, 8-connected components, axis-aligned box,
 * expanded by the DB "unclip" distance of a rectangle. (Axis-aligned on purpose: the page
 * was straightened first.)
 */
export function detBoxes(prob: Float32Array, nw: number, nh: number, w: number, h: number, cfg: { thresh: number; boxThresh: number; unclip: number } = DET_CONFIG): DetBox[] {
  const mask = new Uint8Array(nw * nh)
  for (let i = 0; i < mask.length; i++) mask[i] = prob[i]! > cfg.thresh ? 1 : 0
  const cc = connectedComponents(mask, nw, nh)
  const sum = new Float64Array(cc.count)
  for (let i = 0; i < mask.length; i++) {
    const l = cc.labels[i]!
    if (l) sum[l]! += prob[i]!
  }
  const fx = w / nw
  const fy = h / nh
  const boxes: DetBox[] = []
  for (let l = 1; l < cc.count; l++) {
    const bw = cc.x1[l]! - cc.x0[l]!
    const bh = cc.y1[l]! - cc.y0[l]!
    if (bw < 3 || bh < 3) continue
    const score = sum[l]! / cc.area[l]!
    if (score < cfg.boxThresh) continue
    const d = (bw * bh * cfg.unclip) / (2 * (bw + bh))
    boxes.push({
      bbox: [Math.max(0, (cc.x0[l]! - d) * fx), Math.max(0, (cc.y0[l]! - d) * fy), Math.min(w, (cc.x1[l]! + d) * fx), Math.min(h, (cc.y1[l]! + d) * fy)],
      score,
    })
  }
  const key = (b: DetBox) => roundHalfEven(b.bbox[1] / 10)
  return boxes.sort((a, b) => key(a) - key(b) || a.bbox[0] - b.bbox[0])
}

/** Integer crop rectangle of a box (Python `int(round(v))`), or null when it is too small to read. */
export function cropRect(bbox: readonly [number, number, number, number], w: number, h: number): [number, number, number, number] | null {
  const x0 = Math.max(0, roundHalfEven(bbox[0]))
  const y0 = Math.max(0, roundHalfEven(bbox[1]))
  const x1 = Math.min(w, roundHalfEven(bbox[2]))
  const y1 = Math.min(h, roundHalfEven(bbox[3]))
  return x1 - x0 < 4 || y1 - y0 < 4 ? null : [x0, y0, x1, y1]
}

export interface RecInput {
  /** 1 × 3 × 48 × width, channels B, G, R, values (v / 255 − 0.5) / 0.5, zero-padded on the right. */
  data: Float32Array<ArrayBuffer>
  width: number
  /** Columns that hold the image. */
  imageWidth: number
}

/**
 * Recogniser tensor for one text line: the crop scaled to 48 px height with bilinear
 * interpolation (pixel centres aligned, like `cv2.resize(…, INTER_LINEAR)`), padded to at
 * least 320 px width.
 */
export function recInput(page: Planes, rect: readonly [number, number, number, number]): RecInput {
  const [x0, y0, x1, y1] = rect
  const w = x1 - x0
  const h = y1 - y0
  const tw = Math.min(REC_MAX_WIDTH, Math.max(1, Math.ceil((REC_HEIGHT * w) / h)))
  const width = Math.max(REC_MIN_WIDTH, tw)
  const n = REC_HEIGHT * width
  const data = new Float32Array(new ArrayBuffer(12 * n))
  const src = [page.b, page.g, page.r]
  // OpenCV's 8-bit bilinear resize: 11-bit integer weights, positions computed in float32
  const sx = w / tw
  const sy = h / REC_HEIGHT
  const xa = new Int32Array(tw)
  const xb = new Int32Array(tw)
  const wa = new Int32Array(tw)
  const wb = new Int32Array(tw)
  for (let x = 0; x < tw; x++) {
    let f = Math.fround((x + 0.5) * sx - 0.5)
    let i = Math.floor(f)
    f = Math.fround(f - i)
    if (i < 0) {
      f = 0
      i = 0
    }
    if (i >= w - 1) {
      f = 0
      i = w - 1
    }
    xa[x] = x0 + i
    xb[x] = x0 + Math.min(w - 1, i + 1)
    wa[x] = roundHalfEven(Math.fround(1 - f) * 2048)
    wb[x] = roundHalfEven(f * 2048)
  }
  for (let y = 0; y < REC_HEIGHT; y++) {
    let f = Math.fround((y + 0.5) * sy - 0.5)
    let i = Math.floor(f)
    f = Math.fround(f - i)
    if (i < 0) {
      f = 0
      i = 0
    }
    if (i >= h - 1) {
      f = 0
      i = h - 1
    }
    const ra = (y0 + i) * page.width
    const rb = (y0 + Math.min(h - 1, i + 1)) * page.width
    const b0 = roundHalfEven(Math.fround(1 - f) * 2048)
    const b1 = roundHalfEven(f * 2048)
    for (let c = 0; c < 3; c++) {
      const p = src[c]!
      const o = c * n + y * width
      for (let x = 0; x < tw; x++) {
        const top = p[ra + xa[x]!]! * wa[x]! + p[ra + xb[x]!]! * wb[x]!
        const bot = p[rb + xa[x]!]! * wa[x]! + p[rb + xb[x]!]! * wb[x]!
        const v = (((b0 * (top >> 4)) >> 16) + ((b1 * (bot >> 4)) >> 16) + 2) >> 2
        data[o + x] = (v / 255 - 0.5) / 0.5
      }
    }
  }
  return { data, width, imageWidth: tw }
}

/** Character table of the recogniser: index 0 is the CTC blank, the last entry a space. */
export function parseDict(text: string): string[] {
  const lines = text.split('\n')
  if (lines[lines.length - 1] === '') lines.pop()
  return ['<blank>', ...lines.map((l) => l.replace(/\r$/, '')), ' ']
}

/** Greedy CTC decoding of `steps × classes` probabilities. The score is the mean probability of the emitted characters. */
export function ctcDecode(out: Float32Array, steps: number, classes: number, chars: readonly string[]): { text: string; score: number } {
  let text = ''
  let sum = 0
  let n = 0
  let prev = 0
  for (let t = 0; t < steps; t++) {
    const row = t * classes
    let best = 0
    let p = out[row]!
    for (let k = 1; k < classes; k++) {
      const v = out[row + k]!
      if (v > p) {
        p = v
        best = k
      }
    }
    if (best !== 0 && best !== prev) {
      text += chars[best] ?? ''
      sum += p
      n++
    }
    prev = best
  }
  return { text, score: n ? sum / n : 0 }
}

// ------------------------------------------------------------------ text clean-up (same two fixed rules as the offline pipeline)

/**
 * Rule 1: the recogniser is a joint Chinese / Japanese model and sometimes emits a shape
 * that is not used in Japanese. `map` (public/demos/paper-to-excel/models/japanize_map.json)
 * lists, for every such character of the model's alphabet, the Japanese form.
 */
export function japanize(text: string, map: Readonly<Record<string, string>>): string {
  let out = ''
  for (const ch of text) out += map[ch] ?? ch
  return out
}

const LOOKALIKES: Readonly<Record<string, string>> = {
  一: 'ー', 口: 'ロ', 力: 'カ', 夕: 'タ', 卜: 'ト', 才: 'オ', 儿: 'ル',
  匕: 'ヒ', 厶: 'ム', 乂: 'メ', '-': 'ー', '—': 'ー', '―': 'ー',
} // prettier-ignore
const DASHES = '-—―'
const isKatakana = (ch: string) => (ch >= 'ァ' && ch <= 'ヺ') || ch === 'ー'
const isAsciiAlnum = (ch: string) => /^[0-9A-Za-z]$/.test(ch)

/**
 * Rule 2: katakana look-alikes (一→ー, 口→ロ, 力→カ …) inside katakana words — port of
 * `postprocess.fix_katakana_lookalikes`, including its known over-correction ("ビル一階").
 */
export function fixKatakanaLookalikes(text: string): string {
  const chars = [...text]
  const n = chars.length
  const inRun = (ch: string) => isKatakana(ch) || ch in LOOKALIKES
  let i = 0
  while (i < n) {
    if (!inRun(chars[i]!)) {
      i++
      continue
    }
    let j = i
    while (j < n && inRun(chars[j]!)) j++
    if (chars.slice(i, j).some(isKatakana)) {
      for (let k = i; k < j; k++) {
        const rep = LOOKALIKES[chars[k]!]
        if (rep === undefined) continue
        if (rep === 'ー' && k === i) continue
        if (DASHES.includes(chars[k]!) && k + 1 < n && isAsciiAlnum(chars[k + 1]!)) continue
        chars[k] = rep
      }
    }
    i = j
  }
  return chars.join('')
}

export const cleanText = (raw: string, map: Readonly<Record<string, string>>): string => fixKatakanaLookalikes(japanize(raw, map))
