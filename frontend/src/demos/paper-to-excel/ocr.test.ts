import { describe, expect, it } from 'vitest'
import type { Planes } from './cv'
import fixtures from './fixtures/cv-fixtures.json'
import { cleanText, cropRect, ctcDecode, detBoxes, detInput, detSize, fixKatakanaLookalikes, japanize, parseDict, recInput } from './ocr'

// Reference values: the evaluation implementation copied into fixtures/make_cv_fixtures.py, and postprocess.fix_katakana_lookalikes.

const bytes = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))
const floats = (b64: string) => new Float32Array(bytes(b64).buffer)
function planes(rgb: Uint8Array, width: number, height: number): Planes {
  const n = width * height
  const p: Planes = { width, height, r: new Uint8Array(n), g: new Uint8Array(n), b: new Uint8Array(n) }
  for (let i = 0; i < n; i++) {
    p.r[i] = rgb[i * 3]!
    p.g[i] = rgb[i * 3 + 1]!
    p.b[i] = rgb[i * 3 + 2]!
  }
  return p
}
const O = fixtures.ocr

describe('text-line detector', () => {
  it.each(O.detSizes)('input size for %i × %i, long side %i', (w, h, long, nw, nh) => {
    expect(detSize(w!, h!, long!)).toEqual([nw, nh])
  })

  it('tensor: B, G, R planes with the ImageNet statistics in that order', () => {
    const page: Planes = { width: 32, height: 32, r: new Uint8Array(1024).fill(255), g: new Uint8Array(1024).fill(128), b: new Uint8Array(1024) }
    const t = detInput(page, 32, 32)
    expect(t.length).toBe(3 * 1024)
    expect(t[0]).toBeCloseTo((0 - 0.485) / 0.229, 5)
    expect(t[1024]).toBeCloseTo((128 / 255 - 0.456) / 0.224, 5)
    expect(t[2048]).toBeCloseTo((1 - 0.406) / 0.225, 5)
  })

  it('boxes from the probability map match the reference', () => {
    const d = O.det
    const got = detBoxes(floats(d.prob), d.nw, d.nh, d.width, d.height)
    expect(got).toHaveLength(d.boxes.length)
    got.forEach((b, i) => {
      b.bbox.forEach((v, k) => expect(v).toBeCloseTo(d.boxes[i]!.bbox[k]!, 6))
      expect(b.score).toBeCloseTo(d.boxes[i]!.detScore, 5)
    })
  })

  it('crop rectangles are clipped and tiny ones dropped', () => {
    expect(cropRect([10.5, 3.4, 60.5, 20.6], 100, 50)).toEqual([10, 3, 60, 21])
    expect(cropRect([-4, -2, 300, 80], 100, 50)).toEqual([0, 0, 100, 50])
    expect(cropRect([10, 10, 13, 40], 100, 50)).toBeNull()
  })
})

describe('recogniser', () => {
  it.each(O.rec)('input tensor for a $width × $height crop', (r) => {
    const got = recInput(planes(bytes(r.rgb), r.width, r.height), [0, 0, r.width, r.height])
    expect(got.width).toBe(r.tensorWidth)
    expect(got.imageWidth).toBe(r.imageWidth)
    const want = bytes(r.tensor)
    let max = 0
    let off = 0
    for (let c = 0; c < 3; c++)
      for (let y = 0; y < 48; y++)
        for (let x = 0; x < got.width; x++) {
          const v = got.data[c * 48 * got.width + y * got.width + x]!
          if (x >= r.imageWidth) {
            expect(v).toBe(0)
            continue
          }
          const d = Math.abs(Math.round(v * 127.5 + 127.5) - want[c * 48 * r.imageWidth + y * r.imageWidth + x]!)
          if (d > max) max = d
          if (d > 0) off++
        }
    // same integer arithmetic as OpenCV's 8-bit resize; its vectorised path rounds a few values the other way
    expect(max).toBeLessThanOrEqual(1)
    expect(off).toBeLessThan(want.length * 0.01)
  })

  it('a crop inside a larger page reads only its own pixels', () => {
    const r = O.rec[0]!
    const inner = planes(bytes(r.rgb), r.width, r.height)
    const W = r.width + 9
    const H = r.height + 7
    const page: Planes = { width: W, height: H, r: new Uint8Array(W * H).fill(255), g: new Uint8Array(W * H).fill(255), b: new Uint8Array(W * H).fill(255) }
    for (let y = 0; y < r.height; y++)
      for (let x = 0; x < r.width; x++)
        for (const k of ['r', 'g', 'b'] as const) page[k][(y + 4) * W + x + 5] = inner[k][y * r.width + x]!
    expect(recInput(page, [5, 4, 5 + r.width, 4 + r.height]).data).toEqual(recInput(inner, [0, 0, r.width, r.height]).data)
  })

  it('greedy CTC decoding', () => {
    const c = O.ctc
    const got = ctcDecode(floats(c.logits), c.steps, c.chars.length, c.chars)
    expect(got.text).toBe(c.text)
    expect(got.score).toBeCloseTo(c.score, 6)
    expect(ctcDecode(new Float32Array(3 * 4).fill(0), 3, 4, ['<blank>', 'a', 'b', ' '])).toEqual({ text: '', score: 0 })
  })

  it('character table: blank first, space last, an ideographic space kept', () => {
    expect(parseDict('\u3000\n一\nA\n')).toEqual(['<blank>', '\u3000', '一', 'A', ' '])
    expect(parseDict('a\r\nb')).toEqual(['<blank>', 'a', 'b', ' '])
  })
})

describe('text clean-up', () => {
  it.each(fixtures.structure.katakana)('katakana look-alikes: %s → %s', (input, want) => {
    expect(fixKatakanaLookalikes(input!)).toBe(want)
  })

  it('maps non-Japanese kanji forms through the shipped table', () => {
    const map = { 单: '単', 额: '額', 册: '冊' }
    expect(japanize('单价 金额 1册', map)).toBe('単价 金額 1冊')
    expect(cleanText('捆包テ一プ', { 捆: '梱' })).toBe('梱包テープ')
  })
})
