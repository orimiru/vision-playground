import { describe, expect, it } from 'vitest'
import { resample } from '@/lib/ondevice/image'
import fixtures from './fixtures/matte-fixtures.json'
import {
  alphaBbox,
  boxMean,
  choke,
  cleanAlpha,
  contactLine,
  convexHull,
  cutOut,
  decontaminate,
  gaussianBlur,
  labelComponents,
  normalizeMinMax,
  padBbox,
  polygonArea,
  roundHalfEven,
  u2netInput,
} from './matte'

// Reference values come from pipelines/product-studio/ps_matte.py (fixtures/make_matte_fixtures.py).

const bytes = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))
const unit = (b64: string) => Float32Array.from(bytes(b64), (v) => v / 255)
const u8 = (v: number) => Math.floor(Math.min(1, Math.max(0, v)) * 255 + 0.5)

/** Largest difference in 8-bit steps, and how many values differ by more than one step. */
function compare(got: ArrayLike<number>, want: Uint8Array) {
  expect(got.length).toBe(want.length)
  let max = 0
  let off = 0
  for (let i = 0; i < want.length; i++) {
    const d = Math.abs(u8(got[i]!) - want[i]!)
    if (d > max) max = d
    if (d > 1) off++
  }
  return { max, off }
}

const CFG = { chokeSigma: fixtures.config.choke_sigma, pad: fixtures.config.pad, contactBands: fixtures.config.contact_bands }

describe.each(fixtures.samples)('matte clean-up matches the Python pipeline — $id', (s) => {
  const w = s.width
  const h = s.height
  const alpha = unit(s.alpha)
  const image = unit(s.rgb)

  it('gaussian blur and choke', () => {
    expect(compare(gaussianBlur(alpha, w, h, CFG.chokeSigma), bytes(s.blur)).max).toBeLessThanOrEqual(1)
    expect(compare(choke(alpha, w, h, CFG.chokeSigma), bytes(s.choked)).max).toBeLessThanOrEqual(1)
  })

  it('clean-up and bounding box', () => {
    // from the unquantised choke: an 8-bit copy would flip values that sit on the 0.02 / 0.985 snap thresholds
    const clean = cleanAlpha(choke(alpha, w, h, CFG.chokeSigma), w, h)
    expect(compare(clean, bytes(s.clean)).max).toBeLessThanOrEqual(1)
    const tight = alphaBbox(unit(s.clean), w, h)
    expect(tight).toEqual(s.tightBbox)
    expect(padBbox(tight!, CFG.pad, w, h)).toEqual(s.bbox)
  })

  it('edge colour decontamination', () => {
    const { max, off } = compare(decontaminate(image, unit(s.clean), w, h), bytes(s.fg))
    expect(max).toBeLessThanOrEqual(2)
    expect(off / (w * h * 3)).toBeLessThan(0.002)
  })

  it('contact line and hull of the cropped cut-out', () => {
    const [x, y, bw, bh] = s.bbox as [number, number, number, number]
    const clean = unit(s.clean)
    const crop = new Float32Array(bw * bh)
    for (let r = 0; r < bh; r++) crop.set(clean.subarray((y + r) * w + x, (y + r) * w + x + bw), r * bw)
    expect(contactLine(crop, bw, bh, CFG.contactBands)).toEqual(s.contact)
    const hull = convexHull(crop, bw, bh)
    expect(hull.length).toBeLessThanOrEqual(40)
    expect(hull.length).toBeGreaterThanOrEqual(3)
    // same polygon as OpenCV's, up to the different vertex-reduction rule
    const want = polygonArea(s.hull as Array<[number, number]>)
    expect(Math.abs(polygonArea(hull) - want) / want).toBeLessThan(0.02)
    for (const [px, py] of hull) {
      expect(px).toBeGreaterThanOrEqual(0)
      expect(px).toBeLessThanOrEqual(1)
      expect(py).toBeGreaterThanOrEqual(0)
      expect(py).toBeLessThanOrEqual(1)
    }
  })

  it('the whole cut-out: same rectangle, alpha and colours', () => {
    const rgb = bytes(s.rgb)
    const rgba = new Uint8ClampedArray(w * h * 4)
    for (let i = 0; i < w * h; i++) rgba.set([rgb[i * 3]!, rgb[i * 3 + 1]!, rgb[i * 3 + 2]!, 255], i * 4)
    const res = cutOut(rgba, alpha, w, h, CFG)!
    expect(res.bbox).toEqual(s.bbox)
    expect(res.contact).toEqual(s.contact)
    const [x, y, bw, bh] = res.bbox
    const clean = bytes(s.clean)
    const fg = bytes(s.fg)
    let worstAlpha = 0
    let worstColour = 0
    let opaqueChanged = 0
    for (let r = 0; r < bh; r++)
      for (let c = 0; c < bw; c++) {
        const src = (y + r) * w + x + c
        const d = (r * bw + c) * 4
        worstAlpha = Math.max(worstAlpha, Math.abs(res.rgba[d + 3]! - clean[src]!))
        for (let k = 0; k < 3; k++) {
          // colour is only defined where something is visible
          if (clean[src]! > 0) worstColour = Math.max(worstColour, Math.abs(res.rgba[d + k]! - fg[src * 3 + k]!))
          // opaque pixels are the photo's own pixels, bit for bit
          if (res.rgba[d + 3] === 255 && res.rgba[d + k] !== rgb[src * 3 + k]) opaqueChanged++
        }
      }
    expect(worstAlpha).toBeLessThanOrEqual(1)
    expect(worstColour).toBeLessThanOrEqual(3)
    expect(opaqueChanged).toBe(0)
    expect(res.coverage).toBeGreaterThan(0.05)
    expect(res.coverage).toBeLessThan(0.9)
  })
})

describe('cleanAlpha', () => {
  it('drops a small island with its fringe, keeps large blobs and attached fringes (Python fixture)', () => {
    const f = fixtures.islands
    expect(compare(cleanAlpha(unit(f.alpha), f.width, f.height), bytes(f.clean)).max).toBe(0)
  })
  it('returns the snapped matte when there is nothing solid', () => {
    const a = cleanAlpha(new Float32Array([0.01, 0.3, 0.4, 0.99]), 2, 2)
    expect([...a].map((v) => Math.round(v * 100) / 100)).toEqual([0, 0.3, 0.4, 1])
  })
})

describe('labelComponents', () => {
  it('joins diagonal neighbours (8-connectivity) and counts areas', () => {
    const mask = Uint8Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1])
    const { labels, areas } = labelComponents(mask, 4, 4)
    expect(areas).toEqual([0, 2, 2])
    expect(labels[0]).toBe(labels[5])
    expect(labels[11]).toBe(labels[15])
    expect(labels[0]).not.toBe(labels[11])
  })
})

describe('resampling matches OpenCV', () => {
  const r = fixtures.resampling
  it('area average when shrinking (INTER_AREA)', () => {
    const got = resample(bytes(r.src.rgb), r.src.width, r.src.height, 3, r.area.width, r.area.height)
    expect(got.length).toBe(r.area.rgb.length)
    for (let i = 0; i < got.length; i++) expect(got[i]).toBeCloseTo(r.area.rgb[i]!, 2)
  })
  it('linear when enlarging (INTER_LINEAR)', () => {
    const got = resample(r.small.values, r.small.width, r.small.height, 1, r.linear.width, r.linear.height)
    for (let i = 0; i < got.length; i++) expect(got[i]).toBeCloseTo(r.linear.values[i]!, 4)
  })
  it('drops the alpha channel when asked to keep three of four', () => {
    const rgba = Uint8Array.from([10, 20, 30, 255, 30, 40, 50, 0])
    expect([...resample(rgba, 2, 1, 4, 1, 1, 3)]).toEqual([20, 30, 40])
  })
  it('box mean with mirrored borders (cv2.blur, BORDER_REFLECT)', () => {
    const got = boxMean(Float32Array.from(r.small.values), r.small.width, r.small.height, r.box.radius)
    for (let i = 0; i < got.length; i++) expect(got[i]).toBeCloseTo(r.box.values[i]!, 4)
  })
})

describe('U²-Net input and output', () => {
  it('divides by the image maximum, then ImageNet mean/std, planar', () => {
    // 2 × 2 "image" (size 2): max is 200
    const rgb = [200, 100, 0, 100, 100, 100, 0, 0, 0, 50.4, 50.6, 199.6]
    const t = u2netInput(rgb, 2)
    expect(t.length).toBe(12)
    expect(t[0]).toBeCloseTo((1 - 0.485) / 0.229, 5) // R of pixel 0
    expect(t[4]).toBeCloseTo((0.5 - 0.456) / 0.224, 5) // G of pixel 0
    expect(t[8]).toBeCloseTo((0 - 0.406) / 0.225, 5) // B of pixel 0
    expect(t[3]).toBeCloseTo((50 / 200 - 0.485) / 0.229, 5) // rounded to 8 bit first
    expect(t[11]).toBeCloseTo((200 / 200 - 0.406) / 0.225, 5)
  })
  it('min–max normalises the prediction', () => {
    expect([...normalizeMinMax([2, 4, 3])]).toEqual([0, 1, 0.5])
    expect([...normalizeMinMax([5, 5])]).toEqual([0, 0])
  })
})

describe('small helpers', () => {
  it('rounds half to even like Python', () => {
    expect([0.5, 1.5, 2.5, 2.4, 2.6, 3].map(roundHalfEven)).toEqual([0, 2, 2, 2, 3, 3])
  })
  it('an empty matte gives no cut-out', () => {
    expect(cutOut(new Uint8ClampedArray(4 * 16), new Float32Array(16), 4, 4, CFG)).toBeNull()
    expect(alphaBbox(new Float32Array(16), 4, 4)).toBeNull()
    expect(convexHull(new Float32Array(16), 4, 4)).toEqual([])
  })
})
