/**
 * "Your own photo" mode: a photo of a paper form is turned into the demo's table model in
 * the visitor's browser. Classical image processing runs in the demo's worker (cv.worker.ts),
 * the two small OCR models (PP-OCRv5 mobile, 21 MB together) in the shared on-device
 * runtime. The photo never leaves the page.
 */
import { publicUrl } from '@/lib/assets'
import { fetchVerified, type OnDeviceFile } from '@/lib/ondevice/download'
import { OnDeviceError } from '@/lib/ondevice/errors'
import type { OnDeviceRuntime } from '@/lib/ondevice/runtime'
import { CvError, isUsableQuad, orderQuad, type Grid, type Quad } from './cv'
import type { CvRequest, CvResponse, CvResult } from './cvProtocol'
import { cleanText, cropRect, ctcDecode, parseDict } from './ocr'
import { assignLinesToCells, buildLineList, buildTable, splitAcrossCells, type Box, type OwnTable, type PageGeometry, type TextLine } from './structure'

const model = (name: string) => publicUrl(`demos/paper-to-excel/models/${name}`)

/** Sources, revisions and licences: public/demos/paper-to-excel/models/NOTICE.txt. */
export const MODELS = {
  det: { url: model('ppocrv5_mobile_det.onnx'), bytes: 4_826_518, sha256: 'a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d' },
  rec: { url: model('ppocrv5_mobile_rec.onnx'), bytes: 16_534_782, sha256: 'da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092' },
} as const satisfies Record<string, OnDeviceFile>

/** The recogniser's character table and the kanji-form table, fetched right after the models. */
export const DICT_FILE: OnDeviceFile = { url: model('ppocrv5_dict.txt'), bytes: 74_012, sha256: 'd1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b' }
export const JAPANIZE_FILE: OnDeviceFile = { url: model('japanize_map.json'), bytes: 19_133, sha256: '91f4a65619447b86bbad70b4288562295b3b4fa74b1cb8487c32276d405ccb47' }
/** Bytes of this demo's own files (the shared runtime comes on top). */
export const OWN_BYTES = MODELS.det.bytes + MODELS.rec.bytes + DICT_FILE.bytes + JAPANIZE_FILE.bytes

/** Long side of the working copy of the visitor's photo; the pipeline's constants assume about this size. */
export const WORK_SIDE = 2000
/** Width of the straightened page (as in the offline pipeline). */
export const RECT_WIDTH = 1240
/** Long side of the detector input. 1280 measured as accurate as 1760 on the samples at a third of the time and memory. */
export const DET_LONG = 1280
/** Cells below this recognition score are tinted (same threshold as the prepared samples). */
export const LOW_CONFIDENCE = 0.9
/** A straightened page outside these heights is not a sheet of paper (and would not fit in memory). */
const MIN_RECT_HEIGHT = 300
const MAX_RECT_HEIGHT = 3600

export interface Resources {
  chars: string[]
  japanize: Record<string, string>
}

export async function loadResources(signal?: AbortSignal): Promise<Resources> {
  const [dict, map] = await Promise.all([fetchVerified(DICT_FILE, () => undefined, { signal }), fetchVerified(JAPANIZE_FILE, () => undefined, { signal })])
  const utf8 = new TextDecoder('utf-8')
  const japanize: unknown = JSON.parse(utf8.decode(map.data))
  if (typeof japanize !== 'object' || japanize === null) throw new OnDeviceError('integrity', 'the kanji table is not an object')
  return { chars: parseDict(utf8.decode(dict.data)), japanize: japanize as Record<string, string> }
}

type Reply<Op extends CvResult['op']> = Extract<CvResult, { op: Op }> & { ms: number }
type Body = CvRequest extends infer R ? (R extends CvRequest ? Omit<R, 'id'> : never) : never

/** Promise wrapper around the demo's image-processing worker. */
export class CvClient {
  private readonly worker: Worker
  private readonly pending = new Map<number, { resolve: (r: CvResponse) => void; reject: (e: Error) => void }>()
  private nextId = 1
  private dead: Error | null = null

  constructor() {
    this.worker = new Worker(new URL('./cv.worker.ts', import.meta.url), { type: 'module' })
    this.worker.onmessage = (e: MessageEvent<CvResponse>) => {
      const p = this.pending.get(e.data.id)
      this.pending.delete(e.data.id)
      p?.resolve(e.data)
    }
    this.worker.onerror = (e: ErrorEvent) => {
      e.preventDefault?.()
      this.fail(new OnDeviceError('runtime', e.message || 'the image-processing worker stopped'))
    }
  }

  private fail(e: Error) {
    this.dead = e
    for (const p of this.pending.values()) p.reject(e)
    this.pending.clear()
  }

  async call<Op extends CvResult['op']>(body: Extract<Body, { op: Op }>, transfer: Transferable[] = []): Promise<Reply<Op>> {
    if (this.dead) throw this.dead
    const id = this.nextId++
    const res = await new Promise<CvResponse>((resolve, reject) => {
      this.pending.set(id, { resolve, reject })
      this.worker.postMessage({ ...body, id }, transfer)
    })
    if (!res.ok) throw res.kind ? new CvError(res.kind, res.error) : new OnDeviceError('runtime', res.error)
    return { ...(res.result as Extract<CvResult, { op: Op }>), ms: res.ms }
  }

  /** Hand the working photo (RGBA) to the worker; it keeps it for re-reading with other corners. */
  setPhoto(pixels: ImageData): Promise<unknown> {
    const copy = pixels.data.buffer.slice(0)
    return this.call({ op: 'photo', data: copy, width: pixels.width, height: pixels.height }, [copy])
  }

  terminate() {
    this.worker.terminate()
    this.fail(new OnDeviceError('runtime', 'the image-processing worker was stopped'))
  }
}

export type ReadStage = 'page' | 'rectify' | 'detect' | 'read' | 'table'
export interface ReadProgress {
  stage: ReadStage
  done?: number
  total?: number
}

export interface ReadTiming {
  /** Milliseconds per stage. `det` / `rec` are the model runs alone. */
  pageMs: number
  rectifyMs: number
  detMs: number
  recMs: number
  recRuns: number
  gridMs: number
  totalMs: number
}

export interface OwnDocument {
  table: OwnTable
  /** `table`: a ruled grid was found. `lines`: no grid — one row per text line. */
  mode: 'table' | 'lines'
  /** Page corners used, and whether they were found automatically. */
  quad: Quad
  autoQuad: boolean
  /** The straightened, lighting-corrected page (RGBA) for display. */
  rectified: { rgba: Uint8ClampedArray<ArrayBuffer>; width: number; height: number }
  lines: number
  /** Lines that were detected across a cell border and read again cell by cell. */
  reread: number
  detInput: [number, number]
  timing: ReadTiming
}

/** No text was found on the page. (`CvError('noPage')` is thrown when the sheet itself is not found.) */
export class NoTextError extends Error {
  constructor() {
    super('no text line was found on the page')
    this.name = 'NoTextError'
  }
}

/**
 * Working photo (already in the worker) → table. With `quad` the page corners are taken as
 * given (manual mode); without, they are detected. Throws `CvError('noPage')`,
 * `NoTextError` or an `OnDeviceError`.
 */
export async function readDocument(
  rt: OnDeviceRuntime,
  cv: CvClient,
  res: Resources,
  photo: { width: number; height: number },
  opts: { quad?: Quad; onProgress?: (p: ReadProgress) => void } = {},
): Promise<OwnDocument> {
  const progress = opts.onProgress ?? (() => undefined)
  const t0 = performance.now()
  const det = rt.io.det
  const rec = rt.io.rec
  if (!det?.inputs[0] || !det.outputs[0] || !rec?.inputs[0] || !rec.outputs[0]) throw new OnDeviceError('runtime', 'the OCR models have no input/output')

  // 1. the sheet's corners (classical image processing)
  progress({ stage: 'page' })
  let quad: Quad
  let pageMs = 0
  if (opts.quad) {
    quad = orderQuad(opts.quad)
    if (!isUsableQuad(quad)) throw new CvError('noPage', 'the four corners do not form a usable quadrilateral')
  } else {
    const found = await cv.call({ op: 'detectPage' })
    quad = found.quad
    pageMs = found.ms
  }

  // 2. straighten + even out the lighting
  progress({ stage: 'rectify' })
  const rect = await cv.call({ op: 'rectify', quad, width: RECT_WIDTH, minHeight: MIN_RECT_HEIGHT, maxHeight: MAX_RECT_HEIGHT })
  const geo: PageGeometry = { photo, rectified: { width: rect.width, height: rect.height }, pageQuad: quad, homography: rect.homography }

  // 3. where the text lines are (model)
  progress({ stage: 'detect' })
  const input = await cv.call({ op: 'detInput', longSide: DET_LONG })
  const detRun = await rt.run('det', { [det.inputs[0]]: { type: 'float32', data: input.data, dims: [1, 3, input.nh, input.nw] } }, { outputs: [det.outputs[0]] })
  const prob = detRun.outputs[det.outputs[0]]
  if (!prob || !(prob.data instanceof Float32Array) || prob.data.length !== input.nw * input.nh) throw new OnDeviceError('runtime', `unexpected detector output (${prob?.dims.join('×') ?? 'none'})`)
  const { boxes } = await cv.call({ op: 'detBoxes', prob: prob.data, nw: input.nw, nh: input.nh }, [prob.data.buffer])

  // 4. read every line (model), one after the other
  let recMs = 0
  let recRuns = 0
  const read = async (bbox: readonly [number, number, number, number]): Promise<TextLine | null> => {
    const r = cropRect(bbox, rect.width, rect.height)
    if (!r) return null
    const tensor = await cv.call({ op: 'recInput', rect: r })
    const run = await rt.run('rec', { [rec.inputs[0]!]: { type: 'float32', data: tensor.data, dims: [1, 3, 48, tensor.width] } }, { outputs: [rec.outputs[0]!] })
    recMs += run.ms
    recRuns++
    const out = run.outputs[rec.outputs[0]!]
    const steps = out?.dims[out.dims.length - 2] ?? 0
    const classes = out?.dims[out.dims.length - 1] ?? 0
    if (!out || !(out.data instanceof Float32Array) || classes !== res.chars.length || out.data.length !== steps * classes) throw new OnDeviceError('runtime', `unexpected recogniser output (${out?.dims.join('×') ?? 'none'}, ${res.chars.length} characters known)`)
    const { text, score } = ctcDecode(out.data, steps, classes, res.chars)
    if (!text.trim()) return null
    return { text: cleanText(text, res.japanize), score: Math.min(1, Math.max(0, score)), bbox: [r[0], r[1], r[2], r[3]] }
  }
  const lines: TextLine[] = []
  for (const [i, box] of boxes.entries()) {
    progress({ stage: 'read', done: i, total: boxes.length })
    const line = await read(box.bbox)
    if (line) lines.push(line)
  }
  if (lines.length === 0) throw new NoTextError()

  // 5. rows and columns from the ruled lines (classical), then text → cells (rules)
  progress({ stage: 'table' })
  let grid: Grid | null = null
  let gridMs = 0
  try {
    const g = await cv.call({ op: 'grid' })
    gridMs = g.ms
    // a single ruled box is a frame, not a table
    if (g.grid.xs.length > 2 && g.grid.ys.length > 2) grid = g.grid
  } catch (e) {
    if (!(e instanceof CvError && e.kind === 'noGrid')) throw e
  }
  let table: OwnTable | null
  let reread = 0
  if (grid) {
    const a = assignLinesToCells(grid.cells, lines, grid.bbox)
    for (const line of a.straddling) {
      // one detection across a cell border: read each cell's part on its own
      const parts = splitAcrossCells(line, grid.cells)
      if (parts.length < 2) continue
      const owner = a.perCell.findIndex((c) => c.includes(line))
      if (owner >= 0) a.perCell[owner] = a.perCell[owner]!.filter((l) => l !== line)
      for (const part of parts) {
        const again = await read(part.bbox as Box)
        if (again) a.perCell[part.cell]!.push(again)
      }
      reread++
    }
    table = buildTable(geo, grid, a.perCell, a.outside, LOW_CONFIDENCE)
  } else table = buildLineList(geo, lines, LOW_CONFIDENCE)
  if (!table) throw new NoTextError()

  return {
    table,
    mode: grid ? 'table' : 'lines',
    quad,
    autoQuad: !opts.quad,
    rectified: { rgba: new Uint8ClampedArray(rect.rgba), width: rect.width, height: rect.height },
    lines: lines.length,
    reread,
    detInput: [input.nw, input.nh],
    timing: { pageMs, rectifyMs: rect.ms, detMs: detRun.ms, recMs, recRuns, gridMs, totalMs: performance.now() - t0 },
  }
}
