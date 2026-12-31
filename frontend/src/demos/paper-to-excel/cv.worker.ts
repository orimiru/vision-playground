/// <reference lib="webworker" />
/**
 * The demo's own Web Worker: every classical image-processing step of the "your own photo"
 * mode runs here, so the page stays responsive (straightening and lighting correction of
 * one page take 1–2 s). It holds the working photo and the rectified page between calls.
 * No network access is needed or made; the OCR models run in the shared runtime's worker.
 */
import { CvError, detectPageQuad, detectTableGrid, homographyFromQuad, normalizeIllumination, rectifiedSize, toGray, toRgba, warpPerspective, type Planes, type Quad } from './cv'
import { detBoxes, detInput, detSize, recInput } from './ocr'
import type { CvRequest, CvResponse, CvResult } from './cvProtocol'

let photo: { data: Uint8ClampedArray; width: number; height: number } | null = null
let page: Planes | null = null

const need = <T>(v: T | null, what: string): T => {
  if (!v) throw new Error(`${what} is not set`)
  return v
}

function handle(req: CvRequest): { result: CvResult; transfer: Transferable[] } {
  switch (req.op) {
    case 'photo':
      photo = { data: new Uint8ClampedArray(req.data), width: req.width, height: req.height }
      page = null
      return { result: { op: 'photo' }, transfer: [] }
    case 'detectPage': {
      const p = need(photo, 'photo')
      return { result: { op: 'detectPage', quad: detectPageQuad(p.data, p.width, p.height, 4) }, transfer: [] }
    }
    case 'rectify': {
      const p = need(photo, 'photo')
      const quad: Quad = req.quad
      const [rw, rh] = rectifiedSize(quad, req.width)
      if (!(rh >= req.minHeight && rh <= req.maxHeight)) throw new CvError('noPage', `the page would be ${rw} × ${rh} px — these corners are not a sheet of paper`)
      const homography = homographyFromQuad(quad, rw, rh)
      page = normalizeIllumination(warpPerspective(p.data, p.width, p.height, 4, homography, rw, rh))
      const rgba = toRgba(page)
      return { result: { op: 'rectify', width: rw, height: rh, homography, rgba: rgba.buffer }, transfer: [rgba.buffer] }
    }
    case 'detInput': {
      const pg = need(page, 'page')
      const [nw, nh] = detSize(pg.width, pg.height, req.longSide)
      const data = detInput(pg, nw, nh)
      return { result: { op: 'detInput', data, nw, nh }, transfer: [data.buffer] }
    }
    case 'detBoxes': {
      const pg = need(page, 'page')
      return { result: { op: 'detBoxes', boxes: detBoxes(req.prob, req.nw, req.nh, pg.width, pg.height) }, transfer: [] }
    }
    case 'recInput': {
      const r = recInput(need(page, 'page'), req.rect)
      return { result: { op: 'recInput', data: r.data, width: r.width }, transfer: [r.data.buffer] }
    }
    case 'grid': {
      const pg = need(page, 'page')
      return { result: { op: 'grid', grid: detectTableGrid(toGray(pg), pg.width, pg.height) }, transfer: [] }
    }
  }
}

self.onmessage = (e: MessageEvent<CvRequest>) => {
  const req = e.data
  const t0 = performance.now()
  let res: CvResponse
  let transfer: Transferable[] = []
  try {
    const out = handle(req)
    transfer = out.transfer
    res = { id: req.id, ok: true, ms: performance.now() - t0, result: out.result }
  } catch (err) {
    res = { id: req.id, ok: false, kind: err instanceof CvError ? err.kind : null, error: err instanceof Error ? err.message : String(err) }
  }
  ;(self as DedicatedWorkerGlobalScope).postMessage(res, transfer)
}
