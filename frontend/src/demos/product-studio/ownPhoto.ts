/**
 * "Your own photo" mode: the cut-out is computed in the visitor's browser by a small
 * salient-object model (U²-Netp, 4.6 MB) on the shared on-device runtime. The photo never
 * leaves the page. The result feeds the same compositor as the precomputed samples.
 */
import { publicUrl } from '@/lib/assets'
import { OnDeviceError } from '@/lib/ondevice/errors'
import { readPixels, resample, type DecodedPhoto } from '@/lib/ondevice/image'
import type { OnDeviceFile, OnDeviceRuntime } from '@/lib/ondevice/runtime'
import { cutOut, normalizeMinMax, U2NET_SIZE, u2netInput, type BBox } from './matte'

/**
 * U²-Netp, ONNX export published by rembg, mirrored at
 * huggingface.co/BritishWerewolf/U-2-Netp @ 7112208dbac3a3642496c8d54e2f0f9bb3dc1dc8 (onnx/model.onnx).
 * Apache-2.0 — see public/demos/product-studio/models/NOTICE.txt.
 */
export const MATTE_MODEL: OnDeviceFile = {
  url: publicUrl('demos/product-studio/models/u2netp.onnx'),
  bytes: 4_574_861,
  sha256: '309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8',
}
export const MODELS = { matte: MATTE_MODEL } as const

/** Long side of the working copy of the visitor's photo (also the cut-out's maximum size). */
export const WORK_SIDE = 1024

export const CUTOUT_CONFIG = { chokeSigma: 1.2, pad: 6, contactBands: 48 } as const

export interface OwnCutout {
  /** RGBA cut-out, straight alpha, cropped to the product. */
  canvas: HTMLCanvasElement
  size: { width: number; height: number }
  /** Cut-out rectangle in the working photo. */
  bbox: BBox
  contact: Array<number | null>
  hull: Array<[number, number]>
  coverage: number
  /** Milliseconds: model run (in the worker) and the clean-up around it (on the page). */
  inferMs: number
  postMs: number
}

const nextFrame = () => new Promise<void>((resolve) => setTimeout(resolve, 0))

/**
 * Photo → cut-out. Throws `OnDeviceError('runtime')` when inference fails and
 * `NoProductError` when the model found nothing to cut out.
 */
export class NoProductError extends Error {
  constructor() {
    super('the matte is empty — no product found')
    this.name = 'NoProductError'
  }
}

export async function cutOutPhoto(rt: OnDeviceRuntime, photo: DecodedPhoto): Promise<OwnCutout> {
  const { width: w, height: h } = photo
  const pixels = readPixels(photo.canvas)
  // stretch to 320 × 320 (exact area average, the same in every browser), normalise
  const input = u2netInput(resample(pixels.data, w, h, 4, U2NET_SIZE, U2NET_SIZE, 3))
  const io = rt.io.matte
  if (!io?.inputs[0] || !io.outputs[0]) throw new OnDeviceError('runtime', 'the matte model has no input/output')
  const first = io.outputs[0]
  const run = await rt.run('matte', { [io.inputs[0]]: { type: 'float32', data: input, dims: [1, 3, U2NET_SIZE, U2NET_SIZE] } }, { outputs: [first] })
  const pred = run.outputs[first]
  if (!pred || pred.data.length !== U2NET_SIZE * U2NET_SIZE || !(pred.data instanceof Float32Array)) throw new OnDeviceError('runtime', `unexpected model output (${pred?.dims.join('×') ?? 'none'})`)

  const t0 = performance.now()
  // the clean-up runs on the page; yield once so the "processing" state can paint first
  await nextFrame()
  const alpha = resample(normalizeMinMax(pred.data), U2NET_SIZE, U2NET_SIZE, 1, w, h)
  const res = cutOut(pixels.data, alpha, w, h, CUTOUT_CONFIG)
  if (!res) throw new NoProductError()
  const [, , bw, bh] = res.bbox
  const canvas = document.createElement('canvas')
  canvas.width = bw
  canvas.height = bh
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new OnDeviceError('runtime', 'no 2d canvas context')
  ctx.putImageData(new ImageData(res.rgba, bw, bh), 0, 0)
  return { canvas, size: { width: bw, height: bh }, bbox: res.bbox, contact: res.contact, hull: res.hull, coverage: res.coverage, inferMs: run.ms, postMs: performance.now() - t0 }
}
