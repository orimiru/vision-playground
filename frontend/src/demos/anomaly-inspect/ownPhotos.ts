/**
 * "Your own photos" mode: a small vision model (DINOv2 ViT-S/14, int8, 24 MB) turns each photo
 * into patch vectors in the visitor's browser; photos of a good item are the memory, another
 * photo is compared with it. Both steps run in the shared on-device runtime (docs/ONDEVICE.md),
 * off the main thread. No photo leaves the page.
 */
import { publicUrl } from '@/lib/assets'
import { OnDeviceError } from '@/lib/ondevice/errors'
import { IMAGENET_MEAN, IMAGENET_STD, resample, rgbToCHW, type DecodedPhoto } from '@/lib/ondevice/image'
import type { OnDeviceFile, OnDeviceRuntime } from '@/lib/ondevice/runtime'
import { cropFor, DIM, gridFor, PATCH, patchTokens, type Rect } from './ownLogic'

/**
 * Our own ONNX export of facebook/dinov2-small @ ed25f3a31f01632728cabb09d1542f84ab7b0056
 * (Apache-2.0), dynamically quantised to int8 — pipelines/anomaly-inspect/export_ondevice.py;
 * see public/demos/anomaly-inspect/models/NOTICE.txt.
 */
export const FEATURE_MODEL: OnDeviceFile = {
  url: publicUrl('demos/anomaly-inspect/models/dinov2-small-int8.onnx'),
  bytes: 24_429_256,
  sha256: 'ae39ab6749eedc3cdada14a133149b296fb920f758ab8b21532e6483d736e785',
}
/** No weights: similarities between two sets of patch vectors and the best match in both directions. */
export const SEARCH_MODEL: OnDeviceFile = {
  url: publicUrl('demos/anomaly-inspect/models/patch-search.onnx'),
  bytes: 334,
  sha256: '6dddbbcfe11a0d9c6ca1c4ed97af7269e37142bdf5d81c747bc96ef724f94c9f',
}
export const MODELS = { features: FEATURE_MODEL, search: SEARCH_MODEL } as const

export interface Embedded {
  /** L2-normalised patch vectors, row-major [gh · gw, 384]. */
  tokens: Float32Array
  gw: number
  gh: number
  /** The part of the working photo the model saw. */
  crop: Rect
  inferMs: number
}

/** Photo → patch vectors. The model-input resize is done here (area average), not by the canvas. */
export async function embedPhoto(rt: OnDeviceRuntime, photo: DecodedPhoto): Promise<Embedded> {
  const crop = cropFor(photo.width, photo.height)
  const [gw, gh] = gridFor(crop.width, crop.height)
  const ctx = photo.canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new OnDeviceError('photo', 'no 2d canvas context')
  const pixels = ctx.getImageData(crop.x, crop.y, crop.width, crop.height)
  const w = gw * PATCH
  const h = gh * PATCH
  const input = rgbToCHW(resample(pixels.data, crop.width, crop.height, 4, w, h, 3), w, h, { mean: IMAGENET_MEAN, std: IMAGENET_STD })
  const io = rt.io.features
  if (!io?.inputs[0] || !io.outputs[0]) throw new OnDeviceError('runtime', 'the feature model has no input/output')
  const name = io.outputs[0]
  const run = await rt.run('features', { [io.inputs[0]]: { type: 'float32', data: input, dims: [1, 3, h, w] } }, { outputs: [name] })
  const hidden = run.outputs[name]
  if (!hidden || !(hidden.data instanceof Float32Array) || hidden.data.length !== (gw * gh + 1) * DIM) throw new OnDeviceError('runtime', `unexpected model output (${hidden?.dims.join('×') ?? 'none'})`)
  return { tokens: patchTokens(hidden.data, gw * gh), gw, gh, crop, inferMs: run.ms }
}

export interface PairBest {
  /** Per row of `a`: best similarity to any row of `b`. */
  aBest: Float32Array
  /** Per row of `b`: best similarity to any row of `a`. */
  bBest: Float32Array
  ms: number
}

/** Exact nearest-neighbour search between the patches of two photos, inside the runtime. */
export async function searchPair(rt: OnDeviceRuntime, a: Float32Array, b: Float32Array): Promise<PairBest> {
  const run = await rt.run(
    'search',
    { query: { type: 'float32', data: a, dims: [a.length / DIM, DIM] }, bank: { type: 'float32', data: b, dims: [b.length / DIM, DIM] } },
    { outputs: ['query_best', 'bank_best'] },
  )
  const aBest = run.outputs.query_best?.data
  const bBest = run.outputs.bank_best?.data
  if (!(aBest instanceof Float32Array) || !(bBest instanceof Float32Array) || aBest.length !== a.length / DIM || bBest.length !== b.length / DIM) throw new OnDeviceError('runtime', 'unexpected search output')
  return { aBest, bBest, ms: run.ms }
}
