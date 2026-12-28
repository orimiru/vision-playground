/**
 * Lazy loader for MediaPipe Pose Landmarker. Nothing here runs — and none of the ~20 MB
 * of WebAssembly and model weights is downloaded — until the visitor starts the demo.
 * All files are served from this site (public/demos/motion-coach/{wasm,models}).
 */
import type { PoseLandmarker } from '@mediapipe/tasks-vision'
import { fetchBinary } from '@/lib/assets'

export type ModelVariant = 'lite' | 'full'
export type Delegate = 'GPU' | 'CPU'

export interface Loaded {
  landmarker: PoseLandmarker
  delegate: Delegate
  variant: ModelVariant
}

export type LandmarkerErrorKind = 'noWasm' | 'model' | 'runtime'

export class LandmarkerError extends Error {
  readonly kind: LandmarkerErrorKind
  constructor(kind: LandmarkerErrorKind, detail: string) {
    super(detail)
    this.name = 'LandmarkerError'
    this.kind = kind
  }
}

/**
 * @mediapipe/tasks-vision 1.x queues usage metrics and POSTs them to a Google endpoint
 * (odml.pa.googleapis.com) every 60 s and when a task is closed; there is no option to
 * turn that off. This site promises that nothing leaves the device, so while a
 * landmarker exists every cross-origin fetch is refused before it reaches the network.
 * The library then disables its logger by itself. Covered by e2e/motion-coach.spec.ts.
 */
export function refuseCrossOriginFetch(scope: { fetch: typeof fetch }, origin: string): () => void {
  const original = scope.fetch
  const guarded: typeof fetch = (input, init) => {
    let url: URL | null = null
    try {
      url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url, origin)
    } catch {
      /* let the real fetch report malformed input */
    }
    if (url && /^https?:$/.test(url.protocol) && url.origin !== origin) return Promise.reject(new TypeError(`cross-origin request refused: ${url.origin}`))
    return original.call(scope, input, init)
  }
  scope.fetch = guarded
  return () => {
    if (scope.fetch === guarded) scope.fetch = original
  }
}

let current: { variant: ModelVariant; promise: Promise<Loaded> } | null = null
let closeTimer: ReturnType<typeof setTimeout> | undefined
let releaseFetch: (() => void) | null = null
/** Set after the GPU delegate failed once in this page, so we do not retry it every time. */
let gpuBroken = false

async function create(base: string, variant: ModelVariant): Promise<Loaded> {
  if (typeof WebAssembly !== 'object' || typeof WebAssembly.instantiate !== 'function') throw new LandmarkerError('noWasm', 'WebAssembly is not available')
  let model: Uint8Array
  try {
    model = new Uint8Array(await fetchBinary(`${base}models/pose_landmarker_${variant}.task`))
  } catch (e) {
    throw new LandmarkerError('model', e instanceof Error ? e.message : String(e))
  }
  const fileset = { wasmLoaderPath: `${base}wasm/vision_wasm_internal.js`, wasmBinaryPath: `${base}wasm/vision_wasm_internal.wasm` }
  let lastError: unknown
  try {
    const { PoseLandmarker } = await import('@mediapipe/tasks-vision')
    for (const delegate of (gpuBroken ? ['CPU'] : ['GPU', 'CPU']) as Delegate[]) {
      try {
        const landmarker = await PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetBuffer: model, delegate },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minPosePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        })
        return { landmarker, delegate, variant }
      } catch (e) {
        lastError = e
        if (delegate === 'GPU') gpuBroken = true
      }
    }
  } catch (e) {
    lastError = e
  }
  throw new LandmarkerError('runtime', lastError instanceof Error ? lastError.message : String(lastError))
}

function dispose(): void {
  clearTimeout(closeTimer)
  const c = current
  current = null
  if (!c) return
  void c.promise
    .then((l) => l.landmarker.close())
    .catch(() => undefined)
    .finally(() => {
      if (!current) {
        releaseFetch?.()
        releaseFetch = null
      }
    })
}

/** Get the shared landmarker, creating it on first use. Pair every call with `releaseLandmarker`. */
export function acquireLandmarker(base: string, variant: ModelVariant): Promise<Loaded> {
  clearTimeout(closeTimer)
  if (current && current.variant !== variant) dispose()
  if (!current) {
    releaseFetch ??= refuseCrossOriginFetch(globalThis, globalThis.location.origin)
    const promise = create(base, variant)
    current = { variant, promise }
    promise.catch(() => {
      if (current?.promise === promise) dispose()
    })
  }
  return current.promise
}

/**
 * Free the WebAssembly heap and GL context a little later, so that switching sample
 * (which remounts the demo) reuses the loaded model instead of reloading it.
 */
export function releaseLandmarker(delayMs = 4000): void {
  clearTimeout(closeTimer)
  closeTimer = setTimeout(dispose, delayMs)
}

/** Call when inference threw on the GPU delegate: the next acquire uses the CPU. */
export function markGpuBroken(): void {
  gpuBroken = true
  dispose()
}
