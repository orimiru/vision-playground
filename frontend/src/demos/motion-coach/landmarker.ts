/**
 * Lazy loader for MediaPipe Pose Landmarker (live-camera mode only). Nothing here runs —
 * and none of the ~20 MB of WebAssembly and model weights is downloaded — until the
 * visitor starts the camera. All files are served from this site
 * (public/demos/motion-coach/{wasm,models}).
 *
 * Built to fail legibly on a phone: the two large files are downloaded here (not inside the
 * library) so that progress is real, a stalled connection times out with its own message,
 * and every failure carries the text of the underlying error for the diagnostics line.
 */
import type { PoseLandmarker } from '@mediapipe/tasks-vision'

export type Delegate = 'GPU' | 'CPU'

export interface Loaded {
  landmarker: PoseLandmarker
  delegate: Delegate
  /** Why the GPU delegate was not used, when it was tried and failed. */
  gpuError?: string
}

export type LandmarkerErrorKind = 'noWasm' | 'model' | 'timeout' | 'runtime'

export class LandmarkerError extends Error {
  readonly kind: LandmarkerErrorKind
  constructor(kind: LandmarkerErrorKind, detail: string) {
    super(detail)
    this.name = 'LandmarkerError'
    this.kind = kind
  }
}

/** Published sizes in bytes. A compressed transfer reports a smaller Content-Length, so progress is measured against these. */
export const DOWNLOADS = [
  { path: 'wasm/vision_wasm_internal.wasm', bytes: 13_793_926 },
  { path: 'models/pose_landmarker_lite.task', bytes: 5_777_746 },
] as const
export const DOWNLOAD_BYTES = DOWNLOADS.reduce((n, d) => n + d.bytes, 0)

/** No byte for this long = the connection has stalled. */
export const STALL_TIMEOUT_MS = 20_000
/** Compiling the WebAssembly and building the graph should never take this long. */
export const INIT_TIMEOUT_MS = 45_000

export interface LoadProgress {
  stage: 'download' | 'init'
  loaded: number
  total: number
}

/**
 * @mediapipe/tasks-vision 1.x queues usage metrics and POSTs them to a Google endpoint
 * (odml.pa.googleapis.com) every 60 s and when a task is closed; there is no option to
 * turn that off. This site promises that nothing leaves the device, so while a
 * landmarker exists every cross-origin fetch is refused before it reaches the network.
 * The library then disables its logger by itself. Covered by e2e/motion-coach.spec.ts.
 * (The published build's Content-Security-Policy, `connect-src 'self'`, blocks it too.)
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

const message = (e: unknown) => (e instanceof Error ? `${e.name}: ${e.message}` : String(e))

/**
 * Download a file, reporting bytes as they arrive. Rejects with kind `timeout` when no
 * byte arrives for `stallMs`, and with kind `model` for any other failure.
 */
export async function downloadWithProgress(
  url: string,
  onBytes: (received: number) => void,
  opts: { stallMs?: number; fetchFn?: typeof fetch } = {},
): Promise<Uint8Array<ArrayBuffer>> {
  const stallMs = opts.stallMs ?? STALL_TIMEOUT_MS
  const fetchFn = opts.fetchFn ?? ((input, init) => fetch(input, init))
  const abort = new AbortController()
  let stalled = false
  let timer: ReturnType<typeof setTimeout> | undefined
  const arm = () => {
    clearTimeout(timer)
    timer = setTimeout(() => {
      stalled = true
      abort.abort()
    }, stallMs)
  }
  try {
    arm()
    const res = await fetchFn(url, { signal: abort.signal })
    if (!res.ok) throw new Error(`http ${res.status} for ${url}`)
    const reader = res.body?.getReader()
    if (!reader) {
      const whole = new Uint8Array(await res.arrayBuffer())
      onBytes(whole.length)
      return whole
    }
    const chunks: Uint8Array[] = []
    let received = 0
    for (;;) {
      arm()
      const { done, value } = await reader.read()
      if (done) break
      chunks.push(value)
      received += value.length
      onBytes(received)
    }
    const out = new Uint8Array(received)
    let offset = 0
    for (const c of chunks) {
      out.set(c, offset)
      offset += c.length
    }
    // A static host answering a missing file with its HTML page would otherwise reach the
    // WebAssembly compiler and fail there with a message nobody can act on.
    if (received < 1024) throw new Error(`unexpectedly small file (${received} B) for ${url}`)
    return out
  } catch (e) {
    if (stalled) throw new LandmarkerError('timeout', `no data for ${Math.round(stallMs / 1000)} s while downloading ${url}`)
    throw new LandmarkerError('model', message(e))
  } finally {
    clearTimeout(timer)
  }
}

function withTimeout<T>(p: Promise<T>, ms: number, what: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`${what} did not finish within ${Math.round(ms / 1000)} s`)), ms)
    p.then(
      (v) => {
        clearTimeout(timer)
        resolve(v)
      },
      (e: unknown) => {
        clearTimeout(timer)
        reject(e instanceof Error ? e : new Error(String(e)))
      },
    )
  })
}

interface Current {
  promise: Promise<Loaded>
  listeners: Set<(p: LoadProgress) => void>
  last: LoadProgress
}

let current: Current | null = null
let closeTimer: ReturnType<typeof setTimeout> | undefined
let releaseFetch: (() => void) | null = null
/** Set after the GPU delegate failed once in this page (or the visitor chose CPU), so it is not retried every time. */
let gpuBroken = false
let gpuError: string | undefined
let contextLostHandler: (() => void) | null = null

async function create(base: string, c: Current): Promise<Loaded> {
  if (typeof WebAssembly !== 'object' || typeof WebAssembly.instantiate !== 'function') throw new LandmarkerError('noWasm', 'WebAssembly is not available')
  const report = (p: LoadProgress) => {
    c.last = p
    c.listeners.forEach((fn) => fn(p))
  }
  const got = DOWNLOADS.map(() => 0)
  const files = await Promise.all(
    DOWNLOADS.map((d, i) =>
      downloadWithProgress(base + d.path, (n) => {
        got[i] = Math.min(n, d.bytes)
        report({ stage: 'download', loaded: got.reduce((a, b) => a + b, 0), total: DOWNLOAD_BYTES })
      }),
    ),
  )
  const [wasm, model] = files as [Uint8Array<ArrayBuffer>, Uint8Array<ArrayBuffer>]
  report({ stage: 'init', loaded: DOWNLOAD_BYTES, total: DOWNLOAD_BYTES })

  // The runtime fetches its .wasm from this URL: hand it the bytes already downloaded.
  const wasmUrl = URL.createObjectURL(new Blob([wasm], { type: 'application/wasm' }))
  const fileset = { wasmLoaderPath: `${base}wasm/vision_wasm_internal.js`, wasmBinaryPath: wasmUrl }
  let lastError: unknown
  try {
    const { PoseLandmarker } = await import('@mediapipe/tasks-vision')
    for (const delegate of (gpuBroken ? ['CPU'] : ['GPU', 'CPU']) as Delegate[]) {
      try {
        // Our own canvas for the GPU path, so a lost WebGL context (iOS Safari drops them
        // under memory pressure) can be noticed instead of silently producing nothing.
        const canvas = delegate === 'GPU' ? document.createElement('canvas') : undefined
        canvas?.addEventListener('webglcontextlost', () => contextLostHandler?.())
        const landmarker = await withTimeout(
          PoseLandmarker.createFromOptions(fileset, {
            baseOptions: { modelAssetBuffer: model, delegate },
            ...(canvas ? { canvas } : {}),
            runningMode: 'VIDEO',
            numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          }),
          INIT_TIMEOUT_MS,
          `starting the model (${delegate})`,
        )
        return { landmarker, delegate, gpuError }
      } catch (e) {
        lastError = e
        if (delegate === 'GPU') {
          gpuBroken = true
          gpuError = message(e)
        }
      }
    }
  } catch (e) {
    lastError = e
  } finally {
    URL.revokeObjectURL(wasmUrl)
  }
  throw new LandmarkerError('runtime', message(lastError))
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
export function acquireLandmarker(base: string, onProgress?: (p: LoadProgress) => void): Promise<Loaded> {
  clearTimeout(closeTimer)
  if (!current) {
    releaseFetch ??= refuseCrossOriginFetch(globalThis, globalThis.location.origin)
    const c: Current = { promise: Promise.resolve(null as never), listeners: new Set(), last: { stage: 'download', loaded: 0, total: DOWNLOAD_BYTES } }
    if (onProgress) c.listeners.add(onProgress)
    c.promise = create(base, c)
    current = c
    c.promise.catch(() => {
      if (current === c) dispose()
    })
  } else if (onProgress) {
    current.listeners.add(onProgress)
    onProgress(current.last)
  }
  const c = current
  const done = () => {
    if (onProgress) c.listeners.delete(onProgress)
  }
  c.promise.then(done, done)
  return c.promise
}

/**
 * Free the WebAssembly heap and GL context a little later, so that a quick stop/start
 * reuses the loaded model instead of reloading it.
 */
export function releaseLandmarker(delayMs = 4000): void {
  clearTimeout(closeTimer)
  closeTimer = setTimeout(dispose, delayMs)
}

/** Call when inference failed on the GPU delegate (or the visitor asks for CPU): the next acquire uses the CPU. */
export function markGpuBroken(reason: string): void {
  gpuBroken = true
  gpuError = reason
  dispose()
}

/** Whether the next acquire will skip the GPU delegate. */
export function gpuIsBroken(): boolean {
  return gpuBroken
}

/** Called when the GPU delegate's WebGL context is lost. One handler at a time. */
export function onGpuContextLost(handler: (() => void) | null): void {
  contextLostHandler = handler
}
