/**
 * On-device inference runtime shared by every demo with a "your own photo" mode.
 *
 *   const rt = await loadRuntime({ models: { matte: FILE }, onProgress })
 *   const { outputs, ms } = await rt.run('matte', { [rt.io.matte.inputs[0]]: tensor })
 *   rt.release()
 *
 * Nothing is fetched until `loadRuntime` is called (call it from a tap whose label states
 * `downloadBytes(models)`). The runtime (WebAssembly, ~14.8 MB) and the models are
 * downloaded by the page with byte-level progress, checked against their size and SHA-256,
 * kept in Cache Storage, then handed to a Web Worker that runs ONNX Runtime Web on one
 * thread. See docs/ONDEVICE.md.
 */
import { fetchVerified, isCached, totalBytes, type FetchedFile, type OnDeviceFile } from './download'
import { errorText, OnDeviceError, toOnDeviceError } from './errors'
import { ORT_VERSION, ORT_WASM } from './ort-files'
import type { ModelIO, Request, Response, TensorLike } from './protocol'

export type { OnDeviceFile } from './download'
export type { ModelIO, TensorData, TensorLike, TensorType } from './protocol'

/** Compiling the WebAssembly and building a session should never take this long. */
export const INIT_TIMEOUT_MS = 60_000
/** A single inference that takes longer than this is treated as hung. */
export const RUN_TIMEOUT_MS = 120_000

export interface LoadProgress {
  stage: 'download' | 'init'
  loaded: number
  total: number
}

export interface RuntimeInfo {
  backend: 'wasm'
  threads: 1
  ortVersion: string
  /** Bytes handed to the runtime (runtime + models). */
  bytes: number
  /** True when every file came from Cache Storage (no network). */
  fromCache: boolean
  downloadMs: number
  /** Compiling the runtime + creating the sessions. */
  initMs: number
}

export interface RunResult {
  outputs: Record<string, TensorLike>
  /** Time inside session.run, measured in the worker. */
  ms: number
}

export interface OnDeviceRuntime {
  readonly info: RuntimeInfo
  /** Input / output names per model, in the model's own order. */
  readonly io: Readonly<Record<string, ModelIO>>
  run(model: string, feeds: Record<string, TensorLike>, opts?: { outputs?: readonly string[] }): Promise<RunResult>
  /** Free the sessions and stop the worker. Safe to call twice. Pending runs reject. */
  release(): void
}

export interface LoadOptions {
  /** name → file. One worker holds all of them (e.g. `{ det, rec }` for OCR). */
  models: Readonly<Record<string, OnDeviceFile>>
  onProgress?: (p: LoadProgress) => void
  /** Abort the load (leaving the page): the promise rejects and everything is released. */
  signal?: AbortSignal
  /** Called when the runtime tried to reach the network and was refused (should never happen). */
  onRefusedRequest?: (what: string) => void
}

export const ortWasmFile = (): OnDeviceFile => ({ url: ORT_WASM.url, bytes: ORT_WASM.bytes, sha256: ORT_WASM.sha256 })

/** All files a load fetches: the runtime first, then the models. */
export const runtimeFiles = (models: Readonly<Record<string, OnDeviceFile>>): OnDeviceFile[] => [ortWasmFile(), ...Object.values(models)]

/** The size to state on the button that starts the download. */
export const downloadBytes = (models: Readonly<Record<string, OnDeviceFile>>): number => totalBytes(runtimeFiles(models))

/** True when every file is already in Cache Storage (the load will not use the network). */
export async function allCached(models: Readonly<Record<string, OnDeviceFile>>): Promise<boolean> {
  const hits = await Promise.all(runtimeFiles(models).map((f) => isCached(f)))
  return hits.every(Boolean)
}

// (module (func (result v128) i32.const 0 i8x16.splat i8x16.popcnt)) — validates only with fixed-width SIMD
const SIMD_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11])

interface SupportScope {
  WebAssembly?: { validate?: (bytes: Uint8Array<ArrayBuffer>) => boolean; instantiate?: unknown }
  Worker?: unknown
}

/** Why this browser cannot run the runtime, or null. Cheap; call before offering the download. */
export function unsupportedReason(scope: SupportScope = globalThis as SupportScope): string | null {
  const wa = scope.WebAssembly
  if (typeof wa !== 'object' || typeof wa.instantiate !== 'function' || typeof wa.validate !== 'function') return 'WebAssembly is not available'
  if (typeof scope.Worker !== 'function') return 'Web Workers are not available'
  try {
    if (!wa.validate(SIMD_PROBE)) return 'WebAssembly SIMD is not available (Safari 16.4 or later is needed)'
  } catch (e) {
    return `WebAssembly check failed: ${errorText(e)}`
  }
  return null
}

function withTimeout<T>(p: Promise<T>, ms: number, what: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new OnDeviceError('runtime', `${what} did not finish within ${Math.round(ms / 1000)} s`)), ms)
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

type Ok<Op extends string> = Extract<Response, { ok: true; op: Op }>
type RequestBody = Request extends infer R ? (R extends Request ? Omit<R, 'id'> : never) : never

/** Promise-based wrapper around the worker. */
class WorkerClient {
  private readonly worker: Worker
  private readonly pending = new Map<number, { resolve: (r: Response) => void; reject: (e: Error) => void }>()
  private nextId = 1
  private dead: Error | null = null
  onRefused?: (what: string) => void

  constructor() {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
    this.worker.onmessage = (e: MessageEvent<Response>) => {
      const msg = e.data
      if (msg.id === -1) {
        if ('refused' in msg) this.onRefused?.(msg.refused)
        return
      }
      const p = this.pending.get(msg.id)
      this.pending.delete(msg.id)
      p?.resolve(msg)
    }
    // A worker that cannot start (blocked script, out of memory while compiling) reports here.
    this.worker.onerror = (e: ErrorEvent) => {
      e.preventDefault?.()
      this.fail(new Error(e.message || 'the inference worker stopped'))
    }
    this.worker.onmessageerror = () => this.fail(new Error('a message to the inference worker could not be read'))
  }

  private fail(e: Error) {
    this.dead = e
    for (const p of this.pending.values()) p.reject(e)
    this.pending.clear()
  }

  async call<Op extends Request['op']>(body: Extract<RequestBody, { op: Op }>, transfer: Transferable[] = []): Promise<Ok<Op>> {
    if (this.dead) throw this.dead
    const id = this.nextId++
    const res = await new Promise<Response>((resolve, reject) => {
      this.pending.set(id, { resolve, reject })
      this.worker.postMessage({ ...body, id }, transfer)
    })
    if (!res.ok) throw new Error('error' in res ? res.error : 'refused')
    return res as Ok<Op>
  }

  terminate() {
    this.worker.terminate()
    this.fail(new OnDeviceError('runtime', 'the runtime was released'))
  }
}

/**
 * Download (or read from cache) the runtime and the models, start the worker and create the
 * sessions. Rejects with an `OnDeviceError` whose `kind` selects the message to show.
 */
export async function loadRuntime(opts: LoadOptions): Promise<OnDeviceRuntime> {
  const reason = unsupportedReason()
  if (reason) throw new OnDeviceError('unsupported', reason)

  const names = Object.keys(opts.models)
  const files = runtimeFiles(opts.models)
  const total = totalBytes(files)
  const got = files.map(() => 0)
  const report = (stage: LoadProgress['stage']) => opts.onProgress?.({ stage, loaded: stage === 'init' ? total : got.reduce((a, b) => a + b, 0), total })

  const t0 = performance.now()
  report('download')
  // one failure (or an abort from outside) stops the other downloads too
  const downloads = new AbortController()
  const stopDownloads = () => downloads.abort()
  opts.signal?.addEventListener('abort', stopDownloads)
  if (opts.signal?.aborted) downloads.abort()
  let fetched: FetchedFile[]
  try {
    fetched = await Promise.all(
      files.map((f, i) =>
        fetchVerified(
          f,
          (n) => {
            got[i] = n
            report('download')
          },
          { signal: downloads.signal },
        ),
      ),
    )
  } catch (e) {
    const outside = opts.signal?.aborted
    downloads.abort()
    if (outside) throw e
    throw toOnDeviceError(e, 'network')
  } finally {
    opts.signal?.removeEventListener('abort', stopDownloads)
  }
  const downloadMs = performance.now() - t0
  report('init')

  const t1 = performance.now()
  let client: WorkerClient
  try {
    client = new WorkerClient()
  } catch (e) {
    throw toOnDeviceError(e, 'unsupported')
  }
  client.onRefused = opts.onRefusedRequest
  const onAbort = () => client.terminate()
  opts.signal?.addEventListener('abort', onAbort)
  const io: Record<string, ModelIO> = {}
  try {
    if (opts.signal?.aborted) throw new DOMException('aborted', 'AbortError')
    // The buffers are transferred: after this the page holds no copy of the 15–20 MB.
    const wasm = fetched[0]!.data.buffer
    const init = await withTimeout(client.call({ op: 'init', wasm }, [wasm]), INIT_TIMEOUT_MS, 'starting the runtime')
    for (const [i, name] of names.entries()) {
      const model = fetched[i + 1]!.data.buffer
      const created = await withTimeout(client.call({ op: 'create', name, model }, [model]), INIT_TIMEOUT_MS, `starting the model "${name}"`)
      io[name] = created.io
    }
    const info: RuntimeInfo = {
      backend: 'wasm',
      threads: 1,
      ortVersion: init.version || ORT_VERSION,
      bytes: total,
      fromCache: fetched.every((f) => f.fromCache),
      downloadMs,
      initMs: performance.now() - t1,
    }
    let released = false
    return {
      info,
      io,
      async run(model, feeds, runOpts) {
        if (released) throw new OnDeviceError('runtime', 'the runtime was released')
        try {
          const res = await withTimeout(client.call({ op: 'run', name: model, feeds, outputs: runOpts?.outputs }), RUN_TIMEOUT_MS, 'inference')
          return { outputs: res.outputs, ms: res.ms }
        } catch (e) {
          throw toOnDeviceError(e, 'runtime')
        }
      },
      release() {
        if (released) return
        released = true
        opts.signal?.removeEventListener('abort', onAbort)
        // let the sessions free their memory, then stop the worker either way
        void withTimeout(client.call({ op: 'release' }), 2000, 'release')
          .catch(() => undefined)
          .finally(() => client.terminate())
      },
    }
  } catch (e) {
    opts.signal?.removeEventListener('abort', onAbort)
    client.terminate()
    if (opts.signal?.aborted) throw e
    throw toOnDeviceError(e, 'runtime')
  }
}
