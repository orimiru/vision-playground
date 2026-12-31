/**
 * Inference worker: ONNX Runtime Web, WebAssembly backend, one thread (GitHub Pages cannot
 * send the COOP/COEP headers that SharedArrayBuffer threads need). Running here keeps the
 * page responsive during a 1–8 s run.
 *
 * The worker never touches the network: the page downloads the runtime and the models
 * (progress, hash check, cache) and hands the bytes over. To make "nothing leaves the
 * device" hold even if a future runtime version starts phoning home, every network API is
 * replaced by one that refuses and reports the attempt.
 */
import * as ort from 'onnxruntime-web/wasm'
import type { Request, Response, TensorData, TensorLike, TensorType } from './protocol'

const scope = self as unknown as {
  postMessage(message: Response, transfer?: Transferable[]): void
  onmessage: ((e: MessageEvent<Request>) => void) | null
  fetch: typeof fetch
  XMLHttpRequest?: unknown
  WebSocket?: unknown
  importScripts?: unknown
}

const refuse = (what: string): never => {
  scope.postMessage({ id: -1, ok: false, refused: what })
  throw new TypeError(`network access refused in the inference worker: ${what}`)
}
const urlOf = (input: RequestInfo | URL) => (typeof input === 'string' ? input : input instanceof URL ? input.href : input.url)
const originalFetch = scope.fetch.bind(self)
scope.fetch = (input, init) => {
  const url = urlOf(input)
  // in-memory URLs only
  if (/^(blob|data):/.test(url)) return originalFetch(input, init)
  try {
    return refuse(`fetch ${url}`)
  } catch (e) {
    return Promise.reject(e instanceof Error ? e : new Error(String(e)))
  }
}
class Refused {
  constructor(...args: unknown[]) {
    refuse(`${new.target.name} ${String(args[0] ?? '')}`)
  }
}
scope.XMLHttpRequest = class XMLHttpRequest extends Refused {}
scope.WebSocket = class WebSocket extends Refused {}
scope.importScripts = (...urls: string[]) => refuse(`importScripts ${urls.join(' ')}`)

const sessions = new Map<string, ort.InferenceSession>()

const message = (e: unknown) => (e instanceof Error ? `${e.name}: ${e.message}` : String(e))

function toLike(t: ort.Tensor): TensorLike {
  const type = t.type as TensorType
  // copy out of the WebAssembly heap view so the buffer can be transferred
  const data = (t.data as TensorData).slice() as TensorData
  return { type, data, dims: [...t.dims] }
}

async function handle(req: Request): Promise<{ res: Response; transfer?: Transferable[] }> {
  const t0 = performance.now()
  switch (req.op) {
    case 'init': {
      ort.env.wasm.numThreads = 1
      ort.env.wasm.proxy = false
      ort.env.wasm.wasmBinary = req.wasm
      ort.env.logLevel = 'error'
      // Compiling here (not lazily at the first session) gives the page a clean "runtime failed" vs "model failed".
      await WebAssembly.compile(req.wasm)
      return { res: { id: req.id, ok: true, op: 'init', ms: performance.now() - t0, version: ort.env.versions.web ?? '' } }
    }
    case 'create': {
      const session = await ort.InferenceSession.create(new Uint8Array(req.model), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' })
      sessions.set(req.name, session)
      return { res: { id: req.id, ok: true, op: 'create', ms: performance.now() - t0, io: { inputs: [...session.inputNames], outputs: [...session.outputNames] } } }
    }
    case 'run': {
      const session = sessions.get(req.name)
      if (!session) throw new Error(`no model named "${req.name}"`)
      const feeds: Record<string, ort.Tensor> = {}
      for (const [name, t] of Object.entries(req.feeds)) feeds[name] = new ort.Tensor(t.type, t.data, [...t.dims])
      const results = req.outputs ? await session.run(feeds, [...req.outputs]) : await session.run(feeds)
      const ms = performance.now() - t0
      const outputs: Record<string, TensorLike> = {}
      const transfer: Transferable[] = []
      for (const [name, t] of Object.entries(results)) {
        const like = toLike(t)
        outputs[name] = like
        transfer.push(like.data.buffer as ArrayBuffer)
        t.dispose()
      }
      return { res: { id: req.id, ok: true, op: 'run', ms, outputs }, transfer }
    }
    case 'release': {
      for (const s of sessions.values()) await s.release().catch(() => undefined)
      sessions.clear()
      return { res: { id: req.id, ok: true, op: 'release' } }
    }
  }
}

// one request at a time, in arrival order
let queue: Promise<void> = Promise.resolve()
scope.onmessage = (e) => {
  const req = e.data
  queue = queue.then(async () => {
    try {
      const { res, transfer } = await handle(req)
      scope.postMessage(res, transfer)
    } catch (err) {
      scope.postMessage({ id: req.id, ok: false, error: message(err) })
    }
  })
}
