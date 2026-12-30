import { describe, expect, it, vi } from 'vitest'
import sitePackage from '../../../package.json'
import { CACHE_NAME, downloadWithProgress, fetchVerified, isCached, megabytes, sha256Hex, totalBytes, verifyFile, type OnDeviceFile } from './download'
import { OnDeviceError, toOnDeviceError } from './errors'
import { fitWithin, IMAGENET_MEAN, IMAGENET_STD, resample, rgbToCHW } from './image'
import { ORT_VERSION, ORT_WASM } from './ort-files'
import { downloadBytes, runtimeFiles, unsupportedReason } from './runtime'

function streamResponse(chunks: Uint8Array[], opts: { status?: number; hangAfter?: number; signal?: AbortSignal } = {}): Response {
  let i = 0
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (opts.hangAfter !== undefined && i >= opts.hangAfter) return new Promise<void>((_, reject) => opts.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))))
      if (i < chunks.length) controller.enqueue(chunks[i++]!)
      else controller.close()
      return undefined
    },
  })
  return new Response(body, { status: opts.status ?? 200 })
}

const payload = new Uint8Array(3000).map((_, i) => i % 251)
// sha256 of `payload` (checked against SubtleCrypto in the first verifyFile test)
const FILE: OnDeviceFile = { url: '/vision-playground/models/x.onnx', bytes: payload.length, sha256: 'e8ca4bf83f56152c01649f88bd7c91b15ae8137d9a709572e04fae55894ea75e' }
const sha = async (data: Uint8Array<ArrayBuffer>) => (await sha256Hex(data))!
const serve = (data: Uint8Array = payload) => vi.fn(async () => streamResponse([data.slice(0, 1000), data.slice(1000)]))

/** In-memory stand-in for Cache Storage. */
function fakeStorage(opts: { failPut?: boolean } = {}) {
  const store = new Map<string, Uint8Array>()
  const abs = (k: RequestInfo | URL) => new URL(typeof k === 'string' ? k : k instanceof URL ? k.href : k.url, 'http://site.test').href
  const cache = {
    match: async (k: RequestInfo | URL) => (store.has(abs(k)) ? new Response(store.get(abs(k))!.slice()) : undefined),
    put: async (k: RequestInfo | URL, res: Response) => {
      if (opts.failPut) throw new DOMException('quota', 'QuotaExceededError')
      store.set(abs(k), new Uint8Array(await res.arrayBuffer()))
    },
    delete: async (k: RequestInfo | URL) => store.delete(abs(k)),
    keys: async () => [...store.keys()].map((url) => ({ url })),
  }
  const opened: string[] = []
  const storage = {
    open: async (name: string) => {
      opened.push(name)
      return cache
    },
  } as unknown as CacheStorage
  return { storage, store, opened }
}

describe('downloadWithProgress', () => {
  it('reports bytes as they arrive and returns the whole file', async () => {
    const seen: number[] = []
    const out = await downloadWithProgress('/x.bin', (n) => seen.push(n), { fetchFn: serve() })
    expect(seen).toEqual([1000, 3000])
    expect(await sha(out)).toBe(FILE.sha256)
  })
  it('maps an HTTP error to notFound, a network failure to network', async () => {
    const missing = downloadWithProgress('/m.onnx', () => undefined, { fetchFn: async () => streamResponse([], { status: 404 }) })
    await expect(missing).rejects.toMatchObject({ name: 'OnDeviceError', kind: 'notFound' })
    await expect(missing).rejects.toThrow(/http 404/)
    const offline = downloadWithProgress('/m.onnx', () => undefined, { fetchFn: async () => Promise.reject(new TypeError('Load failed')) })
    await expect(offline).rejects.toMatchObject({ kind: 'network' })
    await expect(offline).rejects.toThrow(/Load failed/)
  })
  it('times out when no byte arrives, and says so', async () => {
    const fetchFn = async (_u: RequestInfo | URL, init?: RequestInit) => streamResponse([new Uint8Array(2000)], { hangAfter: 1, signal: init?.signal ?? undefined })
    const seen: number[] = []
    const p = downloadWithProgress('/slow.wasm', (n) => seen.push(n), { fetchFn, stallMs: 40 })
    await expect(p).rejects.toMatchObject({ kind: 'stalled' })
    expect(seen).toEqual([2000])
  })
  it('an abort from outside rejects with the abort, not with an on-device error', async () => {
    const abort = new AbortController()
    const fetchFn = async (_u: RequestInfo | URL, init?: RequestInit) => streamResponse([new Uint8Array(10)], { hangAfter: 1, signal: init?.signal ?? undefined })
    const p = downloadWithProgress('/x', () => undefined, { fetchFn, signal: abort.signal, stallMs: 5000 })
    setTimeout(() => abort.abort(), 10)
    await expect(p).rejects.toMatchObject({ name: 'AbortError' })
  })
})

describe('verifyFile', () => {
  it('accepts the expected bytes', async () => {
    await expect(verifyFile(FILE, payload)).resolves.toBeUndefined()
    expect(await sha256Hex(payload)).toBe(FILE.sha256)
  })
  it('rejects a wrong size, a wrong hash, and names an HTML fallback page as notFound', async () => {
    await expect(verifyFile(FILE, payload.slice(0, 100))).rejects.toMatchObject({ kind: 'integrity' })
    const flipped = payload.slice()
    flipped[5] = flipped[5]! ^ 1
    await expect(verifyFile(FILE, flipped)).rejects.toMatchObject({ kind: 'integrity' })
    const html = new TextEncoder().encode('<!doctype html><html><body>404</body></html>') as Uint8Array<ArrayBuffer>
    await expect(verifyFile(FILE, html)).rejects.toMatchObject({ kind: 'notFound' })
  })
  it('falls back to the size check alone where SubtleCrypto is missing', async () => {
    expect(await sha256Hex(payload, null)).toBeNull()
    const flipped = payload.slice()
    flipped[5] = flipped[5]! ^ 1
    await expect(verifyFile(FILE, flipped, null)).resolves.toBeUndefined()
    await expect(verifyFile(FILE, flipped.slice(1), null)).rejects.toMatchObject({ kind: 'integrity' })
  })
})

describe('fetchVerified + Cache Storage', () => {
  it('downloads once, then serves the second load from the cache without a request', async () => {
    const { storage, store, opened } = fakeStorage()
    const fetchFn = serve()
    expect(await isCached(FILE, storage)).toBe(false)
    const first = await fetchVerified(FILE, () => undefined, { fetchFn, storage })
    expect(first.fromCache).toBe(false)
    expect(store.size).toBe(1)
    expect([...store.keys()][0]).toContain(`sha256=${FILE.sha256.slice(0, 16)}`)
    expect(opened[0]).toBe(CACHE_NAME)
    expect(await isCached(FILE, storage)).toBe(true)
    const seen: number[] = []
    const second = await fetchVerified(FILE, (n) => seen.push(n), { fetchFn, storage })
    expect(second.fromCache).toBe(true)
    expect(await sha(second.data)).toBe(FILE.sha256)
    expect(seen).toEqual([FILE.bytes])
    expect(fetchFn).toHaveBeenCalledTimes(1)
  })
  it('replaces an older version of the same file and ignores a damaged entry', async () => {
    const { storage, store } = fakeStorage()
    store.set('http://site.test/vision-playground/models/x.onnx?sha256=0000000000000000', new Uint8Array(10))
    await fetchVerified(FILE, () => undefined, { fetchFn: serve(), storage })
    expect([...store.keys()]).toEqual([`http://site.test${FILE.url}?sha256=${FILE.sha256.slice(0, 16)}`])
    // damage the stored copy: the next load downloads again
    store.set([...store.keys()][0]!, payload.slice(0, 50))
    const fetchFn = serve()
    const again = await fetchVerified(FILE, () => undefined, { fetchFn, storage })
    expect(again.fromCache).toBe(false)
    expect(fetchFn).toHaveBeenCalledTimes(1)
  })
  it('works without Cache Storage and when storing fails (private mode, quota)', async () => {
    const none = await fetchVerified(FILE, () => undefined, { fetchFn: serve(), storage: undefined })
    expect(none.fromCache).toBe(false)
    const { storage } = fakeStorage({ failPut: true })
    const full = await fetchVerified(FILE, () => undefined, { fetchFn: serve(), storage })
    expect(await sha(full.data)).toBe(FILE.sha256)
    const throwing = { open: async () => Promise.reject(new DOMException('denied', 'SecurityError')) } as unknown as CacheStorage
    expect(await isCached(FILE, throwing)).toBe(false)
    expect((await fetchVerified(FILE, () => undefined, { fetchFn: serve(), storage: throwing })).fromCache).toBe(false)
  })
  it('refuses a download that does not match, and does not cache it', async () => {
    const { storage, store } = fakeStorage()
    const bad = payload.slice()
    bad[0] = 99
    await expect(fetchVerified(FILE, () => undefined, { fetchFn: serve(bad), storage })).rejects.toMatchObject({ kind: 'integrity' })
    expect(store.size).toBe(0)
  })
})

describe('errors', () => {
  it('recognises a Content-Security-Policy refusal as "blocked"', () => {
    expect(toOnDeviceError(new Error("Refused to compile or instantiate WebAssembly module because 'unsafe-eval' is not an allowed source")).kind).toBe('blocked')
    expect(toOnDeviceError(new Error('WebAssembly.compile(): violates the following Content Security Policy directive')).kind).toBe('blocked')
    expect(toOnDeviceError(new RangeError('Out of memory')).kind).toBe('runtime')
    expect(toOnDeviceError(new RangeError('Out of memory')).message).toBe('RangeError: Out of memory')
    const same = new OnDeviceError('stalled', 'x')
    expect(toOnDeviceError(same)).toBe(same)
  })
})

describe('runtime', () => {
  it('says why a browser is unsupported — before anything is downloaded', () => {
    expect(unsupportedReason({})).toMatch(/WebAssembly is not available/)
    const wa = { instantiate: () => undefined, validate: () => false }
    expect(unsupportedReason({ WebAssembly: wa })).toMatch(/Workers/)
    expect(unsupportedReason({ WebAssembly: wa, Worker: class {} })).toMatch(/SIMD.*Safari 16\.4/)
    expect(unsupportedReason({ WebAssembly: { ...wa, validate: () => true }, Worker: class {} })).toBeNull()
  })
  it('the SIMD probe is a valid module for an engine with SIMD (Node here)', () => {
    expect(unsupportedReason({ WebAssembly, Worker: class {} })).toBeNull()
  })
  it('states the download size: runtime + models', () => {
    const models = { a: FILE, b: { ...FILE, bytes: 1_000_000 } }
    expect(runtimeFiles(models).map((f) => f.bytes)).toEqual([ORT_WASM.bytes, FILE.bytes, 1_000_000])
    expect(downloadBytes(models)).toBe(ORT_WASM.bytes + FILE.bytes + 1_000_000)
    expect(totalBytes([])).toBe(0)
    expect(megabytes(19_423_713)).toBe('19')
    expect(megabytes(4_574_861)).toBe('4.6')
  })
})

describe('the self-hosted runtime binary matches the installed package', () => {
  // Fails after an onnxruntime-web upgrade until ort-files.ts carries the new values (printed in the diff).
  it('size and hash of the WebAssembly file', async () => {
    // Vitest runs in Node: read the file the `?url` import points at (a path under the project root).
    const node = (globalThis as unknown as { process: { cwd(): string; getBuiltinModule(name: 'node:fs'): { readFileSync(path: string): Uint8Array<ArrayBuffer> } } }).process
    const wasm = new Uint8Array(node.getBuiltinModule('node:fs').readFileSync(`${node.cwd()}${ORT_WASM.url}`))
    expect({ bytes: wasm.length, sha256: await sha256Hex(wasm) }).toEqual({ bytes: ORT_WASM.bytes, sha256: ORT_WASM.sha256 })
  })
  it('package.json pins the exact version', () => {
    expect(sitePackage.dependencies['onnxruntime-web']).toBe(ORT_VERSION)
  })
})

describe('image helpers', () => {
  it('fits within a cap without upscaling', () => {
    expect(fitWithin(8064, 6048, 1024)).toEqual({ width: 1024, height: 768 })
    expect(fitWithin(3024, 4032, 1024)).toEqual({ width: 768, height: 1024 })
    expect(fitWithin(640, 480, 1024)).toEqual({ width: 640, height: 480 })
    expect(fitWithin(5000, 3, 1024)).toEqual({ width: 1024, height: 1 })
  })
  it('area resampling keeps the mean and handles non-integer factors', () => {
    const src = Float32Array.from({ length: 7 * 5 }, (_, i) => (i * 37) % 11)
    const mean = (a: ArrayLike<number>) => Array.from(a).reduce((s, v) => s + v, 0) / a.length
    expect(mean(resample(src, 7, 5, 1, 3, 2))).toBeCloseTo(mean(src), 4)
    expect([...resample([1, 3, 5, 7], 4, 1, 1, 2, 1)]).toEqual([2, 6])
    expect([...resample(src, 7, 5, 1, 7, 5)]).toEqual([...src])
  })
  it('lays out NCHW with mean/std, optionally BGR', () => {
    const rgb = [255, 0, 127.5, 0, 255, 255]
    const t = rgbToCHW(rgb, 2, 1, { mean: IMAGENET_MEAN, std: IMAGENET_STD })
    expect(t[0]).toBeCloseTo((1 - 0.485) / 0.229, 5)
    expect(t[1]).toBeCloseTo((0 - 0.485) / 0.229, 5)
    expect(t[2]).toBeCloseTo((0 - 0.456) / 0.224, 5)
    expect(t[4]).toBeCloseTo((0.5 - 0.406) / 0.225, 5)
    expect([...rgbToCHW(rgb, 2, 1, { bgr: true, scale: 255 })].map((v) => Math.round(v * 100) / 100)).toEqual([0.5, 1, 0, 1, 1, 0])
  })
})
