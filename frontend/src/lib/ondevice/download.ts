/**
 * Downloading the files of an on-device model: byte-level progress, a stall timeout, a
 * size + SHA-256 check, and Cache Storage so that a second visit needs no network.
 * Everything is same-origin; nothing here runs before the visitor taps "load".
 */
import { errorText, OnDeviceError } from './errors'

/** A file published under frontend/public, with the size and hash this build expects. */
export interface OnDeviceFile {
  /** Absolute or root-relative URL (build it with `publicUrl`). */
  url: string
  /** Exact size in bytes (uncompressed). Progress and the size shown to the visitor use it. */
  bytes: number
  /** Lower-case hex SHA-256 of the file. */
  sha256: string
}

/** No byte for this long = the connection has stalled. */
export const STALL_TIMEOUT_MS = 20_000

export const CACHE_NAME = 'orimiru-ondevice-v1'

type Bytes = Uint8Array<ArrayBuffer>

export interface DownloadOptions {
  stallMs?: number
  fetchFn?: typeof fetch
  signal?: AbortSignal
}

/**
 * Download a file, reporting (uncompressed) bytes as they arrive.
 * Rejects with `stalled`, `notFound` or `network`; an abort through `signal` rejects with the AbortError.
 */
export async function downloadWithProgress(url: string, onBytes: (received: number) => void, opts: DownloadOptions = {}): Promise<Bytes> {
  const stallMs = opts.stallMs ?? STALL_TIMEOUT_MS
  const fetchFn = opts.fetchFn ?? ((input, init) => fetch(input, init))
  const abort = new AbortController()
  const onOuterAbort = () => abort.abort()
  opts.signal?.addEventListener('abort', onOuterAbort)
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
    if (opts.signal?.aborted) abort.abort()
    arm()
    const res = await fetchFn(url, { signal: abort.signal })
    if (!res.ok) throw new OnDeviceError('notFound', `http ${res.status} for ${url}`)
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
    return out
  } catch (e) {
    if (stalled) throw new OnDeviceError('stalled', `no data for ${Math.round(stallMs / 1000)} s while downloading ${url}`)
    if (opts.signal?.aborted) throw e
    if (e instanceof OnDeviceError) throw e
    throw new OnDeviceError('network', `${errorText(e)} (${url})`)
  } finally {
    clearTimeout(timer)
    opts.signal?.removeEventListener('abort', onOuterAbort)
  }
}

/** Hex SHA-256, or null where SubtleCrypto is missing (plain-http pages other than localhost). */
export async function sha256Hex(data: Bytes, subtle: SubtleCrypto | null = globalThis.crypto?.subtle ?? null): Promise<string | null> {
  if (!subtle) return null
  const digest = new Uint8Array(await subtle.digest('SHA-256', data))
  let hex = ''
  for (const b of digest) hex += b.toString(16).padStart(2, '0')
  return hex
}

/** Throws `integrity` (or `notFound` for an HTML fallback page) unless the bytes are the expected file. */
export async function verifyFile(file: OnDeviceFile, data: Bytes, subtle?: SubtleCrypto | null): Promise<void> {
  if (data.length !== file.bytes) {
    // A static host answering a missing file with its 200 HTML page lands here.
    const head = new TextDecoder().decode(data.subarray(0, 64)).trimStart().toLowerCase()
    if (head.startsWith('<!doctype') || head.startsWith('<html')) throw new OnDeviceError('notFound', `got an HTML page instead of ${file.url}`)
    throw new OnDeviceError('integrity', `size ${data.length} B, expected ${file.bytes} B for ${file.url}`)
  }
  const hash = await sha256Hex(data, subtle)
  if (hash !== null && hash !== file.sha256) throw new OnDeviceError('integrity', `sha256 ${hash.slice(0, 12)}…, expected ${file.sha256.slice(0, 12)}… for ${file.url}`)
}

// --- Cache Storage (best effort: private mode, quota and insecure contexts fail silently) ------

const cacheKey = (file: OnDeviceFile) => `${file.url}?sha256=${file.sha256.slice(0, 16)}`

async function openCache(storage: CacheStorage | undefined): Promise<Cache | null> {
  try {
    return storage ? await storage.open(CACHE_NAME) : null
  } catch {
    return null
  }
}

const defaultStorage = (): CacheStorage | undefined => (typeof caches === 'undefined' ? undefined : caches)

export async function isCached(file: OnDeviceFile, storage: CacheStorage | undefined = defaultStorage()): Promise<boolean> {
  try {
    const cache = await openCache(storage)
    return !!cache && !!(await cache.match(cacheKey(file)))
  } catch {
    return false
  }
}

async function cacheRead(file: OnDeviceFile, storage: CacheStorage | undefined): Promise<Bytes | null> {
  try {
    const cache = await openCache(storage)
    const hit = await cache?.match(cacheKey(file))
    if (!cache || !hit) return null
    const data = new Uint8Array(await hit.arrayBuffer())
    try {
      await verifyFile(file, data)
      return data
    } catch {
      await cache.delete(cacheKey(file))
      return null
    }
  } catch {
    return null
  }
}

async function cacheWrite(file: OnDeviceFile, data: Bytes, storage: CacheStorage | undefined): Promise<void> {
  try {
    const cache = await openCache(storage)
    if (!cache) return
    // drop older versions of the same file (same path, other hash) so the cache does not grow with upgrades
    const path = new URL(file.url, 'http://x').pathname
    for (const req of await cache.keys()) if (new URL(req.url).pathname === path) await cache.delete(req)
    await cache.put(cacheKey(file), new Response(data, { headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(data.length) } }))
  } catch {
    /* quota exceeded or storage unavailable: the next visit downloads again */
  }
}

export interface FetchedFile {
  data: Bytes
  fromCache: boolean
}

/** Cache first (verified), else download + verify + store. */
export async function fetchVerified(file: OnDeviceFile, onBytes: (received: number) => void, opts: DownloadOptions & { storage?: CacheStorage } = {}): Promise<FetchedFile> {
  const storage = 'storage' in opts ? opts.storage : defaultStorage()
  const cached = await cacheRead(file, storage)
  if (cached) {
    onBytes(file.bytes)
    return { data: cached, fromCache: true }
  }
  const data = await downloadWithProgress(file.url, (n) => onBytes(Math.min(n, file.bytes)), opts)
  await verifyFile(file, data)
  // awaited: the caller may transfer (detach) the buffer right after this returns
  await cacheWrite(file, data, storage)
  return { data, fromCache: false }
}

export const totalBytes = (files: readonly OnDeviceFile[]): number => files.reduce((n, f) => n + f.bytes, 0)

/** "19.4" for 19.4 MB (decimal megabytes, as phones and carriers count them). */
export const megabytes = (bytes: number): string => {
  const mb = bytes / 1e6
  return mb >= 10 ? String(Math.round(mb)) : mb.toFixed(1)
}
