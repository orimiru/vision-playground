import { describe, expect, it, vi } from 'vitest'
import { DOWNLOAD_BYTES, DOWNLOADS, downloadWithProgress, LandmarkerError, refuseCrossOriginFetch } from './landmarker'

function streamResponse(chunks: Uint8Array[], opts: { status?: number; hangAfter?: number; signal?: AbortSignal } = {}): Response {
  let i = 0
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (opts.hangAfter !== undefined && i >= opts.hangAfter) {
        // never deliver another byte; fail like a real fetch when aborted
        return new Promise<void>((_, reject) => opts.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))))
      }
      if (i < chunks.length) controller.enqueue(chunks[i++]!)
      else controller.close()
      return undefined
    },
  })
  return new Response(body, { status: opts.status ?? 200 })
}

describe('downloadWithProgress', () => {
  it('reports bytes as they arrive and returns the whole file', async () => {
    const seen: number[] = []
    const fetchFn = vi.fn(async () => streamResponse([new Uint8Array(1000).fill(1), new Uint8Array(500).fill(2)]))
    const out = await downloadWithProgress('/x.bin', (n) => seen.push(n), { fetchFn })
    expect(seen).toEqual([1000, 1500])
    expect(out).toHaveLength(1500)
    expect(out[0]).toBe(1)
    expect(out[1499]).toBe(2)
  })

  it('turns a missing file into a "model" error with the status in the detail', async () => {
    const p = downloadWithProgress('/missing.task', () => undefined, { fetchFn: async () => streamResponse([], { status: 404 }) })
    await expect(p).rejects.toMatchObject({ name: 'LandmarkerError', kind: 'model' })
    await expect(p).rejects.toThrow(/http 404/)
  })

  it('refuses a tiny body (a host answering with its HTML fallback)', async () => {
    const p = downloadWithProgress('/x.wasm', () => undefined, { fetchFn: async () => streamResponse([new Uint8Array(200)]) })
    await expect(p).rejects.toMatchObject({ kind: 'model' })
  })

  it('reports a network failure as "model"', async () => {
    const p = downloadWithProgress('/x', () => undefined, { fetchFn: async () => Promise.reject(new TypeError('Load failed')) })
    await expect(p).rejects.toMatchObject({ kind: 'model' })
    await expect(p).rejects.toThrow(/Load failed/)
  })

  it('times out when the connection stalls, and says so', async () => {
    const fetchFn = async (_url: RequestInfo | URL, init?: RequestInit) => streamResponse([new Uint8Array(2000)], { hangAfter: 1, signal: init?.signal ?? undefined })
    const seen: number[] = []
    const p = downloadWithProgress('/slow.wasm', (n) => seen.push(n), { fetchFn, stallMs: 40 })
    await expect(p).rejects.toBeInstanceOf(LandmarkerError)
    await expect(p).rejects.toMatchObject({ kind: 'timeout' })
    expect(seen).toEqual([2000]) // progress was real up to the stall
  })
})

describe('download list', () => {
  it('adds up to the size shown to the visitor (about 19 MB)', () => {
    expect(DOWNLOAD_BYTES).toBe(DOWNLOADS[0].bytes + DOWNLOADS[1].bytes)
    expect(DOWNLOAD_BYTES / 1024 / 1024).toBeGreaterThan(18)
    expect(DOWNLOAD_BYTES / 1024 / 1024).toBeLessThan(20)
  })
})

describe('refuseCrossOriginFetch', () => {
  it('lets same-origin and blob/data URLs through and refuses other origins, then restores fetch', async () => {
    const calls: string[] = []
    const original = (async (input: RequestInfo | URL) => {
      calls.push(String(input))
      return new Response('ok')
    }) as typeof fetch
    const scope = { fetch: original }
    const release = refuseCrossOriginFetch(scope, 'https://example.test')
    await scope.fetch('/a.bin')
    await scope.fetch('https://example.test/b.bin')
    await scope.fetch('blob:https://example.test/1234')
    await expect(scope.fetch('https://odml.pa.googleapis.com/v1/log')).rejects.toThrow(/cross-origin request refused/)
    await expect(scope.fetch(new URL('http://other.test/x'))).rejects.toThrow(/refused/)
    expect(calls).toEqual(['/a.bin', 'https://example.test/b.bin', 'blob:https://example.test/1234'])
    release()
    expect(scope.fetch).toBe(original)
  })
})
