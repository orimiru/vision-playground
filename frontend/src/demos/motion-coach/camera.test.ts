import { describe, expect, it, vi } from 'vitest'
import { cameraPrecheck, classifyCameraError, stopStream } from './camera'
import { refuseCrossOriginFetch } from './landmarker'

describe('classifyCameraError', () => {
  const named = (name: string) => Object.assign(new Error('x'), { name })

  it.each([
    ['NotAllowedError', 'denied'],
    ['PermissionDeniedError', 'denied'],
    ['SecurityError', 'denied'],
    ['NotFoundError', 'notFound'],
    ['DevicesNotFoundError', 'notFound'],
    ['OverconstrainedError', 'notFound'],
    ['NotReadableError', 'inUse'],
    ['AbortError', 'inUse'],
    ['TypeError', 'unsupported'],
    ['SomethingNew', 'unknown'],
  ])('%s → %s', (name, kind) => {
    expect(classifyCameraError(named(name))).toBe(kind)
  })

  it('handles non-error values', () => {
    expect(classifyCameraError(undefined)).toBe('unknown')
    expect(classifyCameraError('denied')).toBe('unknown')
    expect(classifyCameraError({ name: 'NotAllowedError' })).toBe('denied')
  })
})

describe('cameraPrecheck', () => {
  it('explains an insecure page before anything else', () => {
    expect(cameraPrecheck({ isSecureContext: false, hasGetUserMedia: false })).toBe('insecure')
    expect(cameraPrecheck({ isSecureContext: false, hasGetUserMedia: true })).toBe('insecure')
  })
  it('reports a browser without getUserMedia', () => {
    expect(cameraPrecheck({ isSecureContext: true, hasGetUserMedia: false })).toBe('unsupported')
  })
  it('passes when the camera can be requested', () => {
    expect(cameraPrecheck({ isSecureContext: true, hasGetUserMedia: true })).toBeNull()
  })
})

describe('stopStream', () => {
  it('stops every track and tolerates no stream', () => {
    const tracks = [{ stop: vi.fn() }, { stop: vi.fn() }]
    stopStream({ getTracks: () => tracks } as unknown as MediaStream)
    expect(tracks.every((t) => t.stop.mock.calls.length === 1)).toBe(true)
    expect(() => stopStream(null)).not.toThrow()
  })
})

describe('refuseCrossOriginFetch', () => {
  const origin = 'https://example.test'
  const make = () => {
    const real = vi.fn(async () => new Response('ok'))
    const scope = { fetch: real as unknown as typeof fetch }
    return { real, scope, release: refuseCrossOriginFetch(scope, origin) }
  }

  it('refuses cross-origin http(s) requests without touching the network', async () => {
    const { real, scope } = make()
    await expect(scope.fetch('https://odml.pa.googleapis.com/v1/log', { method: 'POST' })).rejects.toThrow(/refused/)
    await expect(scope.fetch(new URL('http://other.test/x'))).rejects.toThrow(/refused/)
    await expect(scope.fetch(new Request('https://other.test/y'))).rejects.toThrow(/refused/)
    expect(real).not.toHaveBeenCalled()
  })

  it('lets same-origin, relative, blob: and data: requests through', async () => {
    const { real, scope } = make()
    await scope.fetch(`${origin}/demos/motion-coach/models/x.task`)
    await scope.fetch('/vision-playground/demos/motion-coach/wasm/vision_wasm_internal.wasm')
    await scope.fetch('blob:https://example.test/1234')
    await scope.fetch('data:text/plain,hi')
    expect(real).toHaveBeenCalledTimes(4)
  })

  it('restores the original fetch on release', () => {
    const { real, scope, release } = make()
    expect(scope.fetch).not.toBe(real)
    release()
    expect(scope.fetch).toBe(real)
  })
})
