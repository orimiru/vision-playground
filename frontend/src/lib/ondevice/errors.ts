/**
 * Every failure of the on-device path carries a `kind` (which localized message to show,
 * `ondevice.error.<kind>`) and the text of the underlying error (shown on the diagnostics
 * line, so a failure on a real phone can be read back to us).
 */
export type OnDeviceErrorKind =
  /** No WebAssembly, no WebAssembly SIMD (Safari < 16.4) or no Web Worker. Nothing was downloaded. */
  | 'unsupported'
  /** A file answered 404 / another HTTP error, or the host answered with its HTML fallback. */
  | 'notFound'
  /** The request failed before or while the body arrived. */
  | 'network'
  /** No byte for STALL_TIMEOUT_MS. */
  | 'stalled'
  /** Size or SHA-256 differs from what this build expects. */
  | 'integrity'
  /** The browser refused to compile WebAssembly (Content-Security-Policy, lockdown mode). */
  | 'blocked'
  /** The runtime or the model failed to start, or inference threw (includes out-of-memory). */
  | 'runtime'
  /** The photo could not be decoded (not an image, or a format this browser cannot read). */
  | 'photo'

export class OnDeviceError extends Error {
  readonly kind: OnDeviceErrorKind
  constructor(kind: OnDeviceErrorKind, detail: string) {
    super(detail)
    this.name = 'OnDeviceError'
    this.kind = kind
  }
}

export const errorText = (e: unknown): string => (e instanceof Error ? (e.name && e.name !== 'Error' && e.name !== 'OnDeviceError' ? `${e.name}: ${e.message}` : e.message) : String(e))

export function toOnDeviceError(e: unknown, fallback: OnDeviceErrorKind = 'runtime'): OnDeviceError {
  if (e instanceof OnDeviceError) return e
  const text = errorText(e)
  // Chrome: "…violates the following Content Security Policy directive…"; Safari: "Refused to create a WebAssembly object because 'unsafe-eval'…"
  if (/content security policy|unsafe-eval|wasm code generation disallowed/i.test(text)) return new OnDeviceError('blocked', text)
  return new OnDeviceError(fallback, text)
}
