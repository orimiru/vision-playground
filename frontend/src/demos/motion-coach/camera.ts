/** Camera access. The stream is only ever attached to a <video>; nothing is recorded or sent. */

export type Facing = 'user' | 'environment'

export type CameraErrorKind = 'insecure' | 'unsupported' | 'denied' | 'notFound' | 'inUse' | 'unknown'

/** Reasons the camera cannot even be asked for (checked before prompting). */
export function cameraPrecheck(env: { isSecureContext: boolean; hasGetUserMedia: boolean }): CameraErrorKind | null {
  // Browsers hide navigator.mediaDevices on http:// pages, so test the context first to
  // give the more useful message.
  if (!env.isSecureContext) return 'insecure'
  if (!env.hasGetUserMedia) return 'unsupported'
  return null
}

/** Map a getUserMedia rejection to a message the visitor can act on. */
export function classifyCameraError(e: unknown): CameraErrorKind {
  const name = typeof e === 'object' && e !== null && 'name' in e ? String((e as { name: unknown }).name) : ''
  switch (name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
    case 'SecurityError':
      return 'denied'
    case 'NotFoundError':
    case 'DevicesNotFoundError':
    case 'OverconstrainedError':
      return 'notFound'
    case 'NotReadableError':
    case 'TrackStartError':
    case 'AbortError':
      return 'inUse'
    case 'TypeError':
      return 'unsupported'
    default:
      return 'unknown'
  }
}

export class CameraError extends Error {
  readonly kind: CameraErrorKind
  constructor(kind: CameraErrorKind, detail?: string) {
    super(detail ?? kind)
    this.name = 'CameraError'
    this.kind = kind
  }
}

/** Ask for the camera. Must be called from a user gesture handler. */
export async function openCamera(facing: Facing): Promise<MediaStream> {
  const pre = cameraPrecheck({
    isSecureContext: window.isSecureContext,
    hasGetUserMedia: typeof navigator.mediaDevices?.getUserMedia === 'function',
  })
  if (pre) throw new CameraError(pre)
  const video: MediaTrackConstraints = { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 480 } }
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: false, video })
  } catch (e) {
    throw new CameraError(classifyCameraError(e), e instanceof Error ? `${e.name}: ${e.message}` : String(e))
  }
}

export function stopStream(stream: MediaStream | null | undefined): void {
  stream?.getTracks().forEach((t) => t.stop())
}
