import { useCallback, useEffect, useRef, useState } from 'react'
import type { OnDeviceFile } from './download'
import { errorText, toOnDeviceError, type OnDeviceError } from './errors'
import { allCached, downloadBytes, loadRuntime, unsupportedReason, type LoadProgress, type OnDeviceRuntime } from './runtime'

export type OnDeviceStatus = 'idle' | 'loading' | 'ready' | 'error'

export interface OnDeviceState {
  status: OnDeviceStatus
  /** Set when this browser cannot run the runtime at all; the download is then never offered. */
  unsupported: string | null
  /** Whether every file is already stored on this device (null while unknown). */
  cached: boolean | null
  /** Size to state on the load button. */
  bytes: number
  progress: LoadProgress | null
  error: OnDeviceError | null
  runtime: OnDeviceRuntime | null
  /** Start the download / start-up. Call it from a tap only. */
  load: () => void
  /** For the diagnostics line. */
  lastRunMs: number | null
  lastError: string
  noteRun: (ms: number) => void
  noteError: (e: unknown) => void
}

/**
 * State of the on-device runtime for one demo. `models` must be a stable object (a module
 * constant). Nothing is fetched until `load()`; everything is released on unmount.
 */
export function useOnDevice(models: Readonly<Record<string, OnDeviceFile>>): OnDeviceState {
  const [status, setStatus] = useState<OnDeviceStatus>('idle')
  const [progress, setProgress] = useState<LoadProgress | null>(null)
  const [error, setError] = useState<OnDeviceError | null>(null)
  const [runtime, setRuntime] = useState<OnDeviceRuntime | null>(null)
  const [cached, setCached] = useState<boolean | null>(null)
  const [lastRunMs, setLastRunMs] = useState<number | null>(null)
  const [lastError, setLastError] = useState('')
  const [unsupported] = useState(() => unsupportedReason())
  const abortRef = useRef<AbortController | null>(null)
  const runtimeRef = useRef<OnDeviceRuntime | null>(null)
  const loadingRef = useRef(false)

  useEffect(() => {
    let alive = true
    // reading the cache index is local: no request leaves the device
    void allCached(models).then((ok) => alive && setCached(ok))
    return () => {
      alive = false
    }
  }, [models])

  useEffect(
    () => () => {
      loadingRef.current = false
      abortRef.current?.abort()
      runtimeRef.current?.release()
      runtimeRef.current = null
    },
    [],
  )

  const load = useCallback(() => {
    if (loadingRef.current || runtimeRef.current) return
    loadingRef.current = true
    const abort = new AbortController()
    abortRef.current = abort
    setStatus('loading')
    setError(null)
    setProgress(null)
    loadRuntime({
      models,
      signal: abort.signal,
      onProgress: (p) => !abort.signal.aborted && setProgress(p),
      onRefusedRequest: (what) => !abort.signal.aborted && setLastError(`refused: ${what}`),
    }).then(
      (rt) => {
        loadingRef.current = false
        if (abort.signal.aborted) {
          rt.release()
          return
        }
        runtimeRef.current = rt
        setRuntime(rt)
        setStatus('ready')
        setCached(true)
      },
      (e: unknown) => {
        loadingRef.current = false
        if (abort.signal.aborted) return
        const err = toOnDeviceError(e)
        setError(err)
        setLastError(`${err.kind}: ${errorText(err)}`)
        setStatus('error')
      },
    )
  }, [models])

  const noteRun = useCallback((ms: number) => setLastRunMs(ms), [])
  const noteError = useCallback((e: unknown) => {
    const err = toOnDeviceError(e)
    setLastError(`${err.kind}: ${errorText(err)}`)
  }, [])

  return { status, unsupported, cached, bytes: downloadBytes(models), progress, error, runtime, load, lastRunMs, lastError, noteRun, noteError }
}
