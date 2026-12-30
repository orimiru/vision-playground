/**
 * "Try it with your own photo" — On-device AI. An addition to the precomputed samples:
 * nothing here is downloaded or run until the visitor opens the panel and taps "load", and
 * a failure in this panel leaves the samples untouched.
 */
import { useEffect, useRef, useState } from 'react'
import { InferenceModeBadge } from '@/components/InferenceModeBadge'
import { OnDeviceDiagnostics, OnDeviceLoader } from '@/components/OnDevice'
import { PhotoInput } from '@/components/PhotoInput'
import { useDemoText } from '@/hooks/useDemoText'
import { errorText, OnDeviceError, toOnDeviceError } from '@/lib/ondevice/errors'
import { decodePhoto } from '@/lib/ondevice/image'
import { useOnDevice } from '@/lib/ondevice/useOnDevice'
import { cutOutPhoto, MODELS, NoProductError, WORK_SIDE, type OwnCutout } from './ownPhoto'

export interface OwnResult {
  cutout: OwnCutout
  /** Object URL of the working photo (JPEG), for the "original" view. Revoked by this panel. */
  photoUrl: string
  photoSize: { width: number; height: number }
}

type Failure = 'photo' | 'noProduct' | 'runtime'

const canvasBlob = (c: HTMLCanvasElement) => new Promise<Blob | null>((resolve) => c.toBlob(resolve, 'image/jpeg', 0.9))

export default function OwnPhotoPanel({ result, onResult }: { result: OwnResult | null; onResult: (r: OwnResult | null) => void }) {
  const ui = useDemoText('product-studio')
  const od = useOnDevice(MODELS)
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [failure, setFailure] = useState<Failure | null>(null)
  const [photoInfo, setPhotoInfo] = useState('')
  const job = useRef(0)
  const urlRef = useRef<string | null>(null)

  useEffect(
    () => () => {
      job.current++
      if (urlRef.current) URL.revokeObjectURL(urlRef.current)
    },
    [],
  )

  const onPhoto = async (file: File) => {
    const rt = od.runtime
    if (!rt) return
    const id = ++job.current
    setBusy(true)
    setFailure(null)
    try {
      const photo = await decodePhoto(file, WORK_SIDE)
      setPhotoInfo(`${photo.originalWidth}×${photo.originalHeight}→${photo.width}×${photo.height}`)
      const cutout = await cutOutPhoto(rt, photo)
      const blob = await canvasBlob(photo.canvas)
      const photoSize = { width: photo.width, height: photo.height }
      // the working copy is no longer needed: give its memory back
      photo.canvas.width = photo.canvas.height = 0
      if (id !== job.current) return
      if (!blob) throw new OnDeviceError('runtime', 'the photo could not be encoded for display')
      od.noteRun(cutout.inferMs)
      if (urlRef.current) URL.revokeObjectURL(urlRef.current)
      urlRef.current = URL.createObjectURL(blob)
      cutout.canvas.dataset.testid = 'own-cutout'
      cutout.canvas.dataset.bbox = cutout.bbox.join(',')
      cutout.canvas.dataset.work = `${photoSize.width},${photoSize.height}`
      cutout.canvas.dataset.postMs = String(Math.round(cutout.postMs))
      onResult({ cutout, photoUrl: urlRef.current, photoSize })
    } catch (e) {
      if (id !== job.current) return
      if (e instanceof NoProductError) setFailure('noProduct')
      else {
        const err = toOnDeviceError(e)
        setFailure(err.kind === 'photo' ? 'photo' : 'runtime')
      }
      od.noteError(e instanceof NoProductError ? new OnDeviceError('runtime', errorText(e)) : e)
    } finally {
      if (id === job.current) setBusy(false)
    }
  }

  const c = result?.cutout
  const extra = [...(photoInfo ? [`photo: ${photoInfo}`] : []), ...(c ? [`post: ${Math.round(c.postMs)} ms`, `cover: ${Math.round(c.coverage * 100)}%`] : [])]

  return (
    <section className="card flex flex-col gap-3 p-4" data-testid="own-panel" aria-label={ui('own.title')}>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <div className="flex min-w-0 flex-col gap-1.5">
          <InferenceModeBadge mode="on-device" />
          <h2 className="text-base font-medium">{ui('own.title')}</h2>
        </div>
        <button type="button" className="btn" aria-expanded={open} onClick={() => setOpen((v) => !v)} data-testid="own-toggle">
          {open ? ui('own.close') : ui('own.open')}
        </button>
      </div>
      {open && (
        <>
          <p className="text-sm leading-relaxed text-muted">{ui('own.intro')}</p>
          <ul className="flex list-disc flex-col gap-1 pl-5 text-sm leading-relaxed text-muted" data-testid="own-caveats">
            <li>{ui('own.caveatWorks')}</li>
            <li>{ui('own.caveatFails')}</li>
            <li>{ui('own.caveatEdges')}</li>
          </ul>
          <OnDeviceLoader state={od} />
          {od.status === 'ready' && <PhotoInput onPhoto={(f) => void onPhoto(f)} busy={busy} />}
          {failure && (
            <div role="alert" className="flex flex-col gap-1 rounded-xl border border-line px-3 py-3" data-testid="own-failure" data-kind={failure}>
              <p className="text-sm font-medium">{ui(`own.failure.${failure}.title`)}</p>
              <p className="text-sm text-muted">{ui(`own.failure.${failure}.body`)}</p>
            </div>
          )}
          {result && !busy && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2" data-testid="own-done">
              <p className="text-sm text-muted">{ui('own.done', { s: ((c!.inferMs + c!.postMs) / 1000).toFixed(1) })}</p>
              <button type="button" className="btn" onClick={() => onResult(null)} data-testid="own-back">
                {ui('own.backToSample')}
              </button>
            </div>
          )}
          {(od.status !== 'idle' || od.unsupported) && <OnDeviceDiagnostics state={od} extra={extra} />}
        </>
      )}
    </section>
  )
}
