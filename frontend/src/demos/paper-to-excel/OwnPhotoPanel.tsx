/**
 * "Try it with your own photo" — On-device AI. An addition to the precomputed samples:
 * nothing here is downloaded or run until the visitor opens the panel and taps "load", and
 * a failure in this panel leaves the samples untouched.
 *
 * Fallbacks: page corners are found automatically → when that fails (or looks wrong) the
 * visitor drags the four corners → when the page has no ruled grid the text is listed line
 * by line.
 */
import { useEffect, useRef, useState } from 'react'
import { InferenceModeBadge } from '@/components/InferenceModeBadge'
import { OnDeviceDiagnostics, OnDeviceLoader } from '@/components/OnDevice'
import { PhotoInput } from '@/components/PhotoInput'
import { useDemoText } from '@/hooks/useDemoText'
import { megabytes } from '@/lib/ondevice/download'
import { errorText, OnDeviceError, toOnDeviceError } from '@/lib/ondevice/errors'
import { decodePhoto, readPixels } from '@/lib/ondevice/image'
import { useOnDevice } from '@/lib/ondevice/useOnDevice'
import { CornerEditor } from './CornerEditor'
import { CvError, type Quad } from './cv'
import { CvClient, loadResources, MODELS, NoTextError, OWN_BYTES, readDocument, WORK_SIDE, type OwnDocument, type ReadProgress, type Resources } from './ownPhoto'
import type { OwnTable } from './structure'

export interface OwnResult {
  /** Changes with every reading, so the editor starts fresh. */
  id: number
  table: OwnTable
  mode: OwnDocument['mode']
  /** Object URLs of the working photo and of the straightened page (JPEG). Revoked by this panel. */
  photoUrl: string
  rectifiedUrl: string
  autoQuad: boolean
  lines: number
  /** For tests and the diagnostics line. */
  info: Pick<OwnDocument, 'timing' | 'detInput' | 'reread' | 'quad'>
}

type Failure = 'photo' | 'noPage' | 'noText' | 'runtime' | 'resources'

const toBlob = (c: HTMLCanvasElement) => new Promise<Blob | null>((resolve) => c.toBlob(resolve, 'image/jpeg', 0.9))

async function rgbaToUrl(rgba: Uint8ClampedArray<ArrayBuffer>, width: number, height: number): Promise<string> {
  const c = document.createElement('canvas')
  c.width = width
  c.height = height
  const ctx = c.getContext('2d')
  if (!ctx) throw new OnDeviceError('runtime', 'no 2d canvas context')
  ctx.putImageData(new ImageData(rgba, width, height), 0, 0)
  const blob = await toBlob(c)
  c.width = c.height = 0
  if (!blob) throw new OnDeviceError('runtime', 'the corrected page could not be encoded for display')
  return URL.createObjectURL(blob)
}

/** Corners to start from when none were found: the photo inset by 8 %. */
const insetQuad = (w: number, h: number): Quad => [
  [0.08 * w, 0.08 * h],
  [0.92 * w, 0.08 * h],
  [0.92 * w, 0.92 * h],
  [0.08 * w, 0.92 * h],
]

export default function OwnPhotoPanel({ result, onResult }: { result: OwnResult | null; onResult: (r: OwnResult | null) => void }) {
  const ui = useDemoText('paper-to-excel')
  const od = useOnDevice(MODELS)
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState<ReadProgress | null>(null)
  const [failure, setFailure] = useState<Failure | null>(null)
  const [photo, setPhoto] = useState<{ url: string; width: number; height: number; info: string } | null>(null)
  /** Corners being adjusted by hand (null = the editor is closed). */
  const [corners, setCorners] = useState<Quad | null>(null)
  const job = useRef(0)
  const cv = useRef<CvClient | null>(null)
  const resources = useRef<Promise<Resources> | null>(null)
  const urls = useRef<{ photo: string | null; rect: string | null }>({ photo: null, rect: null })

  useEffect(
    () => () => {
      job.current++
      cv.current?.terminate()
      cv.current = null
      const u = urls.current
      if (u.photo) URL.revokeObjectURL(u.photo)
      if (u.rect) URL.revokeObjectURL(u.rect)
    },
    [],
  )

  /** The character tables (93 kB): fetched once the visitor has started the download, retried on the next photo if it failed. */
  const getResources = () => {
    resources.current ??= loadResources().catch((e: unknown) => {
      resources.current = null
      throw e
    })
    return resources.current
  }
  // the corner editor opens below the fold on a phone: bring it into view once
  const cornersBox = useRef<HTMLDivElement>(null)
  const editing = corners !== null && !busy
  useEffect(() => {
    if (editing) cornersBox.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [editing])
  const ready = od.status === 'ready'
  useEffect(() => {
    if (ready) getResources().catch(() => undefined)
  }, [ready])

  const fail = (e: unknown, stage: 'photo' | 'resources' | 'read', photoSize?: { width: number; height: number }) => {
    if (e instanceof CvError && e.kind === 'noPage') {
      setFailure('noPage')
      // let the visitor place the corners
      if (photoSize) setCorners((q) => q ?? insetQuad(photoSize.width, photoSize.height))
    } else if (e instanceof NoTextError) setFailure('noText')
    else if (stage === 'photo' && toOnDeviceError(e).kind === 'photo') setFailure('photo')
    else setFailure(stage === 'resources' ? 'resources' : 'runtime')
    od.noteError(e instanceof OnDeviceError ? e : new OnDeviceError('runtime', errorText(e)))
  }

  /** Read the photo that is already in the worker; `quad` = corners placed by hand. */
  const read = async (id: number, size: { url: string; width: number; height: number }, quad?: Quad) => {
    const rt = od.runtime
    const worker = cv.current
    if (!rt || !worker) return
    let res: Resources
    try {
      res = await getResources()
    } catch (e) {
      if (id === job.current) fail(e, 'resources')
      return
    }
    try {
      const doc = await readDocument(rt, worker, res, { width: size.width, height: size.height }, { quad, onProgress: (p) => id === job.current && setProgress(p) })
      const rectUrl = await rgbaToUrl(doc.rectified.rgba, doc.rectified.width, doc.rectified.height)
      if (id !== job.current) {
        URL.revokeObjectURL(rectUrl)
        return
      }
      od.noteRun(doc.timing.detMs + doc.timing.recMs)
      if (urls.current.rect) URL.revokeObjectURL(urls.current.rect)
      urls.current.rect = rectUrl
      setCorners(null)
      onResult({ id, table: doc.table, mode: doc.mode, photoUrl: size.url, rectifiedUrl: rectUrl, autoQuad: doc.autoQuad, lines: doc.lines, info: { timing: doc.timing, detInput: doc.detInput, reread: doc.reread, quad: doc.quad } })
    } catch (e) {
      if (id === job.current) fail(e, 'read', size)
    }
  }

  const start = async (work: (id: number) => Promise<void>) => {
    const id = ++job.current
    setBusy(true)
    setFailure(null)
    setProgress(null)
    try {
      await work(id)
    } finally {
      if (id === job.current) {
        setBusy(false)
        setProgress(null)
      }
    }
  }

  const onPhoto = (file: File) =>
    start(async (id) => {
      let next: { url: string; width: number; height: number; info: string }
      try {
        const decoded = await decodePhoto(file, WORK_SIDE)
        const pixels = readPixels(decoded.canvas)
        const blob = await toBlob(decoded.canvas)
        // the working copy now lives in the worker and in the JPEG for display: give the canvas back
        decoded.canvas.width = decoded.canvas.height = 0
        if (!blob) throw new OnDeviceError('runtime', 'the photo could not be encoded for display')
        cv.current ??= new CvClient()
        await cv.current.setPhoto(pixels)
        next = { url: URL.createObjectURL(blob), width: pixels.width, height: pixels.height, info: `${decoded.originalWidth}×${decoded.originalHeight}→${pixels.width}×${pixels.height}` }
      } catch (e) {
        if (id === job.current) fail(e, 'photo')
        return
      }
      if (id !== job.current) {
        URL.revokeObjectURL(next.url)
        return
      }
      // a new photo replaces the previous one and its result
      onResult(null)
      if (urls.current.photo) URL.revokeObjectURL(urls.current.photo)
      urls.current.photo = next.url
      setPhoto(next)
      setCorners(null)
      await read(id, next)
    })

  const readWithCorners = () => {
    const p = photo
    const q = corners
    if (!p || !q) return
    void start((id) => read(id, p, q))
  }

  const t = result?.info.timing
  const extra = [
    ...(photo ? [`photo: ${photo.info}`] : []),
    ...(result && t
      ? [
          `${result.mode}${result.autoQuad ? '' : ' (manual corners)'}`,
          `page ${Math.round(t.pageMs)} + rectify ${Math.round(t.rectifyMs)} + det ${Math.round(t.detMs)} (${result.info.detInput.join('×')}) + rec ${t.recRuns}×${Math.round(t.recMs / Math.max(1, t.recRuns))} + grid ${Math.round(t.gridMs)} ms = ${(t.totalMs / 1000).toFixed(1)} s`,
        ]
      : []),
  ]
  const mb = megabytes(od.bytes + OWN_BYTES - MODELS.det.bytes - MODELS.rec.bytes)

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
          <p className="text-sm leading-relaxed text-muted" data-testid="own-intro">
            {ui('own.intro', { mb, ownMb: megabytes(OWN_BYTES), runtimeMb: megabytes(od.bytes - MODELS.det.bytes - MODELS.rec.bytes) })}
          </p>
          <ul className="flex list-disc flex-col gap-1 pl-5 text-sm leading-relaxed text-muted" data-testid="own-caveats">
            {(['caveatPrinted', 'caveatPhoto', 'caveatTable', 'caveatCheck', 'caveatSmaller', 'caveatSpeed'] as const).map((k) => (
              <li key={k}>{ui(`own.${k}`)}</li>
            ))}
          </ul>
          <OnDeviceLoader state={od} />
          {ready && <PhotoInput onPhoto={(f) => void onPhoto(f)} busy={busy} />}
          {busy && (
            <div role="status" className="flex flex-col gap-2" data-testid="own-progress" data-stage={progress?.stage}>
              <p className="text-sm text-muted">{progress ? ui(`own.stage.${progress.stage}`, { done: (progress.done ?? 0) + 1, total: progress.total ?? 0 }) : ui('own.stage.photo')}</p>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-raised">
                <div
                  className={`h-full rounded-full bg-accent ${progress?.stage === 'read' ? '' : 'animate-pulse'}`}
                  style={{ width: `${progress?.stage === 'read' && progress.total ? Math.round(10 + (80 * (progress.done ?? 0)) / progress.total) : progress?.stage === 'table' ? 95 : 8}%` }}
                />
              </div>
            </div>
          )}
          {failure && !busy && (
            <div role="alert" className="flex flex-col gap-1 rounded-xl border border-line px-3 py-3" data-testid="own-failure" data-kind={failure}>
              <p className="text-sm font-medium">{ui(`own.failure.${failure}.title`)}</p>
              <p className="text-sm text-muted">{ui(`own.failure.${failure}.body`)}</p>
              {failure === 'noText' && photo && !corners && (
                <button type="button" className="btn mt-1 w-fit" onClick={() => setCorners(insetQuad(photo.width, photo.height))} data-testid="failure-adjust">
                  {ui('own.corners.adjust')}
                </button>
              )}
            </div>
          )}
          {photo && corners && !busy && (
            <div className="flex flex-col gap-2" data-testid="own-corners" style={{ scrollMarginTop: '5rem' }} ref={cornersBox}>
              <p className="text-sm font-medium">{ui('own.corners.title')}</p>
              <p className="text-sm leading-relaxed text-muted">{ui('own.corners.hint')}</p>
              <CornerEditor url={photo.url} width={photo.width} height={photo.height} quad={corners} onChange={setCorners} />
              <div className="flex flex-wrap gap-2">
                <button type="button" className="btn btn-primary" onClick={readWithCorners} data-testid="corners-read">
                  {ui('own.corners.read')}
                </button>
                <button type="button" className="btn" onClick={() => setCorners(null)} data-testid="corners-cancel">
                  {ui('own.corners.cancel')}
                </button>
              </div>
            </div>
          )}
          {result && !busy && !corners && (
            <div className="flex flex-col gap-2" data-testid="own-done">
              <p className="text-sm leading-relaxed text-muted">
                {ui(result.mode === 'table' ? 'own.done' : 'own.doneLines', { s: ((t?.totalMs ?? 0) / 1000).toFixed(1), lines: result.lines, rows: result.table.table.nRows, cols: result.table.table.nCols })}
              </p>
              <div className="flex flex-wrap gap-2">
                <button type="button" className="btn" onClick={() => setCorners(result.info.quad)} data-testid="own-adjust">
                  {ui('own.corners.adjust')}
                </button>
                <button type="button" className="btn" onClick={() => onResult(null)} data-testid="own-back">
                  {ui('own.backToSample')}
                </button>
              </div>
            </div>
          )}
          {(od.status !== 'idle' || od.unsupported) && <OnDeviceDiagnostics state={od} extra={extra} />}
        </>
      )}
    </section>
  )
}
