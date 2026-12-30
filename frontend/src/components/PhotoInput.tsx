/**
 * Photo input for on-device modes: file picker, camera capture (the phone's own camera UI
 * through `<input capture>` — no getUserMedia, no permission prompt from this site) and
 * drag-and-drop on desktop. The file is handed to `onPhoto` and never leaves the page;
 * decode it with `decodePhoto` from `@/lib/ondevice/image` (EXIF, size cap).
 */
import { useId, useState, type ChangeEvent, type DragEvent } from 'react'
import { useTranslation } from 'react-i18next'

export function PhotoInput({ onPhoto, disabled = false, busy = false }: { onPhoto: (file: File) => void; disabled?: boolean; busy?: boolean }) {
  const { t } = useTranslation()
  const pickId = useId()
  const cameraId = useId()
  const [over, setOver] = useState(false)
  const off = disabled || busy

  const onChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    // allow picking the same file again
    e.target.value = ''
    if (file) onPhoto(file)
  }
  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setOver(false)
    if (off) return
    const file = e.dataTransfer.files[0]
    if (file) onPhoto(file)
  }
  const label = `btn w-full sm:w-fit ${off ? 'pointer-events-none opacity-40' : 'cursor-pointer'} focus-within:outline focus-within:outline-2 focus-within:outline-accent`

  return (
    <div
      data-testid="photo-input"
      data-over={over || undefined}
      onDragOver={(e) => {
        e.preventDefault()
        if (!off) setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
      className={`flex flex-col gap-2 rounded-xl border border-dashed px-3 py-3 ${over ? 'border-accent' : 'border-line-strong'}`}
    >
      <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap">
        <label htmlFor={pickId} className={`${label} btn-primary`}>
          <input id={pickId} type="file" accept="image/*" className="sr-only" disabled={off} onChange={onChange} data-testid="photo-file" />
          {t('ondevice.photo.choose')}
        </label>
        {/* On phones this opens the camera; on desktop browsers it falls back to the file dialog, so it is shown for touch input only. */}
        <label htmlFor={cameraId} className={`${label} [@media(pointer:fine)]:hidden`}>
          <input id={cameraId} type="file" accept="image/*" capture="environment" className="sr-only" disabled={off} onChange={onChange} data-testid="photo-camera" />
          {t('ondevice.photo.camera')}
        </label>
      </div>
      <p className="hidden text-xs text-faint [@media(pointer:fine)]:block">{t('ondevice.photo.drop')}</p>
      <p className="text-xs leading-relaxed text-faint" data-testid="photo-privacy">
        {t('ondevice.photo.privacy')}
      </p>
      <p role="status" className="text-sm text-muted empty:hidden" data-testid="photo-busy">
        {busy ? t('ondevice.photo.busy') : null}
      </p>
    </div>
  )
}
