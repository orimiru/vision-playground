import { useId, type ReactNode, type RefObject } from 'react'
import { useTranslation } from 'react-i18next'

export function ParameterSlider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format = (v) => String(v),
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (v: number) => void
  format?: (v: number) => string
}) {
  const id = useId()
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between text-sm">
        <label htmlFor={id} className="text-muted">
          {label}
        </label>
        <output htmlFor={id} className="font-mono text-text">
          {format(value)}
        </output>
      </div>
      <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="w-full" />
    </div>
  )
}

/** Mutually exclusive options, e.g. Mask / BBox. */
export function Segmented<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string
  options: Array<{ value: T; label: string }>
  value: T
  onChange: (v: T) => void
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-[10px] border border-line-strong p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          onClick={() => onChange(o.value)}
          className="min-h-11 rounded-lg px-3 text-sm text-muted aria-checked:bg-raised aria-checked:text-text"
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function ResetButton({ onClick, disabled }: { onClick: () => void; disabled?: boolean }) {
  const { t } = useTranslation()
  return (
    <button type="button" className="btn" onClick={onClick} disabled={disabled} data-testid="reset">
      {t('demo.reset')}
    </button>
  )
}

export function FullscreenButton({ target }: { target: RefObject<HTMLElement | null> }) {
  const { t } = useTranslation()
  // iPhone Safari has no element fullscreen; hide rather than offer a dead button.
  if (typeof document === 'undefined' || !document.fullscreenEnabled) return null
  return (
    <button
      type="button"
      className="btn"
      onClick={() => {
        if (document.fullscreenElement) void document.exitFullscreen()
        else void target.current?.requestFullscreen()
      }}
    >
      {t('demo.fullscreen')}
    </button>
  )
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function DownloadButton({ getBlob, filename, children }: { getBlob: () => Blob | Promise<Blob>; filename: string; children?: ReactNode }) {
  const { t } = useTranslation()
  return (
    <button type="button" className="btn" onClick={async () => downloadBlob(await getBlob(), filename)}>
      {children ?? t('demo.download')}
    </button>
  )
}

export function Stat({ label, value, unit }: { label: string; value: ReactNode; unit?: string }) {
  return (
    <div className="flex flex-col">
      <span className="text-xs text-faint">{label}</span>
      <span className="font-mono text-2xl font-semibold tabular-nums leading-tight">
        {value}
        {unit && <span className="ml-1 text-sm font-normal text-muted">{unit}</span>}
      </span>
    </div>
  )
}
