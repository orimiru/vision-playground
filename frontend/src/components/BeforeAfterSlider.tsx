import { useId, useState, type ReactNode } from 'react'

/** Wipe comparison. `before` and `after` are same-size layers; a range input drives the split (keyboard accessible). */
export function BeforeAfterSlider({
  before,
  after,
  aspect,
  label,
  beforeLabel,
  afterLabel,
  initial = 50,
}: {
  before: ReactNode
  after: ReactNode
  aspect: number
  label: string
  beforeLabel: string
  afterLabel: string
  initial?: number
}) {
  const [pos, setPos] = useState(initial)
  const id = useId()
  return (
    <div className="stage w-full select-none" style={{ aspectRatio: String(aspect) }}>
      <div className="absolute inset-0 [&>*]:h-full [&>*]:w-full [&>*]:object-contain">{after}</div>
      <div className="absolute inset-0 [&>*]:h-full [&>*]:w-full [&>*]:object-contain" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}>
        {before}
      </div>
      <div className="pointer-events-none absolute inset-y-0 w-px bg-text" style={{ left: `${pos}%` }}>
        <span className="absolute top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-text text-ink shadow-lg">⇆</span>
      </div>
      <span className="pointer-events-none absolute left-2 top-2 rounded-md bg-ink/75 px-2 py-0.5 text-xs">{beforeLabel}</span>
      <span className="pointer-events-none absolute right-2 top-2 rounded-md bg-ink/75 px-2 py-0.5 text-xs">{afterLabel}</span>
      <label htmlFor={id} className="sr-only">
        {label}
      </label>
      <input
        id={id}
        type="range"
        min={0}
        max={100}
        step={0.5}
        value={pos}
        onChange={(e) => setPos(Number(e.target.value))}
        className="absolute inset-0 !h-full w-full cursor-ew-resize opacity-0"
        style={{ touchAction: 'pan-y' }}
      />
    </div>
  )
}
