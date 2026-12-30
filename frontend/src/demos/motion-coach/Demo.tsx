import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ErrorState } from '@/components/States'
import type { DemoProps } from '@/types/demo'
import LiveCamera from './LiveCamera'
import SampleAnalysis from './SampleAnalysis'
import { sampleDataSchema } from './types'

type Mode = 'sample' | 'camera'

const UI = 'demos.motion-coach.ui'

/**
 * Two clearly separated modes:
 *  - sample (default): precomputed keypoints replayed over the clip + analysis computed in
 *    the browser. Works at once, needs no model and no camera.
 *  - camera (optional): a pose model running in the visitor's browser on their own camera.
 */
export default function Demo({ manifest, assetBase }: DemoProps) {
  const { t } = useTranslation()
  const parsed = sampleDataSchema.safeParse(manifest?.data)
  const hasSample = !!manifest && parsed.success
  const [mode, setMode] = useState<Mode>('sample')

  const options: Array<{ value: Mode; label: string; badge: string }> = [
    { value: 'sample', label: t(`${UI}.mode.sample`), badge: t(`${UI}.mode.sampleBadge`) },
    { value: 'camera', label: t(`${UI}.mode.camera`), badge: t(`${UI}.mode.cameraBadge`) },
  ]

  return (
    <div className="flex flex-col gap-4" data-testid="mc-root" data-mode={mode}>
      <div role="radiogroup" aria-label={t(`${UI}.mode.label`)} className="grid grid-cols-2 gap-1 rounded-xl border border-line-strong p-1">
        {options.map((o) => (
          <button
            key={o.value}
            type="button"
            role="radio"
            aria-checked={o.value === mode}
            data-testid={`mc-mode-${o.value}`}
            onClick={() => setMode(o.value)}
            className="flex min-h-14 flex-col items-center justify-center gap-0.5 rounded-lg px-2 py-1.5 text-sm text-muted aria-checked:bg-raised aria-checked:text-text"
          >
            <span className="font-medium">{o.label}</span>
            <span className="text-[0.68rem] leading-tight text-faint">{o.badge}</span>
          </button>
        ))}
      </div>

      {mode === 'sample' &&
        (hasSample ? <SampleAnalysis manifest={manifest} assetBase={assetBase} data={parsed.data} /> : <ErrorState detail={parsed.success ? 'no sample' : parsed.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`).join('; ')} />)}
      {/* Unmounting LiveCamera is what stops the camera when the visitor switches back. */}
      {mode === 'camera' && <LiveCamera onBackToSample={() => setMode('sample')} />}
    </div>
  )
}
