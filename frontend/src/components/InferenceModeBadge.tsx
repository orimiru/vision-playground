import { useTranslation } from 'react-i18next'
import type { InferenceMode } from '@/types/demo'

const DOT: Record<InferenceMode, string> = {
  precomputed: 'bg-accent-soft',
  simulation: 'bg-accent-soft',
  interactive: 'bg-accent',
  'on-device': 'bg-positive',
}

/** States plainly how results are produced. Required on every demo. */
export function InferenceModeBadge({ mode, withHint = false }: { mode: InferenceMode; withHint?: boolean }) {
  const { t } = useTranslation()
  return (
    <span className="inline-flex flex-col gap-1" data-testid={`mode-${mode}`}>
      <span className="inline-flex w-fit items-center gap-1.5 rounded-full border border-line-strong px-2.5 py-1 text-[0.72rem] font-medium text-text">
        <span className={`h-1.5 w-1.5 rounded-full ${DOT[mode]}`} />
        {t(`mode.${mode}`)}
      </span>
      {withHint && <span className="text-xs leading-relaxed text-faint">{t(`mode.${mode}Hint`)}</span>}
    </span>
  )
}

export function TechnologyBadge({ children }: { children: string }) {
  return <span className="rounded-md bg-raised px-2 py-0.5 font-mono text-[0.7rem] text-muted">{children}</span>
}
