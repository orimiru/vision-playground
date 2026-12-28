import { useDemoText } from '@/hooks/useDemoText'
import { DEMO_ID, KIND_COLOR } from './constants'
import type { Kind } from './types'

export function KindBadge({ kind }: { kind: Kind }) {
  const ui = useDemoText(DEMO_ID)
  return (
    <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-line-strong px-2 py-0.5 text-xs" data-kind={kind}>
      <span className="h-2 w-2 rounded-full" style={{ background: KIND_COLOR[kind] }} />
      {ui(`kind.${kind}`)}
    </span>
  )
}

export function ToggleButton({ pressed, onChange, children, testId }: { pressed: boolean; onChange: (v: boolean) => void; children: string; testId?: string }) {
  return (
    <button type="button" className="btn" aria-pressed={pressed} onClick={() => onChange(!pressed)} data-testid={testId}>
      {children}
    </button>
  )
}
