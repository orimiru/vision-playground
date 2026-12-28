import { useTranslation } from 'react-i18next'
import type { Lang } from '@/i18n'
import type { SampleEntry } from '@/types/demo'

export function SampleSelector({
  samples,
  value,
  onChange,
  thumbUrl,
}: {
  samples: SampleEntry[]
  value: string
  onChange: (id: string) => void
  thumbUrl: (s: SampleEntry) => string | undefined
}) {
  const { t, i18n } = useTranslation()
  if (samples.length < 2) return null
  return (
    <div role="radiogroup" aria-label={t('demo.sample')} className="-mx-1 flex gap-2 overflow-x-auto px-1 py-1">
      {samples.map((s) => {
        const thumb = thumbUrl(s)
        const selected = s.id === value
        return (
          <button
            key={s.id}
            type="button"
            role="radio"
            aria-checked={selected}
            data-testid={`sample-${s.id}`}
            onClick={() => onChange(s.id)}
            className={`flex min-h-11 shrink-0 items-center gap-2 rounded-xl border p-1 pr-3 text-sm transition-colors ${
              selected ? 'border-accent text-text' : 'border-line text-muted hover:border-line-strong'
            }`}
          >
            {thumb && <img src={thumb} alt="" loading="lazy" className="h-9 w-12 rounded-lg object-cover" />}
            <span className={thumb ? '' : 'pl-2'}>{s.title[i18n.language as Lang] ?? s.title.en}</span>
          </button>
        )
      })}
    </div>
  )
}
