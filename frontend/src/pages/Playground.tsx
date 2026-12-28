import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { DemoCard } from '@/components/DemoCard'
import { demos } from '@/lib/registry'
import type { DemoMetadata } from '@/types/demo'

export function Playground() {
  const { t } = useTranslation()
  const categories = [...new Set(demos.map((d) => d.category))]
  const [cat, setCat] = useState<DemoMetadata['category'] | 'all'>('all')
  const shown = demos.filter((d) => cat === 'all' || d.category === cat)
  return (
    <div className="page pt-10 sm:pt-16">
      <h1 className="text-4xl font-semibold sm:text-5xl">{t('playground.title')}</h1>
      <p className="mt-3 max-w-2xl text-muted">{t('playground.lead')}</p>
      <div role="radiogroup" aria-label={t('playground.title')} className="-mx-1 mt-6 flex gap-1.5 overflow-x-auto px-1 py-1">
        {(['all', ...categories] as const).map((c) => (
          <button
            key={c}
            type="button"
            role="radio"
            aria-checked={cat === c}
            onClick={() => setCat(c)}
            className="min-h-10 shrink-0 rounded-full border border-line px-4 text-sm text-muted aria-checked:border-text aria-checked:text-text"
          >
            {c === 'all' ? t('playground.all') : t(`category.${c}`)}
          </button>
        ))}
      </div>
      <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {shown.map((d) => (
          <DemoCard key={d.id} demo={d} />
        ))}
      </div>
      {shown.length === 0 && <p className="mt-10 text-muted">{t('playground.empty')}</p>}
    </div>
  )
}
