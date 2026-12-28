import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { publicUrl } from '@/lib/assets'
import type { DemoMetadata } from '@/types/demo'
import { InferenceModeBadge } from './InferenceModeBadge'
import { LogoMark } from './Logo'

export function DemoCard({ demo }: { demo: DemoMetadata }) {
  const { t } = useTranslation()
  const planned = demo.status === 'planned'
  return (
    <Link
      to={`/playground/${demo.id}`}
      className="card group flex flex-col overflow-hidden transition-colors hover:border-line-strong"
      data-testid={`demo-card-${demo.id}`}
    >
      <div className="relative aspect-[16/10] overflow-hidden bg-raised">
        {demo.thumbnail ? (
          <img
            src={publicUrl(demo.thumbnail)}
            alt=""
            loading="lazy"
            decoding="async"
            className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.03]"
          />
        ) : (
          <div className="flex h-full items-center justify-center opacity-30">
            <LogoMark size={44} />
          </div>
        )}
        {demo.status !== 'ready' && (
          <span className="absolute right-2 top-2 rounded-full bg-ink/80 px-2 py-0.5 text-[0.7rem] text-muted backdrop-blur">
            {t(`status.${demo.status}`)}
          </span>
        )}
      </div>
      <div className={`flex flex-1 flex-col gap-2 p-4 ${planned ? 'opacity-60' : ''}`}>
        <p className="eyebrow">
          {String(demo.order).padStart(2, '0')} · {t(`category.${demo.category}`)}
        </p>
        <h3 className="text-lg font-semibold">{t(`demos.${demo.id}.title`)}</h3>
        <p className="text-sm text-muted">{t(`demos.${demo.id}.tagline`)}</p>
        <div className="mt-auto flex flex-wrap gap-1.5 pt-2">
          {demo.inferenceModes.map((m) => (
            <InferenceModeBadge key={m} mode={m} />
          ))}
        </div>
      </div>
    </Link>
  )
}
