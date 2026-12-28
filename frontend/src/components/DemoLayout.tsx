import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import type { Manifest } from '@/lib/manifest'
import type { DemoMetadata } from '@/types/demo'
import { ContactSection } from './ContactSection'
import { InferenceModeBadge, TechnologyBadge } from './InferenceModeBadge'

interface Step {
  title: string
  body: string
}
interface UseCase {
  industry: string
  body: string
}

function asArray<T>(v: unknown): T[] {
  return Array.isArray(v) ? (v as T[]) : []
}

function Fold({ title, children, open = false }: { title: string; children: ReactNode; open?: boolean }) {
  return (
    <details open={open} className="group border-t border-line">
      <summary className="flex min-h-14 cursor-pointer list-none items-center justify-between gap-4 text-base font-medium [&::-webkit-details-marker]:hidden">
        {title}
        <span aria-hidden="true" className="text-faint transition-transform group-open:rotate-45">
          +
        </span>
      </summary>
      <div className="pb-6 text-sm text-muted">{children}</div>
    </details>
  )
}

export function HowItWorks({ steps }: { steps: Step[] }) {
  return (
    <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
      {steps.map((s, i) => (
        <li key={s.title} className="card p-4">
          <p className="eyebrow">{String(i + 1).padStart(2, '0')}</p>
          <p className="mt-1 font-medium text-text">{s.title}</p>
          <p className="mt-1">{s.body}</p>
        </li>
      ))}
    </ol>
  )
}

export function BusinessUseCases({ cases }: { cases: UseCase[] }) {
  return (
    <ul className="grid gap-3 sm:grid-cols-2">
      {cases.map((c) => (
        <li key={c.industry} className="card p-4">
          <p className="text-sm font-medium text-accent-soft">{c.industry}</p>
          <p className="mt-1 text-sm text-muted">{c.body}</p>
        </li>
      ))}
    </ul>
  )
}

function Provenance({ manifest }: { manifest: Manifest }) {
  const { t } = useTranslation()
  const rows: Array<[string, ReactNode]> = [
    [t('demo.dataKind'), t(`demo.dataKinds.${manifest.generation.dataKind}`)],
    [t('demo.source'), `${manifest.source.description} — ${manifest.source.license}`],
    [
      t('demo.models'),
      manifest.models.length ? (
        <ul>
          {manifest.models.map((m) => (
            <li key={m.name + m.role}>
              {m.name} <span className="text-faint">({m.role}; {m.license}; {m.revision.slice(0, 12)})</span>
            </li>
          ))}
        </ul>
      ) : (
        '—'
      ),
    ],
    [t('demo.generated'), manifest.generation.generatedAt.slice(0, 10)],
  ]
  return (
    <dl className="grid gap-x-6 gap-y-2 sm:grid-cols-[10rem_1fr]" data-testid="provenance">
      {rows.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-faint">{k}</dt>
          <dd className="break-words">{v}</dd>
        </div>
      ))}
    </dl>
  )
}

/**
 * Standard demo page frame (order fixed by docs/DEMO_SPEC.md):
 * title → one-liner → interactive demo (+samples) → how to use → how it works →
 * business use → technical details → limitations → contact.
 */
export function DemoLayout({ demo, manifest, children }: { demo: DemoMetadata; manifest?: Manifest; children: ReactNode }) {
  const { t } = useTranslation()
  const k = `demos.${demo.id}`
  const title = t(`${k}.title`)
  const howToUse = asArray<string>(t(`${k}.howToUse`, { defaultValue: [] }))
  const steps = asArray<Step>(t(`${k}.howItWorks`, { defaultValue: [] }))
  const cases = asArray<UseCase>(t(`${k}.useCases`, { defaultValue: [] }))
  const tech = asArray<string>(t(`${k}.tech`, { defaultValue: [] }))
  const limits = asArray<string>(t(`${k}.limits`, { defaultValue: [] }))

  return (
    <article className="page pb-8 pt-6 sm:pt-10">
      <Link to="/playground" className="inline-flex min-h-11 items-center text-sm text-muted hover:text-text">
        ← {t('demo.back')}
      </Link>
      <header className="mt-2">
        <p className="eyebrow">
          Demo {String(demo.order).padStart(2, '0')} · {t(`category.${demo.category}`)}
        </p>
        <h1 className="mt-2 text-3xl font-semibold sm:text-4xl">{title}</h1>
        <p className="mt-2 max-w-2xl text-base text-muted sm:text-lg">{t(`${k}.tagline`)}</p>
        <div className="mt-4 flex flex-wrap gap-x-6 gap-y-3">
          {demo.inferenceModes.map((m) => (
            <div key={m} className="max-w-xs">
              <InferenceModeBadge mode={m} withHint />
            </div>
          ))}
        </div>
      </header>

      <section aria-label={title} className="mt-6">
        {children}
      </section>

      {howToUse.length > 0 && (
        <section className="mt-8">
          <h2 className="text-base font-medium">{t('demo.howToUse')}</h2>
          <ol className="mt-2 list-decimal space-y-1 pl-5 text-sm text-muted">
            {howToUse.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ol>
        </section>
      )}

      {steps.length > 0 && (
        <section className="mt-12">
          <h2 className="mb-4 text-xl font-semibold">{t('demo.howItWorks')}</h2>
          <div className="text-sm text-muted">
            <HowItWorks steps={steps} />
          </div>
        </section>
      )}

      {cases.length > 0 && (
        <section className="mt-12">
          <h2 className="mb-4 text-xl font-semibold">{t('demo.useCases')}</h2>
          <BusinessUseCases cases={cases} />
        </section>
      )}

      <section className="mt-12 border-b border-line">
        <Fold title={t('demo.tech')}>
          <div className="mb-3 flex flex-wrap gap-1.5">
            {demo.technologies.map((x) => (
              <TechnologyBadge key={x}>{x}</TechnologyBadge>
            ))}
          </div>
          <ul className="list-disc space-y-1 pl-5">
            {tech.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ul>
        </Fold>
        {manifest && (
          <Fold title={t('demo.provenance')}>
            <Provenance manifest={manifest} />
          </Fold>
        )}
        {limits.length > 0 && (
          <Fold title={t('demo.limits')} open>
            <ul className="list-disc space-y-1 pl-5">
              {limits.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
          </Fold>
        )}
      </section>

      <div className="mt-12">
        <ContactSection demoTitle={title} />
      </div>
    </article>
  )
}
