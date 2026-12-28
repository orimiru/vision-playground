import { useTranslation } from 'react-i18next'
import { hasContact, site, type SiteConfig } from '@/config/site'

const INTENTS = ['own', 'image', 'feature', 'talk'] as const

function intentHref(c: SiteConfig['contact'], subject: string): string | undefined {
  if (c.formUrl) return c.formUrl
  if (c.email) return `mailto:${c.email}?subject=${encodeURIComponent(subject)}`
  return undefined
}

/** Lead-generation CTA placed under every demo. Renders no fake channels. */
export function ContactSection({ demoTitle, contact = site.contact }: { demoTitle?: string; contact?: SiteConfig['contact'] }) {
  const { t } = useTranslation()
  const available = hasContact(contact)
  return (
    <section aria-labelledby="cta-title" className="card p-6 sm:p-8">
      <h2 id="cta-title" className="text-xl font-semibold">
        {t('cta.title')}
      </h2>
      {available ? (
        <div className="mt-5 grid gap-2 sm:grid-cols-2">
          {INTENTS.map((k) => {
            const label = t(`cta.${k}`)
            const href = intentHref(contact, `[Orimiru${demoTitle ? ` / ${demoTitle}` : ''}] ${label}`)
            return (
              <a key={k} href={href} className={`btn justify-start ${k === 'talk' ? 'btn-primary' : ''}`} target={contact.formUrl ? '_blank' : undefined} rel="noreferrer">
                {label}
              </a>
            )
          })}
        </div>
      ) : (
        <>
          <ul className="mt-4 grid gap-1.5 text-sm text-muted sm:grid-cols-2">
            {INTENTS.map((k) => (
              <li key={k} className="flex items-center gap-2">
                <span className="h-1 w-1 rounded-full bg-accent" />
                {t(`cta.${k}`)}
              </li>
            ))}
          </ul>
          <p className="mt-5 text-sm text-faint" data-testid="no-contact">
            {t('cta.noContact')}
          </p>
        </>
      )}
    </section>
  )
}
