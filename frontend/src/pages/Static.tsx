import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { ContactSection } from '@/components/ContactSection'
import { site } from '@/config/site'

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="border-t border-line py-8 md:grid md:grid-cols-[14rem_1fr] md:gap-8">
      <h2 className="mb-3 font-medium">{title}</h2>
      <div className="max-w-2xl text-muted">{children}</div>
    </section>
  )
}

export function About() {
  const { t, i18n } = useTranslation()
  const author = site.author
  const policy = t('about.policy') as unknown as string[]
  return (
    <div className="page pt-10 sm:pt-16">
      <h1 className="mb-10 text-4xl font-semibold sm:text-5xl">{t('about.title')}</h1>
      <Section title={t('about.nameTitle')}>{t('about.nameBody')}</Section>
      <Section title={t('about.originTitle')}>{t('about.originBody')}</Section>
      {author && (
        <Section title={t('about.developerTitle')}>
          <p data-testid="developer">
            {i18n.language === 'ja' && author.nameJa ? `${author.nameJa}（${author.name}）` : author.name}
            {author.url && (
              <>
                {' — '}
                <a className="text-accent-soft underline underline-offset-4" href={author.url} target="_blank" rel="noreferrer">
                  {t('about.developerSite')}
                </a>
              </>
            )}
          </p>
        </Section>
      )}
      <Section title={t('about.missionTitle')}>{t('about.missionBody')}</Section>
      <Section title={t('about.policyTitle')}>
        <ul className="list-disc space-y-1 pl-5">
          {policy.map((p) => (
            <li key={p}>{p}</li>
          ))}
        </ul>
      </Section>
    </div>
  )
}

export function Projects() {
  const { t } = useTranslation()
  return (
    <div className="page pt-10 sm:pt-16">
      <h1 className="text-4xl font-semibold sm:text-5xl">{t('projects.title')}</h1>
      <p className="mb-10 mt-3 text-muted">{t('projects.lead')}</p>
      <Section title={t('projects.playgroundTitle')}>
        <p>{t('projects.playgroundBody')}</p>
        <Link to="/playground" className="btn mt-4">
          Playground →
        </Link>
      </Section>
      <Section title={t('projects.nextTitle')}>{t('projects.nextBody')}</Section>
    </div>
  )
}

export function Contact() {
  const { t } = useTranslation()
  const c = site.contact
  const links: Array<[string, string | undefined]> = [
    [t('contact.email'), c.email && `mailto:${c.email}`],
    [t('contact.form'), c.formUrl],
    ['GitHub', c.github],
    ['X', c.x],
    ['LinkedIn', c.linkedin],
    [t('contact.website'), site.author?.url],
  ]
  return (
    <div className="page pt-10 sm:pt-16">
      <h1 className="text-4xl font-semibold sm:text-5xl">{t('contact.title')}</h1>
      <p className="mb-8 mt-3 max-w-2xl text-muted">{t('contact.lead')}</p>
      <ContactSection />
      <ul className="mt-6 flex flex-wrap gap-2">
        {links.map(([label, href]) =>
          href ? (
            <li key={label}>
              <a className="btn" href={href} target={href.startsWith('http') ? '_blank' : undefined} rel="noreferrer">
                {label}
              </a>
            </li>
          ) : null,
        )}
      </ul>
    </div>
  )
}
