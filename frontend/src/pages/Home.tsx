import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { DemoCard } from '@/components/DemoCard'
import { HeroWeave } from '@/components/HeroWeave'
import { demos } from '@/lib/registry'

export function Home() {
  const { t, i18n } = useTranslation()
  const ja = i18n.language === 'ja'
  return (
    <>
      <section className="page grid items-center gap-10 pb-16 pt-12 sm:pt-20 lg:grid-cols-[1.05fr_1fr]">
        <div>
          <h1 className="text-5xl font-semibold tracking-tight sm:text-7xl">Orimiru</h1>
          <p className="mt-5 text-xl text-text sm:text-2xl">{t('brand.tagline')}</p>
          <p className="mt-1 text-base text-muted sm:text-lg" lang="ja">
            {t('brand.taglineJa')}
          </p>
          <p className={`mt-6 max-w-xl text-muted ${ja ? 'text-[0.95rem]' : ''}`}>{t('home.lead')}</p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link to="/playground" className="btn btn-primary !px-6" data-testid="cta-playground">
              {t('home.ctaPlayground')} →
            </Link>
            <Link to="/contact" className="btn !px-6">
              {t('home.ctaContact')}
            </Link>
          </div>
        </div>
        <HeroWeave />
      </section>

      <section className="page" aria-labelledby="featured">
        <div className="flex items-end justify-between gap-4">
          <div>
            <h2 id="featured" className="text-2xl font-semibold sm:text-3xl">
              {t('home.featured')}
            </h2>
            <p className="mt-2 text-muted">{t('home.featuredLead')}</p>
          </div>
          <Link to="/playground" className="hidden min-h-11 shrink-0 items-center text-sm text-accent-soft sm:flex">
            {t('home.seeAll')} →
          </Link>
        </div>
        <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {demos.map((d) => (
            <DemoCard key={d.id} demo={d} />
          ))}
        </div>
      </section>

      <section className="page mt-24">
        <h2 className="text-2xl font-semibold">{t('home.howTitle')}</h2>
        <div className="mt-6 grid gap-4 md:grid-cols-3">
          {[1, 2, 3].map((n) => (
            <div key={n} className="border-t border-line-strong pt-4">
              <p className="eyebrow">{String(n).padStart(2, '0')}</p>
              <h3 className="mt-2 font-medium">{t(`home.how${n}Title`)}</h3>
              <p className="mt-2 text-sm text-muted">{t(`home.how${n}Body`)}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="page mt-24">
        <div className="card p-6 sm:p-10">
          <h2 className="text-2xl font-semibold sm:text-3xl">{t('home.bizTitle')}</h2>
          <p className="mt-4 max-w-2xl text-muted">{t('home.bizBody')}</p>
          <Link to="/contact" className="btn btn-primary mt-6 !px-6">
            {t('home.ctaContact')}
          </Link>
        </div>
      </section>
    </>
  )
}
