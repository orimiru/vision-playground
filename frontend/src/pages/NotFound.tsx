import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'

export function NotFound() {
  const { t } = useTranslation()
  return (
    <div className="page flex min-h-[60dvh] flex-col items-center justify-center gap-4 text-center" data-testid="not-found">
      <p className="eyebrow">404</p>
      <h1 className="text-2xl font-semibold">{t('state.notFoundTitle')}</h1>
      <p className="text-muted">{t('state.notFoundBody')}</p>
      <Link to="/" className="btn btn-primary">
        {t('state.goHome')}
      </Link>
    </div>
  )
}
