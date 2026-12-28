import { useTranslation } from 'react-i18next'
import { Logo } from './Logo'

export function Footer() {
  const { t } = useTranslation()
  return (
    <footer className="mt-24 border-t border-line py-10 text-sm text-faint">
      <div className="page flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="text-text">
          <Logo />
        </div>
        <p>
          {t('footer.note')} {t('footer.builtWith')}
        </p>
      </div>
    </footer>
  )
}
