import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, NavLink, useLocation } from 'react-router-dom'
import { LANGS, setLang, type Lang } from '@/i18n'
import { Logo } from './Logo'

const NAV = ['playground', 'projects', 'about', 'contact'] as const

export function LanguageSwitch() {
  const { i18n, t } = useTranslation()
  return (
    <div role="group" aria-label={t('nav.language')} className="flex rounded-lg border border-line p-0.5 text-xs font-medium">
      {LANGS.map((l: Lang) => (
        <button
          key={l}
          type="button"
          aria-pressed={i18n.language === l}
          onClick={() => setLang(l)}
          className="min-h-9 min-w-10 rounded-md px-2 uppercase text-muted aria-pressed:bg-raised aria-pressed:text-text"
        >
          {l}
        </button>
      ))}
    </div>
  )
}

export function Header() {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  const { pathname } = useLocation()
  useEffect(() => setOpen(false), [pathname])

  const link = ({ isActive }: { isActive: boolean }) =>
    `flex min-h-11 items-center rounded-md px-3 text-sm ${isActive ? 'text-text' : 'text-muted hover:text-text'}`

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-ink/85 backdrop-blur-md">
      <div className="page flex h-14 items-center justify-between gap-3">
        <Link to="/" aria-label="Orimiru" className="flex min-h-11 items-center">
          <Logo />
        </Link>
        <nav aria-label="Main" className="hidden items-center md:flex">
          {NAV.map((k) => (
            <NavLink key={k} to={`/${k}`} className={link}>
              {t(`nav.${k}`)}
            </NavLink>
          ))}
        </nav>
        <div className="flex items-center gap-2">
          <LanguageSwitch />
          <button
            type="button"
            className="flex h-11 w-11 items-center justify-center rounded-md md:hidden"
            aria-label={t('nav.menu')}
            aria-expanded={open}
            aria-controls="mobile-nav"
            onClick={() => setOpen((v) => !v)}
          >
            <svg width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
              {open ? <path d="M5 5l10 10M15 5L5 15" /> : <path d="M3 6.5h14M3 13.5h14" />}
            </svg>
          </button>
        </div>
      </div>
      {open && (
        <nav id="mobile-nav" aria-label="Mobile" className="page border-t border-line pb-3 pt-1 md:hidden">
          {NAV.map((k) => (
            <NavLink key={k} to={`/${k}`} className={link}>
              {t(`nav.${k}`)}
            </NavLink>
          ))}
        </nav>
      )}
    </header>
  )
}
