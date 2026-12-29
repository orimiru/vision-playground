import i18n from 'i18next'
import { initReactI18next } from 'react-i18next'
import en from './locales/en.json'
import ja from './locales/ja.json'

export const LANGS = ['ja', 'en'] as const
export type Lang = (typeof LANGS)[number]
const STORAGE_KEY = 'orimiru.lang'

// Each demo owns its strings in src/demos/<id>/locales/{ja,en}.json; they are merged
// under "demos.<id>" so cards can show titles without loading demo code.
const demoLocales = import.meta.glob<{ default: Record<string, unknown> }>('../demos/*/locales/*.json', { eager: true })

function demoStrings(lang: Lang): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const [path, mod] of Object.entries(demoLocales)) {
    const parts = path.split('/')
    if (parts.at(-1) === `${lang}.json`) out[parts.at(-3)!] = mod.default
  }
  return out
}

export function detectLang(): Lang {
  try {
    const q = new URLSearchParams(window.location.search).get('lang')
    if (q === 'ja' || q === 'en') return q
    const saved = window.localStorage.getItem(STORAGE_KEY)
    if (saved === 'ja' || saved === 'en') return saved
  } catch {
    /* storage may be unavailable (private mode) */
  }
  return typeof navigator !== 'undefined' && navigator.language?.toLowerCase().startsWith('ja') ? 'ja' : 'en'
}

export function setLang(lang: Lang): void {
  void i18n.changeLanguage(lang)
  document.documentElement.lang = lang
  try {
    window.localStorage.setItem(STORAGE_KEY, lang)
  } catch {
    /* ignore */
  }
}

export function initI18n(lang: Lang = detectLang()) {
  void i18n.use(initReactI18next).init({
    resources: {
      ja: { translation: { ...ja, demos: demoStrings('ja') } },
      en: { translation: { ...en, demos: demoStrings('en') } },
    },
    lng: lang,
    fallbackLng: 'en',
    interpolation: { escapeValue: false },
    returnObjects: true,
    // An empty string is a real translation (English needs no counter word where Japanese
    // says 個 / か所). Without this, i18next treats '' as missing and prints the key.
    returnEmptyString: true,
  })
  if (typeof document !== 'undefined') document.documentElement.lang = lang
  return i18n
}

export default i18n
