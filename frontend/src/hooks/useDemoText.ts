import { useCallback } from 'react'
import { useTranslation } from 'react-i18next'

/** Translator scoped to a demo's `ui.*` strings: const ui = useDemoText('count-anything'); ui('count') */
export function useDemoText(demoId: string) {
  const { t, i18n } = useTranslation()
  const ui = useCallback((key: string, options: Record<string, unknown> = {}) => t(`demos.${demoId}.ui.${key}`, options) as string, [t, demoId])
  return Object.assign(ui, { lang: i18n.language })
}
