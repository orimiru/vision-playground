import { describe, expect, it } from 'vitest'
import { initI18n } from './index'

describe('i18n', () => {
  it('returns an empty translation as empty text, never the key', () => {
    // English has no counter word where Japanese says 個 / か所.
    const en = initI18n('en')
    expect(en.t('demos.count-anything.ui.unit')).toBe('')
    expect(en.t('demos.find-anything.ui.unit')).toBe('')
    const ja = initI18n('ja')
    expect(ja.t('demos.count-anything.ui.unit')).toBe('個')
  })
})
