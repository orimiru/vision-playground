import type { Kind } from './types'

export const DEMO_ID = 'change-detection'

/** Design-token colours per kind (see src/styles/index.css). */
export const KIND_COLOR: Record<Kind, string> = {
  added: 'var(--color-positive)',
  removed: 'var(--color-danger)',
  moved: 'var(--color-warn)',
  changed: 'var(--color-accent-soft)',
}

export interface Urls {
  before: string
  after: string
  afterAligned: string
}
