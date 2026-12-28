/**
 * Site-wide settings. Contact channels are opt-in: leave a field undefined and the
 * UI hides it. Never put placeholder or guessed addresses here.
 */
export interface SiteConfig {
  name: string
  contact: {
    email?: string
    formUrl?: string
    github?: string
    x?: string
    linkedin?: string
  }
  /** Public repository URL, shown only once the repo is actually public. */
  repositoryUrl?: string
}

export const site: SiteConfig = {
  name: 'Orimiru',
  contact: {},
}

export function hasContact(c: SiteConfig['contact'] = site.contact): boolean {
  return Object.values(c).some(Boolean)
}
