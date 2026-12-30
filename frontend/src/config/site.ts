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
  /** The developer, shown on About. Name and personal site only — never the employer. */
  author?: { name: string; nameJa?: string; url?: string }
  /** Public repository URL, shown only once the repo is actually public. */
  repositoryUrl?: string
}

export const site: SiteConfig = {
  name: 'Orimiru',
  author: { name: 'Kento Kawai', nameJa: '河合 健斗', url: 'https://kenty-k.github.io/' },
  contact: {
    email: 'kento.kawai.work@gmail.com',
    linkedin: 'https://www.linkedin.com/in/kento-kawai-80744936a/',
    github: 'https://github.com/kenty-k',
  },
}

export function hasContact(c: SiteConfig['contact'] = site.contact): boolean {
  return Object.values(c).some(Boolean)
}
