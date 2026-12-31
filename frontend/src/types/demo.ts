import type { ComponentType } from 'react'
import type { Manifest } from '@/lib/manifest'

/** How results are produced. Shown verbatim to visitors — never misreport it. */
export type InferenceMode = 'precomputed' | 'simulation' | 'interactive' | 'on-device'

export type DemoStatus = 'ready' | 'beta' | 'planned'

export interface DemoMetadata {
  id: string
  /** Sort order on the Playground. */
  order: number
  category: 'detection' | 'geometry' | 'document' | 'video' | 'generative' | 'human'
  tags: string[]
  technologies: string[]
  inferenceModes: InferenceMode[]
  /** Path relative to public/, e.g. "demos/count-anything/thumb.webp". */
  thumbnail?: string
  /** Display order of samples, clearest result first; unlisted samples follow in index order. The first one is the default. */
  sampleOrder?: string[]
  /** True when public/demos/<id>/samples.json exists (pipeline-generated). */
  hasSamples: boolean
  status: DemoStatus
  /** True keeps the demo out of the published site: no card, no page, and its files under public/demos/<id>/ are left out of the build. The code and pipeline stay in the repo. */
  unlisted?: boolean
  supportedDevices: Array<'mobile' | 'desktop'>
  version: string
}

export interface SampleEntry {
  id: string
  title: { ja: string; en: string }
  thumbnail?: string
}

export interface DemoProps {
  /** Validated manifest of the selected sample; undefined for demos without samples. */
  manifest?: Manifest
  /** Base URL (with trailing slash) for resolving manifest asset paths. */
  assetBase: string
}

export type DemoComponent = ComponentType<DemoProps>
