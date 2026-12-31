import type { DemoComponent, DemoMetadata } from '@/types/demo'

/**
 * Demo registry. A demo is discovered purely by existing at src/demos/<id>/ with
 * metadata.ts and Demo.tsx — adding one never touches another demo or this file.
 * Metadata is eager (tiny); the demo code itself is a lazy chunk per demo.
 */
const metaModules = import.meta.glob<{ default: DemoMetadata }>('../demos/*/metadata.ts', { eager: true })
const demoModules = import.meta.glob<{ default: DemoComponent }>('../demos/*/Demo.tsx')

function idFromPath(path: string): string {
  return path.split('/').at(-2)!
}

export const demos: DemoMetadata[] = Object.entries(metaModules)
  .map(([path, mod]) => {
    const meta = mod.default
    if (meta.id !== idFromPath(path)) throw new Error(`demo id "${meta.id}" must match its folder (${path})`)
    return meta
  })
  // Unlisted demos are not published: no card and no page (the build also drops their files).
  .filter((meta) => !meta.unlisted)
  .sort((a, b) => a.order - b.order)

const loaders = new Map(Object.entries(demoModules).map(([path, load]) => [idFromPath(path), load]))

export function getDemo(id: string | undefined): DemoMetadata | undefined {
  return demos.find((d) => d.id === id)
}

export function loadDemoComponent(id: string): Promise<{ default: DemoComponent }> {
  const load = loaders.get(id)
  if (!load) return Promise.reject(new Error(`demo "${id}" has no Demo.tsx`))
  return load()
}

/** Samples named in `order` first (in that order), the rest as they come. */
export function orderSamples<T extends { id: string }>(samples: T[], order?: string[]): T[] {
  if (!order?.length) return samples
  const rank = (id: string) => (order.includes(id) ? order.indexOf(id) : order.length)
  return samples.map((s, i) => [s, i] as const).sort((a, b) => rank(a[0].id) - rank(b[0].id) || a[1] - b[1]).map(([s]) => s)
}
