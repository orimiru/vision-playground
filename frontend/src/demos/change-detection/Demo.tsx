import { useEffect, useState } from 'react'
import { Segmented } from '@/components/Controls'
import { ErrorState, LoadingState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import { fetchJson, loadImage } from '@/lib/assets'
import { ManifestError, type Manifest } from '@/lib/manifest'
import type { DemoProps } from '@/types/demo'
import { CompareView } from './CompareView'
import { DiffView } from './DiffView'
import { GameView } from './GameView'
import { MatchesView } from './MatchesView'
import { DEMO_ID, type Urls } from './constants'
import { matchesSchema, sampleDataSchema, truthSchema, type Method, type SampleData, type Truth } from './types'

type View = 'compare' | 'diff' | 'matches' | 'game'

interface Loaded {
  data: SampleData
  truth: Truth
  pairs: Array<[number, number, number, number, number]>
  maps: Record<Method, Uint8Array>
  urls: Urls
}

function assetUrl(manifest: Manifest, assetBase: string, key: string): string {
  const entry = manifest.assets[key]
  if (!entry) throw new ManifestError(`manifest lacks asset "${key}"`)
  return assetBase + entry.path
}

/** Decode an 8-bit grey PNG into its pixel values (the red channel of each pixel). */
async function loadMap(url: string, width: number, height: number): Promise<Uint8Array> {
  const img = await loadImage(url)
  if (img.naturalWidth !== width || img.naturalHeight !== height) throw new ManifestError(`change map is ${img.naturalWidth}x${img.naturalHeight}, expected ${width}x${height}`)
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('canvas 2d context unavailable')
  ctx.drawImage(img, 0, 0)
  const rgba = ctx.getImageData(0, 0, width, height).data
  const out = new Uint8Array(width * height)
  for (let i = 0; i < out.length; i++) out[i] = rgba[i * 4]!
  canvas.width = canvas.height = 0 // release the backing store (matters on iOS Safari)
  return out
}

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText(DEMO_ID)
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [view, setView] = useState<View>('compare')

  useEffect(() => {
    if (!manifest) return
    let cancelled = false
    const ac = new AbortController()
    ;(async () => {
      const data = sampleDataSchema.parse(manifest.data)
      const [mapW, mapH] = data.mapSize
      const url = (key: string) => assetUrl(manifest, assetBase, key)
      const [truthRaw, matchesRaw, rgb, feature] = await Promise.all([
        fetchJson(url('truth'), ac.signal),
        fetchJson(url('matches'), ac.signal),
        loadMap(url('diffRgb'), mapW, mapH),
        loadMap(url('diffFeature'), mapW, mapH),
      ])
      if (cancelled) return
      setLoaded({
        data,
        truth: truthSchema.parse(truthRaw),
        pairs: matchesSchema.parse(matchesRaw).pairs,
        maps: { rgb, feature },
        urls: { before: url('before'), after: url('after'), afterAligned: url('afterAligned') },
      })
    })().catch((e: unknown) => {
      if (!cancelled) setError(e instanceof Error ? e.message : String(e))
    })
    return () => {
      cancelled = true
      ac.abort()
    }
  }, [manifest, assetBase, attempt])

  if (!manifest) return null
  if (error)
    return (
      <ErrorState
        detail={error}
        onRetry={() => {
          setError(null)
          setAttempt((n) => n + 1)
        }}
      />
    )
  if (!loaded) return <LoadingState />
  const [width, height] = loaded.data.imageSize

  return (
    <div className="flex flex-col gap-3">
      <div className="-mx-1 overflow-x-auto px-1">
        <Segmented
          label={ui('view')}
          value={view}
          onChange={setView}
          options={[
            { value: 'compare', label: ui('viewCompare') },
            { value: 'diff', label: ui('viewDiff') },
            { value: 'matches', label: ui('viewMatches') },
            { value: 'game', label: ui('viewGame') },
          ]}
        />
      </div>
      {view === 'compare' && <CompareView urls={loaded.urls} width={width} height={height} />}
      {view === 'diff' && <DiffView urls={loaded.urls} data={loaded.data} maps={loaded.maps} />}
      {view === 'matches' && <MatchesView urls={loaded.urls} data={loaded.data} pairs={loaded.pairs} />}
      {view === 'game' && <GameView urls={loaded.urls} data={loaded.data} truth={loaded.truth} aiSeconds={manifest.generation.durationSec} />}
    </div>
  )
}
