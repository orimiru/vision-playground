import { lazy, Suspense, useCallback, useEffect, useState, type LazyExoticComponent } from 'react'
import { useTranslation } from 'react-i18next'
import { useParams, useSearchParams } from 'react-router-dom'
import { DemoLayout } from '@/components/DemoLayout'
import { SampleSelector } from '@/components/SampleSelector'
import { ErrorBoundary, ErrorState, LoadingState } from '@/components/States'
import { demoAssetBase } from '@/lib/assets'
import { loadManifest, loadSamplesIndex, type Manifest } from '@/lib/manifest'
import { getDemo, loadDemoComponent, orderSamples } from '@/lib/registry'
import type { DemoComponent, DemoMetadata, SampleEntry } from '@/types/demo'
import { NotFound } from './NotFound'

const lazyCache = new Map<string, LazyExoticComponent<DemoComponent>>()
function lazyDemo(id: string) {
  let c = lazyCache.get(id)
  if (!c) {
    c = lazy(() => loadDemoComponent(id))
    lazyCache.set(id, c)
  }
  return c
}

type Loaded =
  | { state: 'loading' }
  | { state: 'error'; detail: string }
  | { state: 'ready'; samples: SampleEntry[]; sampleId?: string; manifest?: Manifest }

function useSampleData(demo: DemoMetadata, requested: string | null) {
  const [data, setData] = useState<Loaded>({ state: 'loading' })
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!demo.hasSamples || demo.status === 'planned') {
      setData({ state: 'ready', samples: [] })
      return
    }
    const ac = new AbortController()
    setData((d) => (d.state === 'ready' ? d : { state: 'loading' }))
    ;(async () => {
      const samples = orderSamples(await loadSamplesIndex(demoAssetBase(demo.id), ac.signal), demo.sampleOrder)
      // Unknown ?sample= values fall back to the first sample instead of erroring.
      const sampleId = samples.find((s) => s.id === requested)?.id ?? samples[0]?.id
      if (!sampleId) throw new Error('no samples')
      const manifest = await loadManifest(demoAssetBase(demo.id, sampleId), ac.signal)
      if (manifest.demoId !== demo.id || manifest.sampleId !== sampleId) throw new Error('manifest id mismatch')
      setData({ state: 'ready', samples, sampleId, manifest })
    })().catch((e: unknown) => {
      if (ac.signal.aborted) return
      setData({ state: 'error', detail: e instanceof Error ? e.message : String(e) })
    })
    return () => ac.abort()
  }, [demo, requested, attempt])
  return { data, retry: useCallback(() => setAttempt((n) => n + 1), []) }
}

function DemoBody({ demo }: { demo: DemoMetadata }) {
  const { t } = useTranslation()
  const [params, setParams] = useSearchParams()
  const { data, retry } = useSampleData(demo, params.get('sample'))
  const Demo = lazyDemo(demo.id)

  useEffect(() => {
    document.title = `${t(`demos.${demo.id}.title`)} — Orimiru`
  }, [demo.id, t])

  const manifest = data.state === 'ready' ? data.manifest : undefined
  let body
  if (demo.status === 'planned') body = <div className="stage px-6 py-16 text-center text-muted">{t('demo.planned')}</div>
  else if (data.state === 'loading') body = <LoadingState />
  else if (data.state === 'error') body = <ErrorState detail={data.detail} onRetry={retry} />
  else
    body = (
      <div className="flex flex-col gap-3">
        <SampleSelector
          samples={data.samples}
          value={data.sampleId ?? ''}
          onChange={(id) => setParams({ sample: id }, { replace: true, preventScrollReset: true })}
          thumbUrl={(s) => (s.thumbnail ? demoAssetBase(demo.id, s.id) + s.thumbnail : undefined)}
        />
        <ErrorBoundary resetKey={data.sampleId}>
          <Suspense fallback={<LoadingState />}>
            <Demo key={data.sampleId} manifest={data.manifest} assetBase={demoAssetBase(demo.id, data.sampleId)} />
          </Suspense>
        </ErrorBoundary>
      </div>
    )

  return (
    <DemoLayout demo={demo} manifest={manifest}>
      {body}
    </DemoLayout>
  )
}

export function DemoPage() {
  const { demoId } = useParams()
  const demo = getDemo(demoId)
  if (!demo) return <NotFound />
  return <DemoBody key={demo.id} demo={demo} />
}
