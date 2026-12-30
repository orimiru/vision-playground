import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { FullscreenButton, ResetButton, Segmented, Stat } from '@/components/Controls'
import { ErrorState } from '@/components/States'
import { useDemoText } from '@/hooks/useDemoText'
import type { DemoProps } from '@/types/demo'
import {
  clampStep,
  defaultValues,
  findVariant,
  formatBytes,
  formatGapPercent,
  formatMass,
  formatParameter,
  formatSize,
  formatVolumeCm3,
  nextStep,
  playStart,
  splitCommand,
} from './logic'
import { sampleDataSchema } from './types'

// three.js is only downloaded when this demo is opened.
const CadViewer = lazy(() => import('./CadViewer'))

const STEP_MS = 1500
type Mode = 'steps' | 'variants'

export default function Demo({ manifest, assetBase }: DemoProps) {
  const ui = useDemoText('cad-agent')
  const lang = ui.lang.startsWith('ja') ? 'ja' : 'en'
  const stage = useRef<HTMLDivElement>(null)
  const parsed = manifest ? sampleDataSchema.safeParse(manifest.data) : null
  const data = parsed?.success ? parsed.data : null
  const stepCount = data?.steps.length ?? 1

  const [mode, setMode] = useState<Mode>('steps')
  const [stepIndex, setStepIndex] = useState(stepCount - 1) // open on the finished part
  const [playing, setPlaying] = useState(false)
  const [values, setValues] = useState<Record<string, number>>(() => (data ? defaultValues(data.parameters) : {}))
  const [autoRotate, setAutoRotate] = useState(false)
  const [requestOpen, setRequestOpen] = useState(false)
  const [resetSignal, setResetSignal] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  // Replay: one step every STEP_MS, stopping on the last one.
  useEffect(() => {
    if (!playing) return
    const timer = window.setTimeout(() => {
      const n = nextStep(stepIndex, stepCount)
      if (n !== null) setStepIndex(n)
      if (n === null || n === stepCount - 1) setPlaying(false)
    }, STEP_MS)
    return () => window.clearTimeout(timer)
  }, [playing, stepIndex, stepCount])

  // The replay also stops when the tab is hidden or the 3D stage is scrolled out of view.
  useEffect(() => {
    if (!playing) return
    const io = new IntersectionObserver((entries) => {
      if (!entries.some((e) => e.isIntersecting)) setPlaying(false)
    })
    if (stage.current) io.observe(stage.current)
    const onHidden = () => {
      if (document.hidden) setPlaying(false)
    }
    document.addEventListener('visibilitychange', onHidden)
    return () => {
      io.disconnect()
      document.removeEventListener('visibilitychange', onHidden)
    }
  }, [playing])

  if (!manifest) return null
  if (!data) return <ErrorState detail={parsed && !parsed.success ? parsed.error.message : 'manifest has no data'} />
  const { steps, parameters, variants, downloads, material, authoring } = data
  const step = steps[clampStep(stepIndex, steps.length)]!
  const variant = findVariant(variants, values)
  const stepFile = manifest.assets[downloads.step.asset]
  const mfFile = manifest.assets[downloads.threeMf.asset]
  const shown = mode === 'steps' ? step : variant
  const meshAsset = shown ? manifest.assets[shown.mesh] : undefined
  if (!variant || !shown || !meshAsset || !stepFile || !mfFile) return <ErrorState detail="manifest lacks a mesh, variant or CAD file" />
  if (error) {
    return (
      <ErrorState
        detail={error}
        onRetry={() => {
          setError(null)
          setAttempt((n) => n + 1)
        }}
      />
    )
  }

  const stepUrls = steps.map((s) => assetBase + (manifest.assets[s.mesh]?.path ?? ''))
  const massG = mode === 'variants' ? variant.massG : (shown.volumeMm3 / 1000) * material.densityGPerCm3
  const materialName = ui(`materials.${material.name}`, { defaultValue: material.name })

  const goTo = (i: number) => {
    setPlaying(false)
    setMode('steps')
    setStepIndex(clampStep(i, steps.length))
  }
  const togglePlay = () => {
    if (playing) return setPlaying(false)
    setMode('steps')
    setStepIndex(playStart(stepIndex, steps.length))
    setPlaying(true)
  }
  const reset = () => {
    setPlaying(false)
    setMode('steps')
    setStepIndex(steps.length - 1)
    setValues(defaultValues(parameters))
    setAutoRotate(false)
    setResetSignal((n) => n + 1)
  }

  return (
    <div className="flex flex-col gap-4">
      <figure className="card flex flex-col gap-2 p-4" data-testid="request">
        <figcaption className="eyebrow">{ui('requestLabel')}</figcaption>
        {/* On a phone the request is folded to three lines so the 3D part stays near the top; tap to unfold. */}
        <button
          type="button"
          className="border-l-2 border-accent pl-3 text-left"
          aria-expanded={requestOpen}
          aria-label={ui(requestOpen ? 'requestFold' : 'requestUnfold')}
          onClick={() => setRequestOpen((v) => !v)}
          data-testid="request-toggle"
        >
          <blockquote className={`text-[15px] leading-relaxed text-text ${requestOpen ? '' : 'line-clamp-3 lg:line-clamp-none'}`}>{data.request[lang]}</blockquote>
          <span className="mt-1 block text-xs text-accent-soft lg:hidden" aria-hidden="true">
            {ui(requestOpen ? 'requestFold' : 'requestUnfold')}
          </span>
        </button>
        <p className="text-xs leading-relaxed text-muted" data-testid="record-note">
          {ui('recordNote')}
        </p>
      </figure>

      <div className="grid items-start gap-3 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex flex-col gap-2 lg:sticky lg:top-20">
          {/* Height-capped so there is always page left to scroll with one finger. */}
          <div
            ref={stage}
            className="stage mx-auto aspect-square max-h-[56dvh] w-full max-w-[56dvh] lg:aspect-[4/3] lg:max-h-[62dvh] lg:max-w-none [&:fullscreen]:aspect-auto [&:fullscreen]:h-screen [&:fullscreen]:max-h-none [&:fullscreen]:w-screen [&:fullscreen]:max-w-none [&:fullscreen]:rounded-none"
            data-testid="viewer-stage"
          >
            <Suspense fallback={<p className="absolute inset-0 flex animate-pulse items-center justify-center text-sm text-faint">{ui('loading3d')}</p>}>
              <CadViewer
                key={attempt}
                url={assetBase + meshAsset.path}
                preload={playing ? stepUrls : []}
                frame={data.frame}
                view={data.view}
                autoRotate={autoRotate}
                resetSignal={resetSignal}
                label={ui('viewerLabel')}
                text={{
                  loading: ui('loading3d'),
                  noWebgl: ui('noWebgl'),
                  contextLost: ui('contextLost'),
                  reload: ui('reload3d'),
                  zoomIn: ui('zoomIn'),
                  zoomOut: ui('zoomOut'),
                  gestureHint: ui('gestureHint'),
                }}
                onError={setError}
              />
            </Suspense>
            <p className="pointer-events-none absolute left-2 top-2 rounded-md bg-ink/80 px-2 py-1 text-xs text-muted backdrop-blur" data-testid="stage-chip">
              {mode === 'steps' ? ui('stepChip', { n: stepIndex + 1, total: steps.length }) : ui('variantChip')}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className="btn btn-primary" onClick={togglePlay} data-playing={playing} data-testid="play">
              {playing ? ui('stop') : ui('play')}
            </button>
            <button type="button" className="btn" aria-pressed={autoRotate} onClick={() => setAutoRotate((v) => !v)} data-testid="autorotate">
              {ui('autoRotate')}
            </button>
            <ResetButton onClick={reset} />
            <FullscreenButton target={stage} />
          </div>
        </div>

        <div className="flex flex-col gap-3">
          <div className="-mx-1 overflow-x-auto px-1">
            <Segmented
              label={ui('modeLabel')}
              value={mode}
              onChange={(m) => {
                setPlaying(false)
                setMode(m)
              }}
              options={[
                { value: 'steps', label: ui('modeSteps') },
                { value: 'variants', label: ui('modeVariants') },
              ]}
            />
          </div>

          {mode === 'steps' ? (
            <div className="card flex flex-col gap-3 p-4" data-testid="steps-panel">
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm text-muted">{ui('stepsTitle')}</span>
                <div className="flex gap-1">
                  <button type="button" className="btn !min-w-11 !px-3" onClick={() => goTo(stepIndex - 1)} disabled={stepIndex === 0} aria-label={ui('prev')} data-testid="prev">
                    ←
                  </button>
                  <button
                    type="button"
                    className="btn !min-w-11 !px-3"
                    onClick={() => goTo(stepIndex + 1)}
                    disabled={stepIndex === steps.length - 1}
                    aria-label={ui('next')}
                    data-testid="next"
                  >
                    →
                  </button>
                </div>
              </div>
              <ol className="flex flex-col" data-testid="step-list">
                {steps.map((s, i) => (
                  <li key={s.mesh}>
                    <button
                      type="button"
                      onClick={() => goTo(i)}
                      aria-current={i === stepIndex ? 'step' : undefined}
                      data-testid={`step-${i + 1}`}
                      className={`flex min-h-11 w-full items-start gap-3 rounded-lg px-2 py-2.5 text-left text-sm leading-snug ${
                        i === stepIndex ? 'bg-raised text-text' : i < stepIndex ? 'text-muted' : 'text-faint'
                      }`}
                    >
                      <span className={`mt-px w-5 shrink-0 text-right font-mono text-xs tabular-nums ${i === stepIndex ? 'text-accent' : ''}`}>{i + 1}</span>
                      <span>{s.label[lang]}</span>
                    </button>
                  </li>
                ))}
              </ol>
              <details className="rounded-lg border border-line px-3 py-1" data-testid="commands">
                <summary className="flex min-h-11 cursor-pointer items-center text-sm text-muted">{ui('commandsTitle', { n: stepIndex + 1, count: step.commands.length })}</summary>
                <ul className="flex flex-col gap-2 pb-3">
                  {step.commands.map((c, i) => {
                    const { name, params } = splitCommand(c)
                    return (
                      <li key={i} className="break-all font-mono text-xs leading-relaxed">
                        <span className="text-accent-soft">{name}</span> <span className="text-faint">{params}</span>
                      </li>
                    )
                  })}
                </ul>
              </details>
            </div>
          ) : (
            <div className="card flex flex-col gap-4 p-4" data-testid="variants-panel">
              {parameters.map((p) => (
                <div key={p.name} className="flex flex-col gap-1.5">
                  <span className="text-sm text-muted">{p.label[lang]}</span>
                  <div className="-mx-1 overflow-x-auto px-1">
                    <Segmented
                      label={p.label[lang]}
                      value={String(values[p.name])}
                      onChange={(v) => setValues((prev) => ({ ...prev, [p.name]: Number(v) }))}
                      options={p.values.map((v) => ({ value: String(v), label: formatParameter(v, p.unit) }))}
                    />
                  </div>
                </div>
              ))}
              <p className="text-xs leading-relaxed text-faint">{ui('variantsNote', { count: variants.length, tool: data.tool.name })}</p>
            </div>
          )}

          <div className="card flex flex-col gap-3 p-4" data-testid="measure">
            <span className="text-sm text-muted">{ui('measureTitle', { tool: data.tool.name })}</span>
            <div className="grid grid-cols-2 gap-x-4 gap-y-3">
              <div className="col-span-2">
                <Stat label={ui('size')} value={<span data-testid="stat-size">{formatSize(shown.sizeMm)}</span>} unit="mm" />
              </div>
              <Stat label={ui('volume')} value={<span data-testid="stat-volume">{formatVolumeCm3(shown.volumeMm3, ui.lang)}</span>} unit="cm³" />
              <Stat label={ui('mass', { material: materialName })} value={<span data-testid="stat-mass">{formatMass(massG, ui.lang)}</span>} unit="g" />
            </div>
            {data.layoutNote && shown.bodies > 1 && (
              <p className="text-xs leading-relaxed text-muted" data-testid="layout-note">
                {data.layoutNote[lang]}
              </p>
            )}
            <p className="text-xs leading-relaxed text-faint" data-testid="check-note">
              {ui('checkNote', { faces: shown.faces, gap: formatGapPercent(shown.check.volumeGap), density: material.densityGPerCm3 })}
            </p>
          </div>
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className="card flex flex-col gap-2 p-4" data-testid="authoring">
          <span className="text-sm text-muted">{ui('authoringTitle')}</span>
          <p className="text-sm leading-relaxed">{ui(authoring.refused > 0 ? 'authoringRunsRefused' : 'authoringRuns', { runs: authoring.runs, refused: authoring.refused })}</p>
          {authoring.corrections.length > 0 ? (
            <ul className="flex list-disc flex-col gap-1.5 pl-5 text-xs leading-relaxed text-muted">
              {authoring.corrections.map((c, i) => (
                <li key={i}>{c[lang]}</li>
              ))}
            </ul>
          ) : (
            <p className="text-xs leading-relaxed text-muted">{ui('authoringNoFix')}</p>
          )}
        </div>

        <div className="card flex flex-col gap-3 p-4" data-testid="downloads">
          <span className="text-sm text-muted">{ui('downloadsTitle')}</span>
          <div className="flex flex-wrap gap-2">
            <a className="btn" href={assetBase + stepFile.path} download data-testid="download-step">
              {ui('downloadStep', { size: formatBytes(stepFile.bytes ?? 0) })}
            </a>
            <a className="btn" href={assetBase + mfFile.path} download data-testid="download-3mf">
              {ui('download3mf', { size: formatBytes(mfFile.bytes ?? 0) })}
            </a>
          </div>
          <p className="text-xs leading-relaxed text-faint">{ui('downloadsNote')}</p>
          <p className="text-xs leading-relaxed text-faint" data-testid="credit">
            {ui('credit', { tool: data.tool.name, version: data.tool.version })}
          </p>
        </div>
      </div>
    </div>
  )
}
