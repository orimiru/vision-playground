/**
 * Shared UI of every "try it with your own photo" mode (docs/ONDEVICE.md):
 * the load step (states the download size, real progress, legible failures) and the
 * diagnostics line that a visitor can read back to us from a real phone.
 */
import { useTranslation } from 'react-i18next'
import { megabytes } from '@/lib/ondevice/download'
import type { OnDeviceState } from '@/lib/ondevice/useOnDevice'

/** The step before any photo: explicit tap → download with progress → ready. Renders nothing once ready. */
export function OnDeviceLoader({ state }: { state: OnDeviceState }) {
  const { t } = useTranslation()
  const mb = megabytes(state.bytes)

  if (state.unsupported)
    return (
      <div role="alert" className="flex flex-col gap-1 rounded-xl border border-line px-3 py-3" data-testid="ondevice-unsupported">
        <p className="text-sm font-medium">{t('ondevice.error.unsupported.title')}</p>
        <p className="text-sm text-muted">{t('ondevice.error.unsupported.body')}</p>
      </div>
    )

  if (state.status === 'ready') return null

  if (state.status === 'loading') {
    const p = state.progress
    const init = p?.stage === 'init'
    const ratio = p && p.total > 0 ? p.loaded / p.total : 0
    return (
      <div role="status" className="flex flex-col gap-2" data-testid="ondevice-loading">
        <p className="text-sm text-muted">{init ? t('ondevice.starting') : t('ondevice.downloading', { loaded: megabytes(p?.loaded ?? 0), total: mb })}</p>
        <div
          role="progressbar"
          aria-label={t('ondevice.progressLabel')}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(ratio * 100)}
          className="h-1.5 w-full overflow-hidden rounded-full bg-raised"
          data-testid="ondevice-progress"
        >
          <div className={`h-full rounded-full bg-accent ${init ? 'animate-pulse' : ''}`} style={{ width: `${Math.round(ratio * 100)}%` }} />
        </div>
      </div>
    )
  }

  const kind = state.error?.kind
  return (
    <div className="flex flex-col gap-2">
      {state.status === 'error' && kind && (
        <div role="alert" className="flex flex-col gap-1 rounded-xl border border-line px-3 py-3" data-testid="ondevice-error" data-kind={kind}>
          <p className="text-sm font-medium">{t(`ondevice.error.${kind}.title`)}</p>
          <p className="text-sm text-muted">{t(`ondevice.error.${kind}.body`)}</p>
        </div>
      )}
      <button type="button" className="btn btn-primary w-full sm:w-fit" onClick={state.load} data-testid="ondevice-load">
        {state.status === 'error' ? t('ondevice.retry', { mb }) : state.cached ? t('ondevice.loadCached') : t('ondevice.load', { mb })}
      </button>
      <p className="text-xs leading-relaxed text-faint" data-testid="ondevice-load-note">
        {state.cached ? t('ondevice.loadCachedNote') : t('ondevice.loadNote', { mb })}
      </p>
    </div>
  )
}

const ms = (v: number | null | undefined) => (v === null || v === undefined ? '—' : `${Math.round(v)} ms`)

/** One selectable line: backend, load time, inference time, last error. `extra` adds demo-specific items. */
export function OnDeviceDiagnostics({ state, extra = [] }: { state: OnDeviceState; extra?: string[] }) {
  const { t } = useTranslation()
  const info = state.runtime?.info
  const line = [
    `${t('ondevice.diag.state')}: ${state.status}${state.status === 'loading' && state.progress ? `/${state.progress.stage}` : ''}`,
    `${t('ondevice.diag.backend')}: ${info ? `${info.backend} ×${info.threads} (ort ${info.ortVersion})` : '—'}`,
    `${t('ondevice.diag.load')}: ${info ? `${ms(info.downloadMs)} ${info.fromCache ? 'cache' : 'network'} + ${ms(info.initMs)} init` : '—'}`,
    `${t('ondevice.diag.infer')}: ${ms(state.lastRunMs)}`,
    ...extra,
    `${t('ondevice.diag.lastError')}: ${state.lastError || '—'}`,
  ].join(' · ')
  return (
    <div className="flex flex-col gap-1.5 rounded-xl border border-line px-3 py-2.5">
      <span className="text-xs text-faint">{t('ondevice.diag.title')}</span>
      <p className="select-all break-words font-mono text-[0.7rem] leading-relaxed text-muted" data-testid="ondevice-diag">
        {line}
      </p>
      <p className="text-xs leading-relaxed text-faint">{t('ondevice.diag.hint')}</p>
    </div>
  )
}
