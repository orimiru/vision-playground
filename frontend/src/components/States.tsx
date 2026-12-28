import { Component, type ErrorInfo, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'

export function LoadingState({ label }: { label?: string }) {
  const { t } = useTranslation()
  return (
    <div role="status" className="stage flex aspect-[4/3] items-center justify-center text-sm text-faint sm:aspect-[16/9]">
      <span className="animate-pulse">{label ?? t('state.loading')}</span>
    </div>
  )
}

export function ErrorState({ detail, onRetry }: { detail?: string; onRetry?: () => void }) {
  const { t } = useTranslation()
  return (
    <div role="alert" className="stage flex flex-col items-center gap-3 px-6 py-12 text-center">
      <p className="font-medium">{t('state.errorTitle')}</p>
      <p className="text-sm text-muted">{t('state.errorBody')}</p>
      {detail && <p className="max-w-full break-all font-mono text-xs text-faint">{detail}</p>}
      {onRetry && (
        <button type="button" className="btn" onClick={onRetry}>
          {t('state.retry')}
        </button>
      )}
    </div>
  )
}

function CrashState({ message, onRetry }: { message: string; onRetry: () => void }) {
  const { t } = useTranslation()
  return (
    <div role="alert" className="stage flex flex-col items-center gap-3 px-6 py-12 text-center">
      <p className="font-medium">{t('state.crashTitle')}</p>
      <p className="max-w-full break-all font-mono text-xs text-faint">{message}</p>
      <button type="button" className="btn" onClick={onRetry}>
        {t('state.retry')}
      </button>
    </div>
  )
}

export class ErrorBoundary extends Component<{ children: ReactNode; resetKey?: string }, { error: Error | null }> {
  state = { error: null as Error | null }
  static getDerivedStateFromError(error: Error) {
    return { error }
  }
  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[orimiru] demo crashed', error, info.componentStack)
  }
  componentDidUpdate(prev: { resetKey?: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null })
  }
  render() {
    if (this.state.error)
      return <CrashState message={this.state.error.message} onRetry={() => this.setState({ error: null })} />
    return this.props.children
  }
}
