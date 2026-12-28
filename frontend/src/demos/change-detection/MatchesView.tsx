import { useEffect, useState } from 'react'
import { Stat } from '@/components/Controls'
import { useDemoText } from '@/hooks/useDemoText'
import { DEMO_ID, type Urls } from './constants'
import { ToggleButton } from './parts'
import type { SampleData } from './types'

type Pair = [number, number, number, number, number]

function useWide(): boolean {
  const query = '(min-width: 768px)'
  const [wide, setWide] = useState(() => typeof window !== 'undefined' && window.matchMedia(query).matches)
  useEffect(() => {
    const mq = window.matchMedia(query)
    const on = () => setWide(mq.matches)
    mq.addEventListener('change', on)
    return () => mq.removeEventListener('change', on)
  }, [])
  return wide
}

/** The matched feature points that the alignment was computed from, drawn between the two original photos. */
export function MatchesView({ urls, data, pairs }: { urls: Urls; data: SampleData; pairs: Pair[] }) {
  const ui = useDemoText(DEMO_ID)
  const wide = useWide()
  const [outliers, setOutliers] = useState(true)
  const [w, h] = data.imageSize
  const gap = Math.round(w * 0.02)
  const dx = wide ? w + gap : 0
  const dy = wide ? 0 : h + gap
  const reg = data.registration
  const sw = Math.max(1, w / (wide ? 400 : 300))
  const outline = data.afterOutlineInBefore.map((p) => p.join(',')).join(' ')
  return (
    <div className="flex flex-col gap-3">
      <div className="stage">
        <svg viewBox={`0 0 ${w + dx} ${h + dy}`} className="block w-full" role="img" aria-label={ui('matchesLabel')} data-testid="matches-svg">
          <image href={urls.before} x={0} y={0} width={w} height={h} />
          <image href={urls.after} x={dx} y={dy} width={w} height={h} />
          <polygon points={outline} fill="none" stroke="var(--color-text)" strokeWidth={sw * 1.5} strokeDasharray={`${sw * 6} ${sw * 4}`} opacity={0.8} />
          {pairs.map(([xa, ya, xb, yb, inlier], i) =>
            inlier || outliers ? (
              <line
                key={i}
                x1={xb}
                y1={yb}
                x2={xa + dx}
                y2={ya + dy}
                stroke={inlier ? 'var(--color-accent)' : 'var(--color-danger)'}
                strokeWidth={sw}
                opacity={inlier ? 0.55 : 0.9}
                data-inlier={inlier}
              />
            ) : null,
          )}
        </svg>
        <span className="pointer-events-none absolute left-2 top-2 rounded-md bg-ink/75 px-2 py-0.5 text-xs">{ui('before')}</span>
        <span className={`pointer-events-none absolute rounded-md bg-ink/75 px-2 py-0.5 text-xs ${wide ? 'right-2 top-2' : 'bottom-2 left-2'}`}>{ui('afterRaw')}</span>
      </div>
      <div className="card flex flex-wrap items-end gap-x-8 gap-y-3 p-4">
        <Stat label={ui('keypoints')} value={`${reg.keypointsBefore} / ${reg.keypointsAfter}`} />
        <Stat label={ui('matched')} value={reg.matches} />
        <Stat label={ui('inliers')} value={<span data-testid="inliers">{reg.inliers}</span>} />
        <Stat label={ui('overlap')} value={Math.round(reg.validFraction * 100)} unit="%" />
        <ToggleButton pressed={outliers} onChange={setOutliers} testId="outlier-toggle">
          {ui('showOutliers')}
        </ToggleButton>
      </div>
      <p className="text-sm text-muted">{ui('matchesHint', { shown: pairs.length })}</p>
    </div>
  )
}
