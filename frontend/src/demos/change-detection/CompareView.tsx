import { useState } from 'react'
import { BeforeAfterSlider } from '@/components/BeforeAfterSlider'
import { useDemoText } from '@/hooks/useDemoText'
import { DEMO_ID, type Urls } from './constants'
import { ToggleButton } from './parts'

/** Wipe between the two photos. With alignment off the raw after photo is shown, so the mismatch is obvious. */
export function CompareView({ urls, width, height }: { urls: Urls; width: number; height: number }) {
  const ui = useDemoText(DEMO_ID)
  const [aligned, setAligned] = useState(true)
  return (
    <div className="flex flex-col gap-3">
      <BeforeAfterSlider
        before={<img src={urls.before} alt={ui('before')} draggable={false} />}
        after={<img src={aligned ? urls.afterAligned : urls.after} alt={ui('after')} draggable={false} data-testid="after-image" />}
        aspect={width / height}
        label={ui('sliderLabel')}
        beforeLabel={ui('before')}
        afterLabel={ui('after')}
      />
      <div className="flex flex-wrap items-center gap-3">
        <ToggleButton pressed={aligned} onChange={setAligned} testId="align-toggle">
          {aligned ? ui('alignOn') : ui('alignOff')}
        </ToggleButton>
        <p className="min-w-0 flex-1 basis-56 text-sm text-muted" data-testid="align-hint">
          {aligned ? ui('alignOnHint') : ui('alignOffHint')}
        </p>
      </div>
    </div>
  )
}
