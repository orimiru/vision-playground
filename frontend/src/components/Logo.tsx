import markUrl from '@/assets/logo-mark.png'

const mask = `url(${markUrl}) center / contain no-repeat`

/** Orimiru mark: a ring bound where its ends meet. Drawn as a mask, so it takes the text colour. */
export function LogoMark({ size = 26 }: { size?: number }) {
  return <span aria-hidden="true" className="inline-block shrink-0 bg-current" style={{ width: size, height: size, mask, WebkitMask: mask }} />
}

export function Logo() {
  return (
    <span className="inline-flex items-center gap-2.5">
      <LogoMark />
      <span className="text-[1.05rem] font-semibold tracking-tight">Orimiru</span>
    </span>
  )
}
