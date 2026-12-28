/** Orimiru mark: three offset observations converge on one sharp pixel. */
export function LogoMark({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <rect x="7" y="7" width="18" height="18" rx="3" stroke="#38bdf8" strokeOpacity=".6" strokeWidth="1.6" transform="rotate(-9 16 16)" />
      <rect x="7" y="7" width="18" height="18" rx="3" stroke="#67e8f9" strokeOpacity=".75" strokeWidth="1.6" transform="rotate(7 16 16)" />
      <rect x="7" y="7" width="18" height="18" rx="3" stroke="#f4f4f2" strokeWidth="1.6" />
      <rect x="12.5" y="12.5" width="7" height="7" rx="1.2" fill="#22d3ee" />
    </svg>
  )
}

export function Logo() {
  return (
    <span className="inline-flex items-center gap-2.5">
      <LogoMark />
      <span className="text-[1.05rem] font-semibold tracking-tight">Orimiru</span>
    </span>
  )
}
