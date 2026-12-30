import markUrl from '@/assets/logo-mark.png'

/**
 * Hero figure — decorative, no caption. Thin, displaced rings (separate observations) drift
 * around the logo's bold ring and settle into it. Still under prefers-reduced-motion.
 */
const SIZE = 400
const MARK = 236
const C = SIZE / 2
const RX = 98
const RY = 102
const SHAPES = [
  { scale: 1.06, rot: -7 },
  { scale: 0.94, rot: 5 },
  { scale: 1.12, rot: -3 },
  { scale: 1, rot: 8 },
  { scale: 0.9, rot: -5 },
  { scale: 1.08, rot: 3 },
]
const GHOSTS = SHAPES.map(({ scale, rot }, k) => {
  const angle = (k / SHAPES.length) * Math.PI * 2 + 0.5
  const dist = 26 + (k % 3) * 15
  return {
    k,
    dx: +(Math.cos(angle) * dist).toFixed(2),
    dy: +(Math.sin(angle) * dist).toFixed(2),
    rx: +(RX * scale).toFixed(2),
    ry: +(RY * scale).toFixed(2),
    rot,
    accent: k % 2 === 1,
  }
})
const mask = `url(${markUrl}) center / contain no-repeat`
const inset = `${((SIZE - MARK) / 2 / SIZE) * 100}%`

export function HeroWeave() {
  return (
    <div className="hero-rings relative mx-auto aspect-square w-full max-w-[22rem]" aria-hidden="true" data-testid="hero-figure">
      <svg viewBox={`0 0 ${SIZE} ${SIZE}`} className="absolute inset-0 h-full w-full overflow-visible" focusable="false">
        {GHOSTS.map((g) => (
          <g key={g.k} className="hero-ghost" style={{ '--dx': `${g.dx}px`, '--dy': `${g.dy}px`, '--k': g.k } as React.CSSProperties}>
            <ellipse
              cx={C + g.dx}
              cy={C + g.dy}
              rx={g.rx}
              ry={g.ry}
              transform={`rotate(${g.rot} ${C + g.dx} ${C + g.dy})`}
              fill="none"
              stroke={g.accent ? 'var(--color-accent)' : 'var(--color-line-strong)'}
              strokeOpacity={g.accent ? 0.6 : 1}
              strokeWidth={1.1}
              vectorEffect="non-scaling-stroke"
            />
          </g>
        ))}
      </svg>
      <span className="absolute bg-text" style={{ inset, mask, WebkitMask: mask }} />
    </div>
  )
}
