import type { Vec2 } from './geometry'

export interface Shape {
  key: string
  points: Vec2[]
  closed: boolean
  /** The measurement being placed (drawn brighter). */
  active: boolean
  /** Matches a known reference (drawn green). */
  verified?: boolean
  label?: string
}

function labelAnchor(s: Shape): Vec2 {
  const n = s.points.length
  if (s.closed && n >= 3) return [s.points.reduce((a, p) => a + p[0], 0) / n, s.points.reduce((a, p) => a + p[1], 0) / n]
  if (n === 2) return [(s.points[0]![0] + s.points[1]![0]) / 2, (s.points[0]![1] + s.points[1]![1]) / 2]
  return s.points[n - 1]!
}

/**
 * SVG layer drawn in the pixel coordinates of the picture underneath (viewBox = picture
 * size), so it can be stacked inside ImageStage and follows zoom and pan.
 */
export function MeasureOverlay({
  width,
  height,
  shapes,
  outline,
  rejected,
  svgRef,
}: {
  width: number
  height: number
  shapes: Shape[]
  /** Region in which taps are accepted (Mode A). */
  outline?: ReadonlyArray<Vec2>
  rejected?: Vec2 | null
  svgRef?: React.Ref<SVGSVGElement>
}) {
  const u = width / 400 // ≈ one CSS pixel on a phone
  return (
    <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} data-testid="measure-overlay" className="pointer-events-none">
      {outline && (
        <polygon
          points={outline.map((p) => p.join(',')).join(' ')}
          fill="none"
          stroke="rgba(255,255,255,0.55)"
          strokeWidth={1.2 * u}
          strokeDasharray={`${5 * u} ${4 * u}`}
          data-testid="plane-outline"
        />
      )}
      {shapes.map((s) => {
        const color = s.verified ? '#4ade80' : s.active ? '#22d3ee' : '#7dd3fc'
        const pts = s.points.map((p) => p.join(',')).join(' ')
        const [lx, ly] = labelAnchor(s)
        return (
          <g key={s.key} opacity={s.active ? 1 : 0.85} data-testid={s.active ? 'shape-active' : 'shape-done'}>
            {s.points.length >= 2 &&
              (s.closed ? (
                <polygon points={pts} fill={color} fillOpacity={0.18} stroke="#08090b" strokeWidth={4 * u} strokeLinejoin="round" />
              ) : (
                <polyline points={pts} fill="none" stroke="#08090b" strokeWidth={4 * u} strokeLinejoin="round" strokeLinecap="round" />
              ))}
            {s.points.length >= 2 &&
              (s.closed ? (
                <polygon points={pts} fill="none" stroke={color} strokeWidth={2 * u} strokeLinejoin="round" />
              ) : (
                <polyline points={pts} fill="none" stroke={color} strokeWidth={2 * u} strokeLinejoin="round" strokeLinecap="round" />
              ))}
            {s.points.map((p, i) => (
              <g key={i} data-testid="measure-point" data-x={p[0].toFixed(2)} data-y={p[1].toFixed(2)}>
                <circle cx={p[0]} cy={p[1]} r={5.5 * u} fill="rgba(8,9,11,0.35)" stroke="#08090b" strokeWidth={3 * u} />
                <circle cx={p[0]} cy={p[1]} r={5.5 * u} fill="none" stroke={color} strokeWidth={1.6 * u} />
                <circle cx={p[0]} cy={p[1]} r={1.1 * u} fill="#ffffff" />
              </g>
            ))}
            {s.label && (
              <text
                x={lx}
                y={ly - 10 * u}
                textAnchor="middle"
                fontSize={12 * u}
                fontWeight={600}
                fontFamily="ui-monospace, Menlo, Consolas, monospace"
                fill="#ffffff"
                stroke="#08090b"
                strokeWidth={3.5 * u}
                paintOrder="stroke"
              >
                {s.label}
              </text>
            )}
          </g>
        )
      })}
      {rejected && (
        <g stroke="#f87171" strokeWidth={2.4 * u} strokeLinecap="round" data-testid="rejected-mark">
          <line x1={rejected[0] - 6 * u} y1={rejected[1] - 6 * u} x2={rejected[0] + 6 * u} y2={rejected[1] + 6 * u} />
          <line x1={rejected[0] - 6 * u} y1={rejected[1] + 6 * u} x2={rejected[0] + 6 * u} y2={rejected[1] - 6 * u} />
        </g>
      )}
    </svg>
  )
}
