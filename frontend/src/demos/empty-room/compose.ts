/**
 * Which precomputed pieces to draw for a selection, and tap hit-testing.
 * Mirrors `composition_plan` in pipelines/empty-room/postprocess.py. Pure; tested in compose.test.ts.
 */

export interface PlanObject {
  id: string
  /** Neighbouring objects standing behind this one. */
  behind: string[]
  /** Everything standing on this object (transitive). */
  carries: string[]
}

/**
 * 'solo'  — draw the object's own patch (inpainted with it, what it carries and the
 *           neighbours in front of it removed; everything behind it still in the photo)
 * 'joint' — draw the all-removed image through the patch's alpha
 */
export type Variant = 'solo' | 'joint'

export type Plan = { kind: 'original' } | { kind: 'all' } | { kind: 'patches'; steps: Array<{ id: string; variant: Variant }> }

/**
 * Removing a piece of furniture also removes what stands on it; putting something back
 * also puts back whatever it stands on. Returns the new removed list (order of removal kept).
 */
export function toggleObject(objects: PlanObject[], removed: string[], id: string): string[] {
  const target = objects.find((o) => o.id === id)
  if (!target) return removed
  if (removed.includes(id)) {
    const carriers = new Set(objects.filter((o) => o.carries.includes(id)).map((o) => o.id))
    return removed.filter((r) => r !== id && !carriers.has(r))
  }
  return [...removed, ...[id, ...target.carries].filter((x) => !removed.includes(x))]
}

/** Close a selection under "carries" (defensive: selections built by toggleObject already are). */
export function withCarried(objects: PlanObject[], removed: Iterable<string>): Set<string> {
  const known = new Map(objects.map((o) => [o.id, o]))
  const sel = new Set<string>()
  for (const id of removed) {
    const o = known.get(id)
    if (!o) continue
    sel.add(id)
    for (const c of o.carries) if (known.has(c)) sel.add(c)
  }
  return sel
}

/**
 * Objects carried by another removed object are skipped — the carrier's patch covers them.
 * Each remaining object uses the jointly inpainted pixels when every neighbour behind it is
 * removed as well (nothing that should stay visible is hidden behind it; neighbours in
 * front keep their own pixels either way); otherwise its solo patch. Solo patches are drawn
 * first, joint ones on top, both in `order`. Unknown ids in `removed` are ignored.
 */
export function compositionPlan(objects: PlanObject[], order: string[], removed: Iterable<string>): Plan {
  const known = new Map(objects.map((o) => [o.id, o]))
  const sel = withCarried(objects, removed)
  if (sel.size === 0) return { kind: 'original' }
  if (sel.size === known.size) return { kind: 'all' }
  const covered = new Set<string>()
  for (const id of sel) for (const c of known.get(id)!.carries) covered.add(c)
  const steps = order
    .filter((id) => sel.has(id) && !covered.has(id))
    .map((id) => ({ id, variant: (known.get(id)!.behind.every((n) => sel.has(n)) ? 'joint' : 'solo') as Variant }))
  return { kind: 'patches', steps: [...steps.filter((s) => s.variant === 'solo'), ...steps.filter((s) => s.variant === 'joint')] }
}

/** Even-odd test against a flat [x0, y0, x1, y1, ...] polygon. */
export function pointInPolygon(x: number, y: number, poly: number[]): boolean {
  let inside = false
  const n = poly.length / 2
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[2 * i]!
    const yi = poly[2 * i + 1]!
    const xj = poly[2 * j]!
    const yj = poly[2 * j + 1]!
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

export interface HitObject {
  id: string
  area: number
  box: [number, number, number, number]
  polys: number[][]
}

function distToBox(x: number, y: number, [bx, by, bw, bh]: [number, number, number, number]): number {
  return Math.hypot(Math.max(bx - x, 0, x - (bx + bw)), Math.max(by - y, 0, y - (by + bh)))
}

/**
 * Object under a tap: inside a mask outline (smallest object wins), otherwise — fingers
 * are imprecise and lamp stands are thin — the smallest object whose detector box is
 * within `slop` pixels. Returns undefined when nothing is near.
 */
export function objectAt(x: number, y: number, objects: HitObject[], slop = 0): string | undefined {
  const bySize = [...objects].sort((a, b) => a.area - b.area)
  const direct = bySize.find((o) => o.polys.some((p) => pointInPolygon(x, y, p)))
  if (direct) return direct.id
  // thin shapes: accept a tap inside the detector box if it is close to the outline's points
  for (const o of bySize) {
    if (distToBox(x, y, o.box) > 0) continue
    for (const p of o.polys) for (let i = 0; i < p.length; i += 2) if (Math.hypot(p[i]! - x, p[i + 1]! - y) <= slop) return o.id
  }
  return undefined
}

/** A point guaranteed to lie inside the object's mask (for labels and tests): scanline through the largest outline. */
export function interiorPoint(polys: number[][]): { x: number; y: number } {
  const poly = [...polys].sort((a, b) => b.length - a.length)[0] ?? []
  let minY = Infinity
  let maxY = -Infinity
  for (let i = 1; i < poly.length; i += 2) {
    minY = Math.min(minY, poly[i]!)
    maxY = Math.max(maxY, poly[i]!)
  }
  let best = { x: poly[0] ?? 0, y: poly[1] ?? 0, w: -1 }
  for (const f of [0.5, 0.35, 0.65, 0.2, 0.8]) {
    const y = minY + (maxY - minY) * f + 0.01
    const xs: number[] = []
    const n = poly.length / 2
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const yi = poly[2 * i + 1]!
      const yj = poly[2 * j + 1]!
      if (yi > y !== yj > y) xs.push(poly[2 * i]! + ((y - yi) / (yj - yi)) * (poly[2 * j]! - poly[2 * i]!))
    }
    xs.sort((a, b) => a - b)
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const w = xs[k + 1]! - xs[k]!
      if (w > best.w) best = { x: (xs[k]! + xs[k + 1]!) / 2, y, w }
    }
  }
  return { x: best.x, y: best.y }
}
