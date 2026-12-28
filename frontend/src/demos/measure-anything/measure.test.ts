import { describe, expect, it } from 'vitest'
import {
  canFinish,
  cumulativeLengths,
  evaluate,
  initialState,
  lastPoint,
  matchReference,
  reducer,
  resolveTap,
  valueInReferenceUnits,
  type MeasuredPoint,
  type Scene,
  type State,
} from './measure'
import type { Reference } from './types'

// plane = image px * 2 mm
const planar: Scene = {
  mode: 'planar',
  width: 400,
  height: 300,
  homography: [2, 0, 0, 0, 2, 0, 0, 0, 1],
  planePolygon: [
    [50, 50],
    [350, 50],
    [350, 250],
    [50, 250],
  ],
}

function rgbdScene(): Scene {
  const depth = new Uint16Array(64 * 48).fill(2000)
  for (let r = 0; r < 20; r++) for (let c = 0; c < 20; c++) depth[r * 64 + c] = 0
  depth[10 * 64 + 10] = 2000 // a lone valid pixel inside the hole
  return { mode: 'rgbd', width: 64, height: 48, intrinsics: { fx: 50, fy: 50, cx: 32, cy: 24 }, depth, unitsPerMetre: 1000, windowRadius: 2, minValidFraction: 0.5 }
}

function tap(scene: Scene, x: number, y: number): MeasuredPoint {
  const r = resolveTap(scene, x, y)
  if (!r.ok) throw new Error(r.reason)
  return r.point
}

describe('resolveTap', () => {
  it('planar: maps to metres and rejects points off the plane', () => {
    expect(tap(planar, 100, 100).world).toEqual([0.2, 0.2])
    expect(resolveTap(planar, 10, 10)).toEqual({ ok: false, reason: 'off-plane' })
    expect(resolveTap(planar, 500, 10)).toEqual({ ok: false, reason: 'outside' })
  })
  it('rgbd: back-projects and rejects depth holes', () => {
    const s = rgbdScene()
    expect(tap(s, 42, 24).world).toEqual([0.4, 0, 2])
    expect(resolveTap(s, 5, 5)).toEqual({ ok: false, reason: 'no-depth' })
    expect(resolveTap(s, 10.5, 10.5)).toEqual({ ok: false, reason: 'no-depth' }) // valid pixel, but only 1/25 valid around it
    expect(resolveTap(s, 20.5, 10).ok).toBe(true) // at the rim of the hole: 15/25 valid
    expect(resolveTap(s, -1, 5)).toEqual({ ok: false, reason: 'outside' })
  })
})

describe('evaluate', () => {
  const p = (x: number, y: number) => tap(planar, x, y)
  it('distance, path and area on the plane', () => {
    expect(evaluate('distance', [p(100, 100)])).toBeNull()
    expect(evaluate('distance', [p(100, 100), p(250, 100)])).toEqual({ kind: 'length', metres: 0.3, segments: 1 })
    const path = [p(100, 100), p(250, 100), p(250, 200)]
    expect(evaluate('path', path)).toEqual({ kind: 'length', metres: 0.5, segments: 2 })
    expect(cumulativeLengths(path)).toEqual([0.3, 0.5])
    const area = evaluate('area', [...path, p(100, 200)])
    expect(area).toEqual({ kind: 'area', squareMetres: expect.closeTo(0.06, 12), perimeter: expect.closeTo(1.0, 12) })
    expect(evaluate('area', path.slice(0, 2))).toBeNull()
  })
  it('3-D area only for (nearly) planar polygons', () => {
    const flat = [[0, 0, 2], [1, 0, 2], [1, 1, 3], [0, 1, 3]].map((world) => ({ image: [0, 0] as const, world }))
    expect(evaluate('area', flat)).toMatchObject({ kind: 'area', squareMetres: expect.closeTo(1.41421356, 7) })
    const bent = [[0, 0, 2], [1, 0, 2], [1, 1, 3.5], [0, 1, 3]].map((world) => ({ image: [0, 0] as const, world }))
    expect(evaluate('area', bent)).toMatchObject({ kind: 'not-planar' })
  })
})

describe('measurement state', () => {
  const p = (x: number, y: number) => tap(planar, x, y)
  const run = (actions: Parameters<typeof reducer>[1][], from: State = initialState) => actions.reduce(reducer, from)

  it('two taps complete a distance; the third starts a new one', () => {
    let s = run([{ type: 'tap', point: p(100, 100) }])
    expect(s.current).toHaveLength(1)
    s = run([{ type: 'tap', point: p(250, 100) }], s)
    expect(s.current).toHaveLength(0)
    expect(s.history).toHaveLength(1)
    expect(s.history[0]!.result).toEqual({ kind: 'length', metres: 0.3, segments: 1 })
    s = run([{ type: 'tap', point: p(60, 60) }], s)
    expect(s.current).toHaveLength(1)
    expect(lastPoint(s)!.image).toEqual([60, 60])
  })
  it('undo removes the last point, re-opening the last measurement when needed', () => {
    let s = run([
      { type: 'tap', point: p(100, 100) },
      { type: 'tap', point: p(250, 100) },
    ])
    s = reducer(s, { type: 'undo' })
    expect(s.history).toHaveLength(0)
    expect(s.current.map((q) => q.image)).toEqual([[100, 100]])
    s = reducer(s, { type: 'undo' })
    expect(s.current).toHaveLength(0)
    expect(reducer(s, { type: 'undo' })).toBe(s)
  })
  it('paths and areas need an explicit finish', () => {
    let s = run([
      { type: 'tool', tool: 'area' },
      { type: 'tap', point: p(100, 100) },
      { type: 'tap', point: p(250, 100) },
    ])
    expect(canFinish(s)).toBe(false)
    expect(reducer(s, { type: 'finish' })).toBe(s)
    s = run([{ type: 'tap', point: p(250, 200) }], s)
    expect(canFinish(s)).toBe(true)
    s = reducer(s, { type: 'finish' })
    expect(s.history[0]!.result).toMatchObject({ kind: 'area', squareMetres: expect.closeTo(0.03, 12) })
    // undo re-opens it as an area with two points
    s = reducer(s, { type: 'tool', tool: 'distance' })
    s = reducer(s, { type: 'undo' })
    expect(s.tool).toBe('area')
    expect(s.current).toHaveLength(2)
  })
  it('switching tools keeps a complete measurement and drops an incomplete one', () => {
    const path = run([
      { type: 'tool', tool: 'path' },
      { type: 'tap', point: p(100, 100) },
      { type: 'tap', point: p(250, 100) },
      { type: 'tool', tool: 'distance' },
    ])
    expect(path.history).toHaveLength(1)
    const one = run([
      { type: 'tap', point: p(100, 100) },
      { type: 'tool', tool: 'path' },
    ])
    expect(one.history).toHaveLength(0)
    expect(one.current).toHaveLength(0)
  })
  it('reset, remove, replace-last and add', () => {
    let s = run([
      { type: 'tap', point: p(100, 100) },
      { type: 'tap', point: p(250, 100) },
      { type: 'replace-last', point: p(300, 100) },
    ])
    expect(s.history[0]!.result).toEqual({ kind: 'length', metres: expect.closeTo(0.4, 12), segments: 1 })
    s = reducer(s, { type: 'add', tool: 'path', points: [p(60, 60), p(60, 160)] })
    expect(s.history.map((m) => m.id)).toEqual([1, 2])
    s = reducer(s, { type: 'remove', id: 1 })
    expect(s.history.map((m) => m.id)).toEqual([2])
    s = reducer({ ...s, tool: 'path' }, { type: 'reset' })
    expect(s).toEqual({ ...initialState, tool: 'path' })
  })
})

describe('matching known references', () => {
  const refs: Reference[] = [
    { id: 'edge', kind: 'length', label: { ja: '辺', en: 'Edge' }, points: [[100, 100], [250, 100]], trueValue: 300, measuredValue: 300, errorPct: 0 },
    { id: 'rect', kind: 'area', label: { ja: '面', en: 'Face' }, points: [[100, 100], [250, 100], [250, 200], [100, 200]], trueValue: 60000, measuredValue: 60000, errorPct: 0 },
  ]
  const p = (x: number, y: number) => tap(planar, x, y)
  it('matches lengths in either direction within the tolerance', () => {
    expect(matchReference('distance', [p(103, 98), p(247, 101)], refs, 5)?.id).toBe('edge')
    expect(matchReference('distance', [p(247, 101), p(103, 98)], refs, 5)?.id).toBe('edge')
    expect(matchReference('distance', [p(110, 100), p(250, 100)], refs, 5)).toBeUndefined()
  })
  it('matches polygons from any start vertex and winding', () => {
    const pts = [p(250, 200), p(250, 100), p(100, 100), p(100, 200)]
    expect(matchReference('area', pts, refs, 5)?.id).toBe('rect')
    expect(matchReference('path', pts, refs, 5)).toBeUndefined()
    const r = evaluate('area', pts)!
    expect(valueInReferenceUnits(r, refs[1]!)).toBeCloseTo(60000, 6)
    expect(valueInReferenceUnits(r, refs[0]!)).toBeNull()
  })
})
