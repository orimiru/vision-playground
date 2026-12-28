import { describe, expect, it } from 'vitest'
import { compositionPlan, interiorPoint, objectAt, pointInPolygon, toggleObject, type HitObject } from './compose'

// a rug lies behind the table; the table stands in front of the sofa; a vase stands on the table; the lamp stands alone
const objects = [
  { id: 'rug', behind: [], carries: [] },
  { id: 'sofa', behind: [], carries: [] },
  { id: 'table', behind: ['sofa', 'rug'], carries: ['vase'] },
  { id: 'lamp', behind: [], carries: [] },
  { id: 'vase', behind: ['table'], carries: [] },
]
const order = ['rug', 'sofa', 'table', 'lamp', 'vase']

describe('toggleObject', () => {
  it('removing a carrier removes what stands on it', () => {
    expect(toggleObject(objects, [], 'table')).toEqual(['table', 'vase'])
    expect(toggleObject(objects, ['vase'], 'table')).toEqual(['vase', 'table'])
    expect(toggleObject(objects, [], 'vase')).toEqual(['vase'])
  })

  it('putting a carried object back also puts its carrier back', () => {
    expect(toggleObject(objects, ['sofa', 'table', 'vase'], 'vase')).toEqual(['sofa'])
    expect(toggleObject(objects, ['sofa', 'table', 'vase'], 'table')).toEqual(['sofa', 'vase'])
  })

  it('ignores unknown ids', () => {
    const removed = ['sofa']
    expect(toggleObject(objects, removed, 'ghost')).toBe(removed)
  })
})

describe('compositionPlan', () => {
  it('nothing removed → original; everything removed → the jointly inpainted image', () => {
    expect(compositionPlan(objects, order, [])).toEqual({ kind: 'original' })
    expect(compositionPlan(objects, order, ['lamp', 'table', 'sofa', 'rug'])).toEqual({ kind: 'all' }) // the vase goes with the table
    expect(compositionPlan(objects, order, ['ghost'])).toEqual({ kind: 'original' })
  })

  it('an object with something still standing behind it uses its solo patch', () => {
    expect(compositionPlan(objects, order, ['table'])).toEqual({ kind: 'patches', steps: [{ id: 'table', variant: 'solo' }] })
    expect(compositionPlan(objects, order, ['table', 'sofa'])).toEqual({
      kind: 'patches',
      steps: [
        { id: 'table', variant: 'solo' }, // the rug is still behind it
        { id: 'sofa', variant: 'joint' },
      ],
    })
  })

  it('an object with nothing behind it uses the joint image even while things in front of it remain', () => {
    expect(compositionPlan(objects, order, ['sofa'])).toEqual({ kind: 'patches', steps: [{ id: 'sofa', variant: 'joint' }] })
    expect(compositionPlan(objects, order, ['lamp'])).toEqual({ kind: 'patches', steps: [{ id: 'lamp', variant: 'joint' }] })
  })

  it('a carried object is covered by its carrier; alone it uses its own solo patch', () => {
    expect(compositionPlan(objects, order, ['vase'])).toEqual({ kind: 'patches', steps: [{ id: 'vase', variant: 'solo' }] })
    expect(compositionPlan(objects, order, ['table', 'sofa', 'rug'])).toEqual({
      kind: 'patches',
      steps: [
        { id: 'rug', variant: 'joint' },
        { id: 'sofa', variant: 'joint' },
        { id: 'table', variant: 'joint' }, // everything behind it is gone; the vase is not drawn separately
      ],
    })
  })
})

const square = (x: number, y: number, s: number) => [x, y, x + s, y, x + s, y + s, x, y + s]

describe('hit-testing', () => {
  it('pointInPolygon handles concave shapes', () => {
    const l = [0, 0, 10, 0, 10, 4, 4, 4, 4, 10, 0, 10] // L shape
    expect(pointInPolygon(2, 8, l)).toBe(true)
    expect(pointInPolygon(8, 2, l)).toBe(true)
    expect(pointInPolygon(8, 8, l)).toBe(false)
    expect(pointInPolygon(-1, 2, l)).toBe(false)
  })

  const objs: HitObject[] = [
    { id: 'rug', area: 10000, box: [0, 0, 100, 100], polys: [square(0, 0, 100)] },
    { id: 'table', area: 400, box: [40, 40, 20, 20], polys: [square(40, 40, 20)] },
    { id: 'lamp', area: 30, box: [150, 0, 10, 60], polys: [[154, 0, 156, 0, 156, 60, 154, 60]] },
  ]

  it('the smallest object under the tap wins', () => {
    expect(objectAt(50, 50, objs)).toBe('table')
    expect(objectAt(10, 10, objs)).toBe('rug')
    expect(objectAt(120, 50, objs)).toBeUndefined()
  })

  it('a near miss on a thin object counts when slop is allowed', () => {
    expect(objectAt(151, 30, objs)).toBeUndefined()
    expect(objectAt(151, 58, objs, 6)).toBe('lamp')
    expect(objectAt(140, 58, objs, 6)).toBeUndefined() // outside the detector box
  })

  it('interiorPoint lies inside the mask even for concave outlines', () => {
    const u = [0, 0, 10, 0, 10, 30, 20, 30, 20, 0, 30, 0, 30, 40, 0, 40] // U shape: centroid region is partly hollow
    const p = interiorPoint([square(100, 100, 2), u])
    expect(pointInPolygon(p.x, p.y, u)).toBe(true)
  })
})
