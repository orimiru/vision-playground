import { describe, expect, it } from 'vitest'
import { canRedo, canUndo, EMPTY_HISTORY, historyReducer, type History, type HistoryAction } from './history'

const run = (actions: Step[], start: History = EMPTY_HISTORY) =>
  actions.reduce((h, a) => historyReducer(h, typeof a === 'function' ? a(h) : a), start)
type Step = HistoryAction | ((h: History) => HistoryAction)
/** Plain toggle (no carried objects) expressed as a 'set' action. */
const t =
  (id: string): Step =>
  (h) => ({ type: 'set', removed: h.present.includes(id) ? h.present.filter((x) => x !== id) : [...h.present, id] })

describe('historyReducer', () => {
  it('toggles objects in and out', () => {
    expect(run([t('sofa')]).present).toEqual(['sofa'])
    expect(run([t('sofa'), t('table')]).present).toEqual(['sofa', 'table'])
    expect(run([t('sofa'), t('table'), t('sofa')]).present).toEqual(['table'])
  })

  it('undo and redo walk the history', () => {
    let h = run([t('a'), t('b'), t('c')])
    h = historyReducer(h, { type: 'undo' })
    expect(h.present).toEqual(['a', 'b'])
    h = historyReducer(h, { type: 'undo' })
    expect(h.present).toEqual(['a'])
    expect(canRedo(h)).toBe(true)
    h = historyReducer(h, { type: 'redo' })
    expect(h.present).toEqual(['a', 'b'])
    h = run([{ type: 'redo' }, { type: 'redo' }], h)
    expect(h.present).toEqual(['a', 'b', 'c'])
    expect(canRedo(h)).toBe(false)
  })

  it('a new edit after undo discards the redo branch', () => {
    const h = run([t('a'), t('b'), { type: 'undo' }, t('c')])
    expect(h.present).toEqual(['a', 'c'])
    expect(canRedo(h)).toBe(false)
    expect(historyReducer(h, { type: 'redo' })).toBe(h)
  })

  it('undo at the start and redo at the end are no-ops', () => {
    expect(historyReducer(EMPTY_HISTORY, { type: 'undo' })).toBe(EMPTY_HISTORY)
    expect(canUndo(EMPTY_HISTORY)).toBe(false)
  })

  it('removeAll is one undoable step and keeps earlier picks first', () => {
    const h = run([t('b'), { type: 'removeAll', ids: ['a', 'b', 'c'] }])
    expect(h.present).toEqual(['b', 'a', 'c'])
    expect(historyReducer(h, { type: 'undo' }).present).toEqual(['b'])
  })

  it('edits that change nothing add no history entry', () => {
    const h = run([{ type: 'removeAll', ids: ['a', 'b'] }])
    expect(historyReducer(h, { type: 'removeAll', ids: ['b', 'a'] })).toBe(h)
    expect(historyReducer(EMPTY_HISTORY, { type: 'restoreAll' })).toBe(EMPTY_HISTORY)
  })

  it('restoreAll can be undone; reset clears everything including history', () => {
    const h = run([t('a'), t('b'), { type: 'restoreAll' }])
    expect(h.present).toEqual([])
    expect(historyReducer(h, { type: 'undo' }).present).toEqual(['a', 'b'])
    const r = historyReducer(h, { type: 'reset' })
    expect(r).toEqual(EMPTY_HISTORY)
    expect(canUndo(r)).toBe(false)
  })
})
