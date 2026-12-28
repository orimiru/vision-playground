/** Undo/redo history over the set of removed object ids. Pure; tested in history.test.ts. */

export interface History {
  past: string[][]
  /** Ids currently removed, in the order they were removed. */
  present: string[]
  future: string[][]
}

export type HistoryAction =
  /** Replace the removed set (the caller resolves what a tap adds or puts back). */
  | { type: 'set'; removed: string[] }
  | { type: 'removeAll'; ids: string[] }
  | { type: 'restoreAll' }
  | { type: 'undo' }
  | { type: 'redo' }
  | { type: 'reset' }

export const EMPTY_HISTORY: History = { past: [], present: [], future: [] }

const MAX_STEPS = 100

function sameSet(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((x) => b.includes(x))
}

function commit(h: History, next: string[]): History {
  if (sameSet(h.present, next)) return h // no-op edits do not create history entries
  return { past: [...h.past, h.present].slice(-MAX_STEPS), present: next, future: [] }
}

export function historyReducer(h: History, action: HistoryAction): History {
  switch (action.type) {
    case 'set':
      return commit(h, action.removed)
    case 'removeAll':
      return commit(h, [...h.present, ...action.ids.filter((id) => !h.present.includes(id))])
    case 'restoreAll':
      return commit(h, [])
    case 'undo': {
      const prev = h.past[h.past.length - 1]
      return prev ? { past: h.past.slice(0, -1), present: prev, future: [h.present, ...h.future] } : h
    }
    case 'redo': {
      const next = h.future[0]
      return next ? { past: [...h.past, h.present], present: next, future: h.future.slice(1) } : h
    }
    case 'reset':
      return EMPTY_HISTORY
  }
}

export const canUndo = (h: History) => h.past.length > 0
export const canRedo = (h: History) => h.future.length > 0
