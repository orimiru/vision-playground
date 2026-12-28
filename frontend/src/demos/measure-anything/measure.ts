/**
 * Measurement logic on top of geometry.ts: turning a tap into a metric point (or a
 * rejection), evaluating a set of points, and the undo-able measurement state.
 * Everything is held in metres (plane coordinates of Mode A are converted from mm).
 */
import {
  applyHomography,
  backproject,
  distance,
  isPlanarEnough,
  pointInPolygon,
  polygon3dArea,
  polygonArea,
  polylineLength,
  robustDepth,
  type Intrinsics,
  type Vec2,
} from './geometry'
import type { Reference } from './types'

export type Tool = 'distance' | 'path' | 'area'
export const TOOLS: readonly Tool[] = ['distance', 'path', 'area']

/** What a sample offers for measuring. */
export type Scene =
  | { mode: 'planar'; width: number; height: number; homography: ArrayLike<number>; planePolygon: ReadonlyArray<Vec2> }
  | {
      mode: 'rgbd'
      width: number
      height: number
      intrinsics: Intrinsics
      depth: ArrayLike<number>
      unitsPerMetre: number
      windowRadius: number
      minValidFraction: number
    }

export interface MeasuredPoint {
  /** Continuous image coordinates of the tap. */
  image: Vec2
  /** Metres: [X, Y] on the reference plane (planar) or [X, Y, Z] in the camera frame (rgbd). */
  world: readonly number[]
}

export type Rejection = 'outside' | 'off-plane' | 'no-depth'
export type TapResult = { ok: true; point: MeasuredPoint } | { ok: false; reason: Rejection }

/** Resolve an image point to a metric point, or say why it cannot be measured. */
export function resolveTap(scene: Scene, x: number, y: number): TapResult {
  if (!(x >= 0 && y >= 0 && x < scene.width && y < scene.height)) return { ok: false, reason: 'outside' }
  if (scene.mode === 'planar') {
    if (!pointInPolygon([x, y], scene.planePolygon)) return { ok: false, reason: 'off-plane' }
    const mm = applyHomography(scene.homography, x, y)
    if (!mm) return { ok: false, reason: 'off-plane' }
    return { ok: true, point: { image: [x, y], world: [mm[0] / 1000, mm[1] / 1000] } }
  }
  const d = robustDepth(scene.depth, scene.width, scene.height, x, y, scene.windowRadius, scene.minValidFraction)
  if (d === null) return { ok: false, reason: 'no-depth' }
  return { ok: true, point: { image: [x, y], world: backproject(x, y, d / scene.unitsPerMetre, scene.intrinsics) } }
}

export type MeasureResult =
  | { kind: 'length'; metres: number; segments: number }
  | { kind: 'area'; squareMetres: number; perimeter: number }
  /** 3-D polygon whose vertices do not lie on one plane: no sound area exists. */
  | { kind: 'not-planar'; perimeter: number }

export function minPoints(tool: Tool): number {
  return tool === 'area' ? 3 : 2
}

/** Evaluate points with a tool; null while there are too few points. */
export function evaluate(tool: Tool, points: ReadonlyArray<MeasuredPoint>): MeasureResult | null {
  if (points.length < minPoints(tool)) return null
  const w = points.map((p) => p.world)
  if (tool !== 'area') return { kind: 'length', metres: polylineLength(w), segments: w.length - 1 }
  const perimeter = polylineLength([...w, w[0]!])
  if (w[0]!.length === 2) return { kind: 'area', squareMetres: polygonArea(w), perimeter }
  const { area, deviation } = polygon3dArea(w)
  return isPlanarEnough(area, deviation) ? { kind: 'area', squareMetres: area, perimeter } : { kind: 'not-planar', perimeter }
}

/** Cumulative length along the points (for labelling a path), in metres. */
export function cumulativeLengths(points: ReadonlyArray<MeasuredPoint>): number[] {
  const out: number[] = []
  let s = 0
  for (let i = 1; i < points.length; i++) {
    s += distance(points[i - 1]!.world, points[i]!.world)
    out.push(s)
  }
  return out
}

export interface Measurement {
  id: number
  tool: Tool
  points: MeasuredPoint[]
  result: MeasureResult
}

export interface State {
  tool: Tool
  /** Points of the measurement being placed. */
  current: MeasuredPoint[]
  history: Measurement[]
  nextId: number
}

export const initialState: State = { tool: 'distance', current: [], history: [], nextId: 1 }

export type Action =
  | { type: 'tap'; point: MeasuredPoint }
  | { type: 'undo' }
  | { type: 'finish' }
  | { type: 'reset' }
  | { type: 'tool'; tool: Tool }
  | { type: 'remove'; id: number }
  | { type: 'replace-last'; point: MeasuredPoint }
  | { type: 'add'; tool: Tool; points: MeasuredPoint[] }

function commit(state: State, tool: Tool, points: MeasuredPoint[]): State {
  const result = evaluate(tool, points)
  if (!result) return { ...state, current: [] }
  return { ...state, current: [], history: [...state.history, { id: state.nextId, tool, points, result }], nextId: state.nextId + 1 }
}

export function canFinish(state: State): boolean {
  return state.tool !== 'distance' && state.current.length >= minPoints(state.tool)
}

export function canUndo(state: State): boolean {
  return state.current.length > 0 || state.history.length > 0
}

export function reducer(state: State, action: Action): State {
  switch (action.type) {
    case 'tap': {
      const current = [...state.current, action.point]
      // A two-point distance completes itself; paths and areas wait for "finish".
      return state.tool === 'distance' && current.length === 2 ? commit(state, 'distance', current) : { ...state, current }
    }
    case 'undo': {
      if (state.current.length > 0) return { ...state, current: state.current.slice(0, -1) }
      const last = state.history.at(-1)
      if (!last) return state
      // Re-open the last measurement with its final point removed.
      return { ...state, tool: last.tool, history: state.history.slice(0, -1), current: last.points.slice(0, -1) }
    }
    case 'finish':
      return canFinish(state) ? commit(state, state.tool, state.current) : state
    case 'reset':
      return { ...initialState, tool: state.tool }
    case 'tool': {
      if (action.tool === state.tool) return state
      // Keep a finished-enough measurement, drop an incomplete one.
      const kept = canFinish(state) ? commit(state, state.tool, state.current) : { ...state, current: [] }
      return { ...kept, tool: action.tool }
    }
    case 'remove':
      return { ...state, history: state.history.filter((m) => m.id !== action.id) }
    case 'replace-last': {
      if (state.current.length > 0) return { ...state, current: [...state.current.slice(0, -1), action.point] }
      const last = state.history.at(-1)
      if (!last) return state
      const points = [...last.points.slice(0, -1), action.point]
      const result = evaluate(last.tool, points)
      return result ? { ...state, history: [...state.history.slice(0, -1), { ...last, points, result }] } : state
    }
    case 'add':
      return commit({ ...state, current: [] }, action.tool, action.points)
  }
}

/** The most recently placed point (the one the fine-adjust buttons move). */
export function lastPoint(state: State): MeasuredPoint | undefined {
  return state.current.at(-1) ?? state.history.at(-1)?.points.at(-1)
}

/** Value of a result in the reference's units (mm or mm²), or null if not comparable. */
export function valueInReferenceUnits(result: MeasureResult, ref: Reference): number | null {
  if (ref.kind === 'length' && result.kind === 'length') return result.metres * 1000
  if (ref.kind === 'area' && result.kind === 'area') return result.squareMetres * 1e6
  return null
}

function near(a: Vec2, b: readonly [number, number], tol: number): boolean {
  return Math.hypot(a[0] - b[0], a[1] - b[1]) <= tol
}

/**
 * Find the known reference a measurement was (apparently) taken on: same kind, same
 * number of points, every tapped point within `tolPx` of the matching known corner.
 * Lengths match in either direction; polygons from any starting vertex, either winding.
 */
export function matchReference(tool: Tool, points: ReadonlyArray<MeasuredPoint>, references: ReadonlyArray<Reference>, tolPx: number): Reference | undefined {
  const n = points.length
  return references.find((ref) => {
    if ((ref.kind === 'area') !== (tool === 'area') || ref.points.length !== n) return false
    const fits = (order: (i: number) => number) => points.every((p, i) => near(p.image, ref.points[order(i)]!, tolPx))
    if (ref.kind === 'length') return fits((i) => i) || fits((i) => n - 1 - i)
    for (let s = 0; s < n; s++) if (fits((i) => (i + s) % n) || fits((i) => (s - i + n) % n)) return true
    return false
  })
}

/** How close (image px) a tap must be to a known corner to count as "on" it. */
export function referenceTolerancePx(imageWidth: number): number {
  return imageWidth / 40
}
