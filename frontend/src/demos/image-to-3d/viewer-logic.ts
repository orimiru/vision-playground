/** Pure logic of the 3D viewer (no three.js import, unit-tested). */

export type Vec3 = [number, number, number]

export const VIEW_MODES = ['textured', 'clay', 'wireframe', 'normals', 'points'] as const
export type ViewMode = (typeof VIEW_MODES)[number]

export interface ViewModeConfig {
  /** Which scene object is visible. */
  object: 'mesh' | 'points'
  /** Material used on the mesh (ignored for points). */
  material: 'textured' | 'clay' | 'wire' | 'normal'
  /** Whether scene lights change the picture (drives the light slider's enabled state). */
  lit: boolean
}

const MODE_CONFIG: Record<ViewMode, ViewModeConfig> = {
  textured: { object: 'mesh', material: 'textured', lit: true },
  clay: { object: 'mesh', material: 'clay', lit: true },
  wireframe: { object: 'mesh', material: 'wire', lit: false },
  normals: { object: 'mesh', material: 'normal', lit: false },
  points: { object: 'points', material: 'textured', lit: false },
}

export function viewModeConfig(mode: ViewMode): ViewModeConfig {
  return MODE_CONFIG[mode]
}

export function isViewMode(v: string): v is ViewMode {
  return (VIEW_MODES as readonly string[]).includes(v)
}

/**
 * Distance at which a sphere of `radius` fits a perspective camera in both directions.
 * `fovDeg` is the vertical field of view; `aspect` = width / height; `margin` > 1 adds air.
 */
export function frameDistance(radius: number, fovDeg: number, aspect: number, margin = 1.15): number {
  const v = (fovDeg * Math.PI) / 360
  const h = Math.atan(Math.tan(v) * Math.max(aspect, 1e-6))
  return (radius * margin) / Math.sin(Math.min(v, h))
}

/** Radius of the sphere around `center` that contains the box [min, max]. */
export function boundingRadius(min: Vec3, max: Vec3): { center: Vec3; radius: number } {
  const center: Vec3 = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2]
  const radius = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2
  return { center, radius }
}

/**
 * Camera position on an orbit around `center` (y up). Azimuth 0 = on +z looking at the
 * centre, positive towards +x; elevation positive = above. Same convention as the pipeline.
 */
export function orbitPosition(center: Vec3, distance: number, azimuthDeg: number, elevationDeg: number): Vec3 {
  const a = (azimuthDeg * Math.PI) / 180
  const e = (Math.max(-89, Math.min(89, elevationDeg)) * Math.PI) / 180
  return [center[0] + distance * Math.cos(e) * Math.sin(a), center[1] + distance * Math.sin(e), center[2] + distance * Math.cos(e) * Math.cos(a)]
}

/** Unit direction *towards* a light at the given azimuth, 45° above the horizon. */
export function lightDirection(azimuthDeg: number, elevationDeg = 45): Vec3 {
  return orbitPosition([0, 0, 0], 1, azimuthDeg, elevationDeg)
}

/** int16 quantised points → float positions (value / 32767 * halfExtent). */
export function decodePoints(q: Int16Array, halfExtent: number): Float32Array {
  const out = new Float32Array(q.length)
  const k = halfExtent / 32767
  for (let i = 0; i < q.length; i++) out[i] = q[i]! * k
  return out
}

/** 519280 → "519,280" (ja/en both group by thousands). */
export function formatCount(n: number, lang: string): string {
  return new Intl.NumberFormat(lang.startsWith('ja') ? 'ja-JP' : 'en-US').format(n)
}

/** How much smaller the published mesh is: 519280 → 26000 gives 95 (%). */
export function reductionPercent(before: number, after: number): number {
  if (before <= 0) return 0
  return Math.round((1 - after / before) * 100)
}

/** Fraction of RGBA pixels something was drawn on, for a buffer cleared to alpha 0. */
export function paintedFraction(rgba: Uint8Array): number {
  const n = rgba.length / 4
  if (n === 0) return 0
  let painted = 0
  for (let i = 0; i < n; i++) if (rgba[4 * i + 3]! > 0) painted++
  return painted / n
}
