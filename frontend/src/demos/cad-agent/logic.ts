/** Pure logic of the CAD agent demo (no React, no three.js; unit-tested). */

export type Vec3 = [number, number, number]

/** The step after `current` while playing; null when the last step is already shown. */
export function nextStep(current: number, count: number): number | null {
  return current + 1 < count ? current + 1 : null
}

/** Where pressing Play starts: from the first step when the replay is at its end. */
export function playStart(current: number, count: number): number {
  return current >= count - 1 ? 0 : current
}

export function clampStep(index: number, count: number): number {
  if (!Number.isFinite(index)) return 0
  return Math.max(0, Math.min(count - 1, Math.round(index)))
}

/** The precomputed variant with exactly these parameter values, if there is one. */
export function findVariant<T extends { values: Record<string, number> }>(variants: readonly T[], values: Record<string, number>): T | undefined {
  const names = Object.keys(values)
  return variants.find((v) => Object.keys(v.values).length === names.length && names.every((n) => v.values[n] === values[n]))
}

export function defaultValues(parameters: ReadonlyArray<{ name: string; default: number }>): Record<string, number> {
  return Object.fromEntries(parameters.map((p) => [p.name, p.default]))
}

/** "90 mm" for a length, "3" for a count. */
export function formatParameter(value: number, unit: string): string {
  return unit ? `${value} ${unit}` : String(value)
}

function numberFormat(lang: string, digits: number): Intl.NumberFormat {
  return new Intl.NumberFormat(lang.startsWith('ja') ? 'ja-JP' : 'en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}

/** [90, 60, 48.4] → "90 × 60 × 48.4" (trailing zeros dropped, at most one decimal). */
export function formatSize(sizeMm: readonly number[]): string {
  return sizeMm.map((v) => String(Math.round(v * 10) / 10)).join(' × ')
}

/** mm³ → cm³ with one decimal: 50592.47 → "50.6". */
export function formatVolumeCm3(volumeMm3: number, lang: string): string {
  return numberFormat(lang, 1).format(volumeMm3 / 1000)
}

/** Grams; one decimal below 100 g, none above. */
export function formatMass(massG: number, lang: string): string {
  return numberFormat(lang, massG < 100 ? 1 : 0).format(massG)
}

/** 0.00012 → "0.012" (percent, three decimals; "<0.001" below that). */
export function formatGapPercent(gap: number): string {
  const pct = gap * 100
  return pct < 0.001 ? '<0.001' : pct.toFixed(3)
}

/** 315981 → "316 KB", 1234567 → "1.2 MB". */
export function formatBytes(bytes: number): string {
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1000))} KB`
}

/** `solid.fillet {"radius":8}` → { name: "solid.fillet", params: '{"radius":8}' }. */
export function splitCommand(text: string): { name: string; params: string } {
  const i = text.indexOf(' ')
  return i < 0 ? { name: text, params: '' } : { name: text.slice(0, i), params: text.slice(i + 1) }
}

/** Radius of the sphere around the centre of the box [min, max] that contains it. */
export function boundingRadius(min: Vec3, max: Vec3): { center: Vec3; radius: number } {
  const center: Vec3 = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2]
  return { center, radius: Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2 }
}

/** Distance at which a sphere of `radius` fits a perspective camera in both directions. */
export function frameDistance(radius: number, fovDeg: number, aspect: number, margin = 1.08): number {
  const v = (fovDeg * Math.PI) / 360
  const h = Math.atan(Math.tan(v) * Math.max(aspect, 1e-6))
  return (radius * margin) / Math.sin(Math.min(v, h))
}

/**
 * Camera position on an orbit around `center` in the GLB frame (y up). Azimuth 0 = on +z
 * (the CAD front, −y, after the pipeline's z-up → y-up turn), positive towards +x.
 */
export function orbitPosition(center: Vec3, distance: number, azimuthDeg: number, elevationDeg: number): Vec3 {
  const a = (azimuthDeg * Math.PI) / 180
  const e = (Math.max(-89, Math.min(89, elevationDeg)) * Math.PI) / 180
  return [center[0] + distance * Math.cos(e) * Math.sin(a), center[1] + distance * Math.sin(e), center[2] + distance * Math.cos(e) * Math.cos(a)]
}

/** Fraction of RGBA pixels something was drawn on, for a buffer cleared to alpha 0. */
export function paintedFraction(rgba: Uint8Array): number {
  const n = rgba.length / 4
  if (n === 0) return 0
  let painted = 0
  for (let i = 0; i < n; i++) if (rgba[4 * i + 3]! > 0) painted++
  return painted / n
}
