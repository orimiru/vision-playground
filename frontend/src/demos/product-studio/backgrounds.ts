/**
 * Procedural backgrounds: everything is drawn with Canvas 2D primitives from the numbers
 * below, so there is no photo to license or download. All sizes are relative to the canvas,
 * which makes the preview and the full-resolution export look the same.
 */

export const BACKGROUND_IDS = ['studio', 'white', 'tabletop', 'pastel', 'paper', 'dark', 'custom'] as const
export type BackgroundId = (typeof BACKGROUND_IDS)[number]

export const DEFAULT_CUSTOM_COLOR = '#dbe7f0'

/** Swatch shown on each background button (CSS background value). */
export const SWATCH: Record<Exclude<BackgroundId, 'custom'>, string> = {
  studio: 'linear-gradient(#cfd2d6 0%, #eef0f1 60%, #f7f7f7 100%)',
  white: '#ffffff',
  tabletop: 'linear-gradient(#ece6dc 0%, #ece6dc 60%, #b88a5c 60%, #c79a6b 100%)',
  pastel: 'linear-gradient(135deg, #f6dfe4, #dfe6f6)',
  paper: '#efe8da',
  dark: 'linear-gradient(#3a3d44, #17181b)',
}

/** Height of the wall/floor seam as a fraction of the canvas height (backgrounds with a floor). */
export const HORIZON = { studio: 0.62, tabletop: 0.6 } as const

/** Deterministic noise in [0, 1): mulberry32. Same texture on every device and in the export. */
export function seededRandom(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** '#rgb' / '#rrggbb' → [r, g, b] 0–255, or null when not a hex colour. */
export function parseHex(hex: string): [number, number, number] | null {
  const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(hex.trim())
  if (!m) return null
  const h = m[1]!.length === 3 ? [...m[1]!].map((c) => c + c).join('') : m[1]!
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]
}

/** Relative luminance 0–1 (sRGB), used to pick the shadow tint for a custom colour. */
export function luminance(rgb: readonly [number, number, number]): number {
  const lin = (v: number) => {
    const s = v / 255
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4
  }
  return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])
}
