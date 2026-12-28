/** Unit conversion and number formatting. All measurements are held in metres / m². */
export type Unit = 'mm' | 'cm' | 'm'
export const UNITS: readonly Unit[] = ['mm', 'cm', 'm']

const PER_METRE: Record<Unit, number> = { mm: 1000, cm: 100, m: 1 }

function group(fixed: string): string {
  const [int, frac] = fixed.split('.') as [string, string | undefined]
  const g = int.replace(/\B(?=(\d{3})+(?!\d))/g, ',')
  return frac === undefined ? g : `${g}.${frac}`
}

function lengthDecimals(unit: Unit, v: number): number {
  if (unit === 'm') return 3
  if (unit === 'cm') return 1
  return Math.abs(v) < 100 ? 1 : 0
}

function areaDecimals(unit: Unit, v: number): number {
  if (unit === 'm') return Math.abs(v) < 1 ? 4 : 3
  if (unit === 'cm') return Math.abs(v) < 1000 ? 1 : 0
  return 0
}

export interface Formatted {
  value: string
  unit: string
}

export function formatLength(metres: number, unit: Unit): Formatted {
  const v = metres * PER_METRE[unit]
  return { value: group(v.toFixed(lengthDecimals(unit, v))), unit }
}

export function formatArea(squareMetres: number, unit: Unit): Formatted {
  const v = squareMetres * PER_METRE[unit] ** 2
  return { value: group(v.toFixed(areaDecimals(unit, v))), unit: `${unit}²` }
}

export function formatted(f: Formatted): string {
  return `${f.value} ${f.unit}`
}

/** Signed percentage error with an explicit sign, e.g. "+0.4 %". */
export function formatErrorPct(measured: number, truth: number): string {
  const e = (100 * (measured - truth)) / truth
  const s = Math.abs(e) < 0.005 ? '0.00' : e.toFixed(2)
  return `${e >= 0.005 ? '+' : ''}${s} %`
}
