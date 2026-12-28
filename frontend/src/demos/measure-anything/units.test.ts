import { describe, expect, it } from 'vitest'
import { formatArea, formatErrorPct, formatLength, formatted } from './units'

describe('unit formatting', () => {
  it('lengths', () => {
    expect(formatted(formatLength(0.0856, 'mm'))).toBe('85.6 mm')
    expect(formatted(formatLength(0.297, 'mm'))).toBe('297 mm')
    expect(formatted(formatLength(0.297, 'cm'))).toBe('29.7 cm')
    expect(formatted(formatLength(0.297, 'm'))).toBe('0.297 m')
    expect(formatted(formatLength(1.23456, 'mm'))).toBe('1,235 mm')
    expect(formatted(formatLength(12.3456, 'cm'))).toBe('1,234.6 cm')
    expect(formatted(formatLength(0, 'cm'))).toBe('0.0 cm')
  })
  it('areas', () => {
    expect(formatted(formatArea(0.06237, 'mm'))).toBe('62,370 mm²')
    expect(formatted(formatArea(0.06237, 'cm'))).toBe('623.7 cm²')
    expect(formatted(formatArea(0.06237, 'm'))).toBe('0.0624 m²')
    expect(formatted(formatArea(0.24, 'cm'))).toBe('2,400 cm²')
    expect(formatted(formatArea(2.5, 'm'))).toBe('2.500 m²')
  })
  it('errors carry an explicit sign', () => {
    expect(formatErrorPct(101, 100)).toBe('+1.00 %')
    expect(formatErrorPct(99.5, 100)).toBe('-0.50 %')
    expect(formatErrorPct(100.001, 100)).toBe('0.00 %')
    expect(formatErrorPct(99.999, 100)).toBe('0.00 %')
  })
})
