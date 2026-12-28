import { describe, expect, it } from 'vitest'
import { decodeFloat16, manifestSchema, parseManifest, typedArrayFor } from './manifest'

// Shared with the Python jsonschema tests (tests/test_manifest_schema.py).
const fixtures = import.meta.glob<{ default: unknown }>('../../../schemas/fixtures/*.json', { eager: true })
const entries = Object.entries(fixtures).map(([p, m]) => [p.split('/').at(-1)!, m.default] as const)

describe('manifest schema parity with schemas/manifest.schema.json', () => {
  it('finds the shared fixtures', () => {
    expect(entries.filter(([n]) => n.startsWith('valid-')).length).toBeGreaterThan(0)
    expect(entries.filter(([n]) => n.startsWith('invalid-')).length).toBeGreaterThan(0)
  })
  it.each(entries)('%s', (name, raw) => {
    expect(manifestSchema.safeParse(raw).success).toBe(name.startsWith('valid-'))
  })
  it('throws a readable error', () => {
    expect(() => parseManifest({ schemaVersion: 1 })).toThrow(/demoId/)
  })
})

describe('binary assets', () => {
  const entry = { path: 'f.f32', kind: 'binary' as const, dtype: 'float32' as const, shape: [2, 3] }
  it('views a buffer and checks the declared shape', () => {
    const arr = typedArrayFor(entry, new Float32Array([1, 2, 3, 4, 5, 6]).buffer)
    expect(Array.from(arr)).toEqual([1, 2, 3, 4, 5, 6])
    expect(() => typedArrayFor(entry, new Float32Array(5).buffer)).toThrow(/expected 6/)
  })
  it('decodes float16', () => {
    const h = new Uint16Array([0x3c00, 0xc000, 0x0000, 0x3555, 0x7c00, 0x0001])
    const out = decodeFloat16(h.buffer)
    expect(out[0]).toBe(1)
    expect(out[1]).toBe(-2)
    expect(out[2]).toBe(0)
    expect(out[3]).toBeCloseTo(1 / 3, 3)
    expect(out[4]).toBe(Infinity)
    expect(out[5]).toBeCloseTo(5.96e-8, 9)
  })
})
