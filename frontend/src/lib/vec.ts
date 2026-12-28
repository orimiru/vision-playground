/** Small numeric helpers shared by demos. Vectors are rows of a flat Float32Array. */

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!
  return s
}

export function norm(a: ArrayLike<number>): number {
  return Math.sqrt(dot(a, a))
}

/** Cosine similarity; 0 when either vector is all zeros. */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const d = norm(a) * norm(b)
  return d === 0 ? 0 : dot(a, b) / d
}

export function l2normalize(a: Float32Array): Float32Array {
  const n = norm(a)
  const out = new Float32Array(a.length)
  if (n > 0) for (let i = 0; i < a.length; i++) out[i] = a[i]! / n
  return out
}

/** Row i of a row-major [rows, dim] matrix, as a view (no copy). */
export function row(m: Float32Array, dim: number, i: number): Float32Array {
  return m.subarray(i * dim, (i + 1) * dim)
}

export function mean(rows: Float32Array[], dim: number): Float32Array {
  const out = new Float32Array(dim)
  for (const r of rows) for (let i = 0; i < dim; i++) out[i]! += r[i]!
  if (rows.length) for (let i = 0; i < dim; i++) out[i]! /= rows.length
  return out
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v))
}
