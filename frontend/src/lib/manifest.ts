import { z } from 'zod'
import { fetchJson } from './assets'

/**
 * Asset manifest, schema v1. Mirrors schemas/manifest.schema.json, which the Python
 * pipelines validate against. Both sides are tested on schemas/fixtures/*.json, so a
 * drift between the two definitions fails CI.
 */
const localized = z.strictObject({ ja: z.string(), en: z.string() })

const assetEntry = z.strictObject({
  path: z.string().regex(/^[\w./-]+$/).refine((p) => !p.includes('..'), 'no parent traversal'),
  kind: z.enum(['image', 'video', 'json', 'binary', 'model3d']),
  /** For kind=binary: numpy-style dtype, little-endian, C-order (row-major). */
  dtype: z.enum(['float32', 'float16', 'uint8', 'uint16', 'int16', 'int32', 'uint32']).optional(),
  shape: z.array(z.number().int().nonnegative()).optional(),
  description: z.string().optional(),
  bytes: z.number().int().nonnegative().optional(),
})

export const manifestSchema = z.strictObject({
  schemaVersion: z.literal(1),
  demoId: z.string().regex(/^[a-z0-9-]+$/),
  sampleId: z.string().regex(/^[a-z0-9-]+$/),
  title: localized,
  inferenceMode: z.enum(['precomputed', 'interactive', 'on-device']),
  source: z.strictObject({
    origin: z.enum(['synthetic', 'self-captured', 'public-dataset', 'public-image']),
    description: z.string(),
    url: z.string().optional(),
    author: z.string().optional(),
    license: z.string(),
    licenseUrl: z.string().optional(),
  }),
  models: z.array(
    z.strictObject({
      name: z.string(),
      role: z.string(),
      revision: z.string(),
      license: z.string(),
      url: z.string().optional(),
    }),
  ),
  generation: z.strictObject({
    pipeline: z.string(),
    pipelineVersion: z.string(),
    generatedAt: z.string(),
    configHash: z.string(),
    /** What the numbers in this sample are. Placeholder data must say so. */
    dataKind: z.enum(['model-output', 'classical-cv', 'manual-annotation', 'ground-truth', 'sensor-measurement', 'source-media', 'placeholder']),
    device: z.string().optional(),
    peakVramMb: z.number().optional(),
    durationSec: z.number().optional(),
  }),
  conventions: z.strictObject({
    /** Pixel coordinates: origin top-left, x right, y down, pixel centers at +0.5. */
    imageOrigin: z.literal('top-left'),
    imageWidth: z.number().int().positive().optional(),
    imageHeight: z.number().int().positive().optional(),
    /** Free-form, documented per demo: units, matrix order, depth scale, etc. */
    notes: z.record(z.string(), z.string()).optional(),
  }),
  assets: z.record(z.string(), assetEntry),
  license: z.strictObject({ assets: z.string(), notes: z.string().optional() }),
  /** Small demo-specific payload; each demo validates its own shape. */
  data: z.unknown().optional(),
})

export type Manifest = z.infer<typeof manifestSchema>
export type AssetEntry = z.infer<typeof assetEntry>

export const samplesIndexSchema = z.strictObject({
  schemaVersion: z.literal(1),
  demoId: z.string(),
  samples: z.array(z.strictObject({ id: z.string(), title: localized, thumbnail: z.string().optional() })),
})

export class ManifestError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ManifestError'
  }
}

export function parseManifest(raw: unknown): Manifest {
  const r = manifestSchema.safeParse(raw)
  if (!r.success) throw new ManifestError(z.prettifyError(r.error))
  return r.data
}

export async function loadManifest(assetBase: string, signal?: AbortSignal): Promise<Manifest> {
  return parseManifest(await fetchJson(`${assetBase}manifest.json`, signal))
}

export async function loadSamplesIndex(demoBase: string, signal?: AbortSignal) {
  const r = samplesIndexSchema.safeParse(await fetchJson(`${demoBase}samples.json`, signal))
  if (!r.success) throw new ManifestError(z.prettifyError(r.error))
  return r.data.samples
}

const TYPED = {
  float32: Float32Array,
  uint8: Uint8Array,
  uint16: Uint16Array,
  int16: Int16Array,
  int32: Int32Array,
  uint32: Uint32Array,
} as const

/** View a fetched binary asset as a typed array, checking it against the manifest. */
export function typedArrayFor(entry: AssetEntry, buf: ArrayBuffer) {
  if (entry.kind !== 'binary' || !entry.dtype) throw new ManifestError(`asset ${entry.path} is not a typed binary`)
  if (entry.dtype === 'float16') throw new ManifestError('float16 must be decoded with decodeFloat16')
  const Ctor = TYPED[entry.dtype]
  const arr = new Ctor(buf)
  if (entry.shape) {
    const n = entry.shape.reduce((a, b) => a * b, 1)
    if (n !== arr.length) throw new ManifestError(`asset ${entry.path}: expected ${n} elements, got ${arr.length}`)
  }
  return arr
}

/** Decode IEEE 754 half floats (little-endian) to Float32Array. */
export function decodeFloat16(buf: ArrayBuffer): Float32Array {
  const u = new Uint16Array(buf)
  const out = new Float32Array(u.length)
  for (let i = 0; i < u.length; i++) {
    const h = u[i]!
    const s = h & 0x8000 ? -1 : 1
    const e = (h >> 10) & 0x1f
    const f = h & 0x3ff
    out[i] = e === 0 ? s * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024)
  }
  return out
}
