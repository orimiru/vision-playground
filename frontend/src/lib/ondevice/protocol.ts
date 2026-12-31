/** Messages between the page and the inference worker (worker.ts). */

export type TensorType = 'float32' | 'int32' | 'int64' | 'uint8' | 'bool'
export type TensorData = Float32Array | Int32Array | BigInt64Array | Uint8Array

/** A tensor as it crosses the worker boundary: plain typed array + shape. */
export interface TensorLike {
  type: TensorType
  data: TensorData
  dims: readonly number[]
}

export interface ModelIO {
  inputs: readonly string[]
  outputs: readonly string[]
}

export type Request =
  /** Compile the runtime from bytes the page already downloaded. */
  | { id: number; op: 'init'; wasm: ArrayBuffer }
  /** Create one session per model. */
  | { id: number; op: 'create'; name: string; model: ArrayBuffer }
  /** Run a model. `outputs` limits which outputs are copied back (default: all). */
  | { id: number; op: 'run'; name: string; feeds: Record<string, TensorLike>; outputs?: readonly string[] }
  | { id: number; op: 'release' }

export type Response =
  | { id: number; ok: true; op: 'init'; ms: number; version: string }
  | { id: number; ok: true; op: 'create'; ms: number; io: ModelIO }
  | { id: number; ok: true; op: 'run'; ms: number; outputs: Record<string, TensorLike> }
  | { id: number; ok: true; op: 'release' }
  | { id: number; ok: false; error: string }
  /** The runtime tried to reach the network; the request was refused inside the worker. */
  | { id: -1; ok: false; refused: string }
