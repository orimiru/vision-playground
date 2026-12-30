/** Messages between the page and the demo's image-processing worker (cv.worker.ts). */
import type { Grid, Quad } from './cv'
import type { DetBox } from './ocr'

export type CvRequest = { id: number } & (
  | { op: 'photo'; data: ArrayBuffer; width: number; height: number }
  | { op: 'detectPage' }
  | { op: 'rectify'; quad: Quad; width: number; minHeight: number; maxHeight: number }
  | { op: 'detInput'; longSide: number }
  | { op: 'detBoxes'; prob: Float32Array; nw: number; nh: number }
  | { op: 'recInput'; rect: [number, number, number, number] }
  | { op: 'grid' }
)

export type CvResult =
  | { op: 'photo' }
  | { op: 'detectPage'; quad: Quad }
  | { op: 'rectify'; width: number; height: number; homography: number[]; rgba: ArrayBuffer }
  | { op: 'detInput'; data: Float32Array<ArrayBuffer>; nw: number; nh: number }
  | { op: 'detBoxes'; boxes: DetBox[] }
  | { op: 'recInput'; data: Float32Array<ArrayBuffer>; width: number }
  | { op: 'grid'; grid: Grid }

export type CvResponse = { id: number; ok: true; ms: number; result: CvResult } | { id: number; ok: false; kind: 'noPage' | 'noGrid' | null; error: string }
