/**
 * A precomputed pose track: 17 COCO keypoints per video frame, produced offline and
 * published next to the sample clip. Pure functions — no DOM, no fetch.
 *
 * The keypoints are mapped into the 33-slot MediaPipe layout used by the rest of this
 * demo, so the same angle code and the same skeleton drawing serve both the replayed
 * sample and the live camera.
 */
import { angleAt, isVisible, LANDMARK_COUNT, LM, type Landmark } from './angles'

export interface PoseTrack {
  /** int16 [frame, 17, (x, y, score)] */
  data: Int16Array
  frameCount: number
  fps: number
  /** Clip size in pixels. */
  width: number
  height: number
  /** x, y are stored in 1/coordScale px; score in 1/scoreScale. */
  coordScale: number
  scoreScale: number
}

const KEYPOINTS = 17
/** COCO keypoint index → MediaPipe landmark index. */
const COCO_TO_LM = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28] as const

/** A keypoint scored below this is treated as not seen (ViTPose scores, not MediaPipe visibility). */
export const TRACK_MIN_SCORE = 0.3

export function makeTrack(data: Int16Array, meta: Omit<PoseTrack, 'data' | 'frameCount'> & { frameCount?: number }): PoseTrack {
  const frameCount = data.length / (KEYPOINTS * 3)
  if (!Number.isInteger(frameCount) || frameCount < 1) throw new Error(`pose track: ${data.length} values is not a whole number of frames`)
  if (meta.frameCount !== undefined && meta.frameCount !== frameCount) throw new Error(`pose track: expected ${meta.frameCount} frames, got ${frameCount}`)
  if (!(meta.fps > 0) || !(meta.width > 0) || !(meta.height > 0) || !(meta.coordScale > 0) || !(meta.scoreScale > 0)) throw new Error('pose track: invalid metadata')
  return { ...meta, data, frameCount }
}

/** Frame shown at media time `t` seconds (frame i is displayed from i / fps). */
export function frameAt(track: PoseTrack, tSec: number): number {
  if (!Number.isFinite(tSec)) return 0
  return Math.min(track.frameCount - 1, Math.max(0, Math.floor(tSec * track.fps + 0.01)))
}

export interface FramePose {
  /** Normalised image coordinates (0–1), `visibility` = keypoint score. For drawing. */
  image: Landmark[]
  /** Pixel coordinates, z = 0. For angles: a pixel is square, a normalised unit is not. */
  plane: Landmark[]
}

export function poseAt(track: PoseTrack, frame: number): FramePose {
  const image: Landmark[] = Array.from({ length: LANDMARK_COUNT }, () => ({ x: 0, y: 0, z: 0, visibility: 0 }))
  const plane: Landmark[] = Array.from({ length: LANDMARK_COUNT }, () => ({ x: 0, y: 0, z: 0, visibility: 0 }))
  const base = Math.min(track.frameCount - 1, Math.max(0, Math.round(frame))) * KEYPOINTS * 3
  for (let k = 0; k < KEYPOINTS; k++) {
    const x = track.data[base + k * 3]! / track.coordScale
    const y = track.data[base + k * 3 + 1]! / track.coordScale
    const visibility = track.data[base + k * 3 + 2]! / track.scoreScale
    const slot = COCO_TO_LM[k]!
    image[slot] = { x: x / track.width, y: y / track.height, z: 0, visibility }
    plane[slot] = { x, y, z: 0, visibility }
  }
  return { image, plane }
}

/**
 * Forward lean of the trunk in the image plane: the angle between the hip→shoulder line
 * and straight up. 0° = upright, 90° = horizontal. Uses whichever shoulders and hips are
 * seen (their midpoint when both are); null when a shoulder or a hip is missing.
 */
export function trunkLean(plane: readonly Landmark[], minVisibility = TRACK_MIN_SCORE): number | null {
  const mid = (a: number, b: number) => {
    const pts = [plane[a], plane[b]].filter((p): p is Landmark => isVisible(p, minVisibility))
    if (!pts.length) return null
    return { x: pts.reduce((s, p) => s + p.x, 0) / pts.length, y: pts.reduce((s, p) => s + p.y, 0) / pts.length, z: 0 }
  }
  const shoulder = mid(LM.leftShoulder, LM.rightShoulder)
  const hip = mid(LM.leftHip, LM.rightHip)
  if (!shoulder || !hip) return null
  return angleAt(shoulder, hip, { x: hip.x, y: hip.y - 1, z: 0 })
}
