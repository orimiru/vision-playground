import { describe, expect, it } from 'vitest'
import { LM } from './angles'
import { frameAt, makeTrack, poseAt, trunkLean, type PoseTrack } from './track'

/** One frame of 17 keypoints from a {cocoIndex: [x, y, score]} map (px, 0–1). */
function frame(points: Record<number, [number, number, number]>): number[] {
  const out = new Array<number>(17 * 3).fill(0)
  for (const [k, [x, y, s]] of Object.entries(points)) {
    out[Number(k) * 3] = Math.round(x * 8)
    out[Number(k) * 3 + 1] = Math.round(y * 8)
    out[Number(k) * 3 + 2] = Math.round(s * 1000)
  }
  return out
}
const meta = { fps: 30, width: 640, height: 480, coordScale: 8, scoreScale: 1000 }
const track = (frames: number[][]): PoseTrack => makeTrack(Int16Array.from(frames.flat()), meta)

describe('makeTrack', () => {
  it('derives the frame count and rejects truncated data', () => {
    expect(track([frame({}), frame({})]).frameCount).toBe(2)
    expect(() => makeTrack(new Int16Array(50), meta)).toThrow(/whole number of frames/)
    expect(() => makeTrack(new Int16Array(51), { ...meta, frameCount: 2 })).toThrow(/expected 2 frames/)
    expect(() => makeTrack(new Int16Array(51), { ...meta, fps: 0 })).toThrow(/invalid metadata/)
  })
})

describe('frameAt', () => {
  const t = track([frame({}), frame({}), frame({})])
  it('maps media time to the frame on screen', () => {
    expect(frameAt(t, 0)).toBe(0)
    expect(frameAt(t, 1 / 30)).toBe(1) // exactly at a frame boundary
    expect(frameAt(t, 1.5 / 30)).toBe(1)
    expect(frameAt(t, 2 / 30 - 1e-4)).toBe(2) // within the tolerance for float error
  })
  it('clamps', () => {
    expect(frameAt(t, -1)).toBe(0)
    expect(frameAt(t, 99)).toBe(2)
    expect(frameAt(t, NaN)).toBe(0)
  })
})

describe('poseAt', () => {
  it('places COCO keypoints in the MediaPipe slots, normalised and in pixels', () => {
    const t = track([frame({ 5: [320, 120, 0.9], 13: [100, 400, 0.4] })])
    const { image, plane } = poseAt(t, 0)
    expect(image).toHaveLength(33)
    expect(image[LM.leftShoulder]).toMatchObject({ x: 0.5, y: 0.25, visibility: 0.9 })
    expect(plane[LM.leftShoulder]).toMatchObject({ x: 320, y: 120, z: 0 })
    expect(plane[LM.leftKnee]).toMatchObject({ x: 100, y: 400, visibility: 0.4 })
    // a slot COCO has no keypoint for
    expect(image[1]!.visibility).toBe(0)
  })
  it('clamps the frame index', () => {
    const t = track([frame({ 0: [1, 1, 1] }), frame({ 0: [2, 2, 1] })])
    expect(poseAt(t, 7).plane[LM.nose]!.x).toBe(2)
    expect(poseAt(t, -3).plane[LM.nose]!.x).toBe(1)
  })
})

describe('trunkLean', () => {
  const pose = (shoulder: [number, number], hip: [number, number], score = 0.9) => poseAt(track([frame({ 5: [...shoulder, score], 6: [...shoulder, score], 11: [...hip, score], 12: [...hip, score] })]), 0).plane
  it('is 0° upright, 90° horizontal, 45° in between, whichever way the person faces', () => {
    expect(trunkLean(pose([100, 100], [100, 300]))).toBeCloseTo(0)
    expect(trunkLean(pose([300, 300], [100, 300]))).toBeCloseTo(90)
    expect(trunkLean(pose([300, 100], [100, 300]))).toBeCloseTo(45)
    expect(trunkLean(pose([100, 100], [300, 300]))).toBeCloseTo(45)
  })
  it('uses the side that is seen, and is null without a shoulder or a hip', () => {
    const oneSide = poseAt(track([frame({ 5: [300, 100, 0.9], 6: [0, 0, 0.05], 11: [100, 300, 0.9], 12: [0, 0, 0.05] })]), 0).plane
    expect(trunkLean(oneSide)).toBeCloseTo(45)
    expect(trunkLean(pose([100, 100], [100, 300], 0.1))).toBeNull()
  })
})
