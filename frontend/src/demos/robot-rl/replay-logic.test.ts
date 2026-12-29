import { describe, expect, it } from 'vitest'
import fixture from './fk-fixture.json'
import {
  advanceLoop,
  compactCount,
  type CurveBox,
  curvePath,
  curvePoint,
  curveXAt,
  distance,
  gridOffset,
  linkPoses,
  nearestStage,
  parentIndices,
  POSE_STRIDE,
  sampleFrame,
} from './replay-logic'
import { sampleDataSchema, type Link } from './types'

const links = fixture.links as Link[]

describe('forward kinematics', () => {
  it('matches the poses computed by the pipeline (Python) for the same joint values', () => {
    const out = new Float32Array(links.length * POSE_STRIDE)
    linkPoses(links, parentIndices(links), fixture.joints, out)
    for (const [name, want] of Object.entries(fixture.expected)) {
      const o = links.findIndex((l) => l.name === name) * POSE_STRIDE
      const got = Array.from(out.subarray(o, o + POSE_STRIDE))
      const sign = Math.sign(got[6]! * want[6]!) || 1 // q and −q are the same rotation
      got.forEach((v, k) => expect(k < 3 ? v : v * sign, `${name}[${k}]`).toBeCloseTo(want[k]!, 4))
    }
  })

  it('puts the root at its fixed offset and moves the fingers apart with their joints', () => {
    const parents = parentIndices(links)
    const closed = new Float32Array(links.length * POSE_STRIDE)
    const open = new Float32Array(links.length * POSE_STRIDE)
    linkPoses(links, parents, [0, 0, 0, -1.5, 0, 1.5, 0, 0, 0], closed)
    linkPoses(links, parents, [0, 0, 0, -1.5, 0, 1.5, 0, 0.04, 0.04], open)
    expect(Array.from(closed.subarray(0, 7))).toEqual([0, 0, 0, 0, 0, 0, 1])
    const l = links.findIndex((x) => x.name === 'fr3_leftfinger') * POSE_STRIDE
    const r = links.findIndex((x) => x.name === 'fr3_rightfinger') * POSE_STRIDE
    const gap = (p: Float32Array) => Math.hypot(p[l]! - p[r]!, p[l + 1]! - p[r + 1]!, p[l + 2]! - p[r + 2]!)
    expect(gap(closed)).toBeCloseTo(0, 5)
    expect(gap(open)).toBeCloseTo(0.08, 5)
  })

  it('rejects a chain whose parent comes after its child', () => {
    expect(() => parentIndices([links[1]!, links[0]!])).toThrow(/must come first/)
  })
})

describe('sampleFrame', () => {
  // 1 stage, 2 episodes, 3 frames, 9 channels: one joint, a filler, then the cube pose
  const layout = { stages: 1, episodes: 2, frames: 3, channels: 9 }
  const scales = [0.001, 1, 0.01, 0.01, 0.01, 1 / 1000, 1 / 1000, 1 / 1000, 1 / 1000]
  const rec = new Int16Array(layout.episodes * layout.frames * layout.channels)
  const put = (episode: number, frame: number, values: number[]) => rec.set(values, (episode * layout.frames + frame) * layout.channels)
  put(1, 0, [100, 0, 10, 20, 30, 0, 0, 0, 1000])
  put(1, 1, [300, 0, 30, 20, 30, 0, 0, 1000, 0])
  put(1, 2, [300, 0, 30, 20, 50, 0, 0, -1000, 0]) // same rotation as frame 1, opposite sign
  const out = new Float32Array(9)

  it('interpolates between frames and scales to physical units', () => {
    sampleFrame(rec, layout, scales, 2, 10, 0, 1, 0.05, out)
    expect(out[0]).toBeCloseTo(0.2, 6)
    expect(out[2]).toBeCloseTo(0.2, 6)
    expect(Math.hypot(out[5]!, out[6]!, out[7]!, out[8]!)).toBeCloseTo(1, 6)
    expect(out[7]).toBeCloseTo(Math.SQRT1_2, 5)
  })

  it('takes the short way between q and −q', () => {
    sampleFrame(rec, layout, scales, 2, 10, 0, 1, 0.15, out)
    expect(Math.abs(out[7]!)).toBeCloseTo(1, 5)
    expect(out[4]).toBeCloseTo(0.4, 6)
  })

  it('clamps before the first and after the last frame', () => {
    sampleFrame(rec, layout, scales, 2, 10, 0, 1, -1, out)
    expect(out[0]).toBeCloseTo(0.1, 6)
    sampleFrame(rec, layout, scales, 2, 10, 0, 1, 99, out)
    expect(out[4]).toBeCloseTo(0.5, 6)
    sampleFrame(rec, layout, scales, 2, 10, 0, 0, 0.1, out) // the other episode is all zeros
    expect(out[0]).toBe(0)
  })
})

describe('playback and layout helpers', () => {
  it('loops after resting on the last frame', () => {
    expect(advanceLoop(1, 0.5, 2, 5, 1.5)).toBe(2)
    expect(advanceLoop(4.9, 0.2, 1, 5, 1.5)).toBeCloseTo(5.1) // resting: the caller clamps the displayed time
    expect(advanceLoop(6.4, 0.2, 1, 5, 1.5)).toBe(0)
  })

  it('lays 16 arms out as a centred 4 × 4 grid', () => {
    expect(gridOffset(0, 16, 1)).toEqual([-1.5, -1.5])
    expect(gridOffset(15, 16, 1)).toEqual([1.5, 1.5])
    expect(gridOffset(5, 16, 2)).toEqual([-1, -1])
    expect(gridOffset(0, 1, 1)).toEqual([0, 0])
    const xs = Array.from({ length: 16 }, (_, i) => gridOffset(i, 16, 1)[0])
    expect(xs.reduce((a, b) => a + b, 0)).toBeCloseTo(0)
  })

  it('measures the cube–target distance from a frame', () => {
    expect(distance([9, 9, 0.5, 0, 0.4], 2, [0.5, 0.03, 0.44])).toBeCloseTo(0.05, 6)
  })

  it('finds the stage nearest to a tapped iteration', () => {
    const stages = [0, 100, 250, 600, 1500]
    expect(nearestStage(stages, 0)).toBe(0)
    expect(nearestStage(stages, 170)).toBe(1)
    expect(nearestStage(stages, 180)).toBe(2)
    expect(nearestStage(stages, 5000)).toBe(4)
  })

  it('maps the curve into the chart box and back', () => {
    const box: CurveBox = { width: 340, height: 180, left: 34, right: 12, top: 12, bottom: 26 }
    expect(curvePoint(box, 0, 1500, 0)).toEqual([34, 154])
    expect(curvePoint(box, 1500, 1500, 1)).toEqual([328, 12])
    expect(curvePath(box, [0, 1500], [0, 1])).toBe('M34.0 154.0L328.0 12.0')
    expect(curveXAt(box, 181, 1500)).toBeCloseTo(750)
    expect(curveXAt(box, 0, 1500)).toBe(0)
    expect(curveXAt(box, 999, 1500)).toBe(1500)
  })

  it('shortens large counts in both languages', () => {
    expect(compactCount(73_728_000, 'ja')).toBe('7,373万')
    expect(compactCount(120_000_000, 'ja')).toBe('1.2億')
    expect(compactCount(4_915_200, 'en')).toBe('4.9M')
    expect(compactCount(73_728_000, 'en')).toBe('74M')
    expect(compactCount(950, 'en')).toBe('950')
    expect(compactCount(49_152, 'en')).toBe('49k')
  })
})

describe('manifest data schema', () => {
  it('rejects data without stages', () => {
    expect(sampleDataSchema.safeParse({ version: 1 }).success).toBe(false)
  })
})
