import { describe, expect, it } from 'vitest'
import { angleAt, jointAngles, LANDMARK_COUNT, LM, meanVisibility, sideDifference, sideMean, type Landmark } from './angles'

const p = (x: number, y: number, z = 0, visibility = 1): Landmark => ({ x, y, z, visibility })

/** A person standing upright, arms by the sides. y points down, as in MediaPipe. */
function standing(): Landmark[] {
  const lm: Landmark[] = Array.from({ length: LANDMARK_COUNT }, () => p(0, 0, 0, 1))
  lm[LM.nose] = p(0, -0.6)
  lm[LM.leftShoulder] = p(0.2, -0.5)
  lm[LM.rightShoulder] = p(-0.2, -0.5)
  lm[LM.leftElbow] = p(0.2, -0.2)
  lm[LM.rightElbow] = p(-0.2, -0.2)
  lm[LM.leftWrist] = p(0.2, 0.1)
  lm[LM.rightWrist] = p(-0.2, 0.1)
  lm[LM.leftHip] = p(0.1, 0)
  lm[LM.rightHip] = p(-0.1, 0)
  lm[LM.leftKnee] = p(0.1, 0.4)
  lm[LM.rightKnee] = p(-0.1, 0.4)
  lm[LM.leftAnkle] = p(0.1, 0.8)
  lm[LM.rightAnkle] = p(-0.1, 0.8)
  return lm
}

describe('angleAt', () => {
  it('measures right, straight and acute angles', () => {
    expect(angleAt(p(1, 0), p(0, 0), p(0, 1))).toBeCloseTo(90)
    expect(angleAt(p(-1, 0), p(0, 0), p(1, 0))).toBeCloseTo(180)
    expect(angleAt(p(1, 0), p(0, 0), p(1, 1))).toBeCloseTo(45)
    expect(angleAt(p(1, 0), p(0, 0), p(2, 0))).toBeCloseTo(0)
  })

  it('uses depth: a limb bent toward the camera is not straight', () => {
    // In the image plane these three points are collinear (looks like 180°).
    expect(angleAt(p(0, -1, 0), p(0, 0, 0), p(0, 1, 0))).toBeCloseTo(180)
    expect(angleAt(p(0, -1, 0), p(0, 0, 0), p(0, 1, -1))).toBeCloseTo(135)
  })

  it('is independent of scale and translation', () => {
    const a = angleAt(p(3, 1), p(1, 1), p(2, 4))!
    const b = angleAt(p(30 + 5, 10 - 2), p(10 + 5, 10 - 2), p(20 + 5, 40 - 2))!
    expect(a).toBeCloseTo(b)
  })

  it('returns null for degenerate input instead of NaN', () => {
    expect(angleAt(p(0, 0), p(0, 0), p(1, 0))).toBeNull()
    expect(angleAt(p(1, 0), p(0, 0), p(0, 0))).toBeNull()
    expect(angleAt(p(Number.NaN, 0), p(0, 0), p(1, 0))).toBeNull()
  })

  it('survives rounding that pushes the cosine just outside [-1, 1]', () => {
    const v = angleAt(p(0.1 + 0.2, 0.3), p(0, 0), p((0.1 + 0.2) * 3, 0.3 * 3))
    expect(v).not.toBeNull()
    expect(v!).toBeCloseTo(0, 3)
  })
})

describe('jointAngles', () => {
  it('reads a standing pose as straight limbs and lowered arms', () => {
    const a = jointAngles(standing())
    expect(a.elbow.left).toBeCloseTo(180)
    expect(a.knee.right).toBeCloseTo(180)
    expect(a.hip.left).toBeGreaterThan(160)
    expect(a.shoulder.left).toBeLessThan(25)
    expect(a.shoulder.right).toBeLessThan(25)
  })

  it('reads raised arms as ~180° shoulder elevation and a T-pose as ~90°', () => {
    const up = standing()
    up[LM.leftElbow] = p(0.2, -0.8)
    up[LM.rightElbow] = p(-0.2, -0.8)
    expect(jointAngles(up).shoulder.left).toBeGreaterThan(155)
    const tee = standing()
    tee[LM.leftElbow] = p(0.5, -0.5)
    tee[LM.rightElbow] = p(-0.5, -0.5)
    const a = jointAngles(tee)
    expect(a.shoulder.left!).toBeGreaterThan(70)
    expect(a.shoulder.left!).toBeLessThan(110)
    expect(a.shoulder.left).toBeCloseTo(a.shoulder.right!)
  })

  it('reads a squat as bent knees', () => {
    const s = standing()
    s[LM.leftKnee] = p(0.1, 0.3, -0.35)
    s[LM.rightKnee] = p(-0.1, 0.3, -0.35)
    s[LM.leftAnkle] = p(0.1, 0.7, -0.1)
    s[LM.rightAnkle] = p(-0.1, 0.7, -0.1)
    const a = jointAngles(s)
    expect(a.knee.left!).toBeLessThan(110)
    expect(a.knee.left).toBeCloseTo(a.knee.right!)
  })

  it('reports null for a joint when any of its three landmarks has low visibility', () => {
    const s = standing()
    s[LM.leftAnkle] = { ...s[LM.leftAnkle]!, visibility: 0.2 }
    const a = jointAngles(s)
    expect(a.knee.left).toBeNull()
    expect(a.knee.right).not.toBeNull()
    expect(a.hip.left).not.toBeNull() // the hip angle does not involve the ankle
  })

  it('takes geometry from world landmarks and visibility from image landmarks', () => {
    const world = standing().map((l) => ({ ...l, visibility: 0 }))
    const image = standing()
    expect(jointAngles(world, image).elbow.left).toBeCloseTo(180)
    image[LM.leftWrist] = { ...image[LM.leftWrist]!, visibility: 0.49 }
    expect(jointAngles(world, image).elbow.left).toBeNull()
  })

  it('treats exactly the threshold as visible and a missing visibility as visible', () => {
    const s = standing()
    s[LM.leftWrist] = { ...s[LM.leftWrist]!, visibility: 0.5 }
    expect(jointAngles(s).elbow.left).not.toBeNull()
    const noVis = standing().map(({ x, y, z }) => ({ x, y, z }))
    expect(jointAngles(noVis).elbow.left).toBeCloseTo(180)
  })

  it('still measures arm elevation when the hips are out of frame (upper-body shot)', () => {
    const s = standing()
    s[LM.leftHip] = { ...s[LM.leftHip]!, visibility: 0.1 }
    s[LM.rightHip] = { ...s[LM.rightHip]!, visibility: 0.1 }
    expect(jointAngles(s).shoulder.left).toBeCloseTo(0) // arm hangs straight down
    s[LM.leftElbow] = p(0.2, -0.8)
    expect(jointAngles(s).shoulder.left).toBeCloseTo(180)
    s[LM.leftElbow] = p(0.5, -0.5)
    expect(jointAngles(s).shoulder.left).toBeCloseTo(90)
    expect(jointAngles(s).hip.left).toBeNull()
    s[LM.leftElbow] = { ...s[LM.leftElbow]!, visibility: 0.1 }
    expect(jointAngles(s).shoulder.left).toBeNull()
  })

  it('returns all nulls for an empty pose', () => {
    const a = jointAngles([])
    expect(Object.values(a).every((pair) => pair.left === null && pair.right === null)).toBe(true)
  })
})

describe('left/right helpers', () => {
  it('difference needs both sides', () => {
    expect(sideDifference({ left: 170, right: 150 })).toBe(20)
    expect(sideDifference({ left: 150, right: 170 })).toBe(20)
    expect(sideDifference({ left: null, right: 170 })).toBeNull()
    expect(sideDifference({ left: 170, right: null })).toBeNull()
  })

  it('mean falls back to the visible side', () => {
    expect(sideMean({ left: 100, right: 120 })).toBe(110)
    expect(sideMean({ left: null, right: 120 })).toBe(120)
    expect(sideMean({ left: 100, right: null })).toBe(100)
    expect(sideMean({ left: null, right: null })).toBeNull()
  })

  it('mean visibility covers the body landmarks and is 0 for no pose', () => {
    expect(meanVisibility([])).toBe(0)
    expect(meanVisibility(standing())).toBe(1)
    const half = standing().map((l) => ({ ...l, visibility: 0.5 }))
    expect(meanVisibility(half)).toBeCloseTo(0.5)
  })
})
