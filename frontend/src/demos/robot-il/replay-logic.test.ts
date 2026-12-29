import { describe, expect, it } from 'vitest'
import { advance, bestPolicy, chartPoints, episodeDuration, episodesOf, formatTime, frameAt, linkPoses, nextWith, policyGroups, sampleFrame, STRIDE, successPercent } from './replay-logic'
import { sampleDataSchema, type Episode, type Group, type Link, type Recording } from './types'

const scale: Recording = { fps: 15, stride: 16, frameCount: 2, armScale: 1e-4, fingerScale: 1e-5, positionScale: 5e-5, quaternionScale: 1 / 32767 }
const ep = (group: string, seed: number, outcome: Episode['outcome'], offset = 0, frames = 31): Episode => ({ group, seed, color: 'red', outcome, offset, frames, start: [0.5, 0] })
const policy = (demos: number, success: number): Group => ({ id: `n${demos}`, kind: 'policy', demos, trainFrames: demos * 50, episodes: 50, success, outcomes: { success }, interval95: [success / 50 - 0.1, success / 50 + 0.1] })

describe('frameAt / episodeDuration', () => {
  it('finds the surrounding frames and blend factor', () => {
    expect(frameAt(31, 15, 0)).toEqual({ i0: 0, i1: 1, f: 0 })
    const mid = frameAt(31, 15, 0.1)
    expect(mid.i0).toBe(1)
    expect(mid.i1).toBe(2)
    expect(mid.f).toBeCloseTo(0.5, 6)
  })
  it('clamps outside the episode', () => {
    expect(frameAt(31, 15, -1)).toEqual({ i0: 0, i1: 1, f: 0 })
    expect(frameAt(31, 15, 99)).toEqual({ i0: 30, i1: 30, f: 0 })
    expect(frameAt(1, 15, 0.5)).toEqual({ i0: 0, i1: 0, f: 0 })
  })
  it('duration is the time of the last frame', () => {
    expect(episodeDuration(ep('demo', 0, 'success'), 15)).toBeCloseTo(2, 9)
  })
})

describe('sampleFrame', () => {
  const rec = new Int16Array(2 * STRIDE)
  rec.set([10000, -5000, 0, 0, 0, 0, 0, 4000, 2000, 10000, -2000, 400, 0, 0, 0, 32767], 0)
  rec.set([20000, -5000, 0, 0, 0, 0, 0, 2000, 2000, 12000, -2000, 2400, 0, 0, -32767, 0], STRIDE)
  it('scales joints and position and blends linearly', () => {
    const q = new Float32Array(9)
    const cube = new Float32Array(7)
    sampleFrame(rec, scale, 0, 1, 0.5, q, cube)
    expect(q[0]).toBeCloseTo(1.5, 5)
    expect(q[1]).toBeCloseTo(-0.5, 5)
    expect(q[7]).toBeCloseTo(0.03, 6)
    expect(cube[0]).toBeCloseTo(0.55, 5)
    expect(cube[2]).toBeCloseTo(0.07, 5)
  })
  it('interpolates the rotation the short way and keeps it normalised', () => {
    const q = new Float32Array(9)
    const cube = new Float32Array(7)
    sampleFrame(rec, scale, 0, 1, 0.5, q, cube) // identity → −(90°-ish about z): w=1 → z=−1 is 180°, sign flip keeps a unit result
    expect(Math.hypot(cube[3]!, cube[4]!, cube[5]!, cube[6]!)).toBeCloseTo(1, 5)
    sampleFrame(rec, scale, 0, 1, 0, q, cube)
    expect(Array.from(cube.slice(3))).toEqual([0, 0, 0, 1])
  })
})

describe('linkPoses', () => {
  const links: Link[] = [
    { name: 'base', parent: -1, origin: [0, 0, 0.1, 0, 0, 0, 1], type: 'fixed', axis: [0, 0, 1], dof: -1 },
    { name: 'arm', parent: 0, origin: [0, 0, 0.2, 0, 0, 0, 1], type: 'revolute', axis: [0, 0, 1], dof: 0 },
    { name: 'finger', parent: 1, origin: [0.5, 0, 0, 0, 0, 0, 1], type: 'prismatic', axis: [1, 0, 0], dof: 1 },
  ]
  it('chains origin, rotation and translation', () => {
    const out = new Float32Array(21)
    linkPoses(links, [Math.PI / 2, 0.1], out)
    expect(Array.from(out.slice(0, 3))).toEqual([0, 0, expect.closeTo(0.1, 6)])
    expect(out[9]).toBeCloseTo(0.3, 6) // arm z
    expect(out[12]).toBeCloseTo(Math.SQRT1_2, 6) // arm rotated 90° about z
    expect(out[14]).toBeCloseTo(0, 5) // finger x: (0.5 + 0.1) along the rotated x axis = world y
    expect(out[15]).toBeCloseTo(0.6, 5)
    expect(out[16]).toBeCloseTo(0.3, 6)
  })

  // the published manifest, when it has been generated (make infer DEMO=robot-il)
  const published = Object.values(import.meta.glob<{ data: unknown }>('../../../public/demos/robot-il/sort-cubes/manifest.json', { eager: true, import: 'default' }))
  it.skipIf(published.length === 0)('matches the pipeline’s reference forward kinematics for the published robot', () => {
    const data = sampleDataSchema.parse(published[0]!.data)
    const out = new Float32Array(data.links.length * 7)
    linkPoses(data.links, data.fkCheck.q, out)
    data.fkCheck.poses.forEach((want, i) => {
      for (let k = 0; k < 3; k++) expect(out[i * 7 + k]).toBeCloseTo(want[k]!, 4)
      const dot = [3, 4, 5, 6].reduce((s, k) => s + out[i * 7 + k]! * want[k]!, 0)
      expect(Math.abs(dot)).toBeCloseTo(1, 4) // same rotation (q ≡ −q)
    })
    // every episode lies inside the recording and every test group covers the same scenes in the same order
    for (const e of data.episodes) expect(e.offset + e.frames).toBeLessThanOrEqual(data.recording.frameCount)
    const expertSeeds = episodesOf(data.episodes, 'expert').map((e) => e.seed)
    for (const g of policyGroups(data.groups)) {
      const eps = episodesOf(data.episodes, g.id)
      expect(eps.map((e) => e.seed)).toEqual(expertSeeds)
      expect(eps.filter((e) => e.outcome === 'success').length).toBe(g.success)
      expect(eps.length).toBe(g.episodes)
    }
  })
})

describe('groups and chart', () => {
  const groups: Group[] = [{ id: 'demo', kind: 'demo', episodes: 6 }, policy(200, 47), policy(10, 5), policy(50, 47), { id: 'expert', kind: 'expert', episodes: 50, success: 50, outcomes: { success: 50 }, interval95: [0.93, 1] }]
  it('orders policies by demonstrations and picks the best (more demonstrations on a tie)', () => {
    expect(policyGroups(groups).map((g) => g.demos)).toEqual([10, 50, 200])
    expect(bestPolicy(groups)?.id).toBe('n200')
    expect(bestPolicy([groups[0]!])).toBeUndefined()
    expect(successPercent({ success: 47, episodes: 50 })).toBe(94)
  })
  it('places points on a log x axis and a 0–100 % y axis', () => {
    const pts = chartPoints(policyGroups(groups), { left: 40, right: 340, top: 10, bottom: 110 })
    expect(pts.map((p) => p.id)).toEqual(['n10', 'n50', 'n200'])
    expect(pts[0]!.x).toBeCloseTo(40, 6)
    expect(pts[2]!.x).toBeCloseTo(340, 6)
    expect(pts[1]!.x).toBeCloseTo(40 + (300 * Math.log(5)) / Math.log(20), 6)
    expect(pts[0]!.y).toBeCloseTo(100, 6) // 10 %
    expect(pts[2]!.y).toBeCloseTo(110 - 94, 6)
    expect(pts[2]!.yHigh).toBeLessThan(pts[2]!.y)
    expect(pts[2]!.yLow).toBeGreaterThan(pts[2]!.y)
    expect(chartPoints([], { left: 0, right: 1, top: 0, bottom: 1 })).toEqual([])
    expect(chartPoints(policyGroups([policy(10, 5)]), { left: 0, right: 100, top: 0, bottom: 1 })[0]!.x).toBe(50)
  })
})

describe('episodes', () => {
  const eps = [ep('n10', 1, 'missed'), ep('n10', 2, 'success'), ep('n10', 3, 'dropped'), ep('n200', 1, 'success')]
  it('filters by group in order', () => {
    expect(episodesOf(eps, 'n10').map((e) => e.seed)).toEqual([1, 2, 3])
    expect(episodesOf(eps, 'none')).toEqual([])
  })
  it('finds the next failure or success, wrapping', () => {
    const list = episodesOf(eps, 'n10')
    expect(nextWith(list, 0, false)).toBe(2)
    expect(nextWith(list, 2, false)).toBe(0)
    expect(nextWith(list, 1, true)).toBe(1)
    expect(nextWith(episodesOf(eps, 'n200'), 0, false)).toBe(-1)
  })
})

describe('clock', () => {
  it('formats and advances', () => {
    expect(formatTime(0)).toBe('0:00.0')
    expect(formatTime(65.25)).toBe('1:05.3')
    expect(advance(1, 0.1, 2, 5)).toEqual({ t: 1.2, ended: false })
    expect(advance(4.9, 0.1, 2, 5)).toEqual({ t: 5, ended: true })
    expect(advance(0, 10, 1, 5).t).toBeCloseTo(0.25, 9) // long pauses do not jump ahead
  })
})
