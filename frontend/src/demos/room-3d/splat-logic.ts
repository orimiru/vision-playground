/**
 * Pure logic of the Room 3D viewer: decoding the packed Gaussians, depth sorting, the camera
 * path and the view state. No three.js, no DOM — covered by splat-logic.test.ts.
 * Frame and file formats: docs/demos/room-3d.md (same as the manifest's conventions.notes).
 */

export type Vec3 = [number, number, number]
/** Quaternion (x, y, z, w). */
export type Quat = [number, number, number, number]

export interface SplatMeta {
  count: number
  boundsMin: Vec3
  boundsMax: Vec3
  logScaleMin: number
  logScaleMax: number
}

export interface Splats {
  count: number
  /** xyz per Gaussian, metres. */
  centers: Float32Array
  /** Upper triangle of the 3×3 covariance per Gaussian: xx, xy, xz, yy, yz, zz (m²). */
  covariances: Float32Array
  /** r, g, b, opacity per Gaussian (0–255). */
  colors: Uint8Array
}

/** Unpack the 17-byte-per-Gaussian format into what the shader needs. Throws on a length mismatch. */
export function decodeSplats(positions: Uint16Array, scales: Uint8Array, rotations: Uint8Array, colors: Uint8Array, meta: SplatMeta): Splats {
  const n = meta.count
  if (positions.length !== n * 3 || scales.length !== n * 3 || rotations.length !== n * 4 || colors.length !== n * 4) {
    throw new Error(`splat arrays do not match count ${n}`)
  }
  const centers = new Float32Array(n * 3)
  const covariances = new Float32Array(n * 6)
  const span: Vec3 = [meta.boundsMax[0] - meta.boundsMin[0], meta.boundsMax[1] - meta.boundsMin[1], meta.boundsMax[2] - meta.boundsMin[2]]
  const scaleLut = Float32Array.from({ length: 256 }, (_, i) => Math.exp(meta.logScaleMin + (i / 255) * (meta.logScaleMax - meta.logScaleMin)))
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < 3; a++) centers[i * 3 + a] = meta.boundsMin[a]! + (positions[i * 3 + a]! / 65535) * span[a]!
    let w = rotations[i * 4]! / 127.5 - 1
    let x = rotations[i * 4 + 1]! / 127.5 - 1
    let y = rotations[i * 4 + 2]! / 127.5 - 1
    let z = rotations[i * 4 + 3]! / 127.5 - 1
    const norm = Math.hypot(w, x, y, z) || 1
    w /= norm
    x /= norm
    y /= norm
    z /= norm
    // M = R · diag(s); covariance = M · Mᵀ
    const sx = scaleLut[scales[i * 3]!]!
    const sy = scaleLut[scales[i * 3 + 1]!]!
    const sz = scaleLut[scales[i * 3 + 2]!]!
    const m00 = (1 - 2 * (y * y + z * z)) * sx
    const m01 = 2 * (x * y - z * w) * sy
    const m02 = 2 * (x * z + y * w) * sz
    const m10 = 2 * (x * y + z * w) * sx
    const m11 = (1 - 2 * (x * x + z * z)) * sy
    const m12 = 2 * (y * z - x * w) * sz
    const m20 = 2 * (x * z - y * w) * sx
    const m21 = 2 * (y * z + x * w) * sy
    const m22 = (1 - 2 * (x * x + y * y)) * sz
    const c = i * 6
    covariances[c] = m00 * m00 + m01 * m01 + m02 * m02
    covariances[c + 1] = m00 * m10 + m01 * m11 + m02 * m12
    covariances[c + 2] = m00 * m20 + m01 * m21 + m02 * m22
    covariances[c + 3] = m10 * m10 + m11 * m11 + m12 * m12
    covariances[c + 4] = m10 * m20 + m11 * m21 + m12 * m22
    covariances[c + 5] = m20 * m20 + m21 * m21 + m22 * m22
  }
  return { count: n, centers, covariances, colors }
}

/**
 * Back-to-front draw order for alpha blending: indices sorted by distance along the viewing
 * direction, farthest first. `forward` is the unit vector the camera looks along.
 * 16-bit counting sort — linear time; `order` (length ≥ count) is filled and returned.
 */
export function sortBackToFront(centers: Float32Array, count: number, forward: Vec3, order: Float32Array, scratch: { keys: Uint16Array; counts: Uint32Array }): Float32Array {
  const [fx, fy, fz] = forward
  let min = Infinity
  let max = -Infinity
  const depth = (i: number) => centers[i * 3]! * fx + centers[i * 3 + 1]! * fy + centers[i * 3 + 2]! * fz
  for (let i = 0; i < count; i++) {
    const d = depth(i)
    if (d < min) min = d
    if (d > max) max = d
  }
  const { keys, counts } = scratch
  counts.fill(0)
  const k = max > min ? 65535 / (max - min) : 0
  for (let i = 0; i < count; i++) {
    const key = 65535 - Math.round((depth(i) - min) * k) // far (large depth) → small key → drawn first
    keys[i] = key
    counts[key]!++
  }
  let total = 0
  for (let b = 0; b < 65536; b++) {
    const c = counts[b]!
    counts[b] = total
    total += c
  }
  for (let i = 0; i < count; i++) order[counts[keys[i]!]!++] = i
  return order
}

export function makeSortScratch(count: number): { keys: Uint16Array; counts: Uint32Array } {
  return { keys: new Uint16Array(count), counts: new Uint32Array(65536) }
}

// ---------------------------------------------------------------- quaternions & path
export function slerp(a: Quat, b: Quat, t: number): Quat {
  let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
  const s = dot < 0 ? -1 : 1
  dot *= s
  let wa = 1 - t
  let wb = t
  if (dot < 0.9995) {
    const th = Math.acos(dot)
    wa = Math.sin((1 - t) * th) / Math.sin(th)
    wb = Math.sin(t * th) / Math.sin(th)
  }
  const q: Quat = [wa * a[0] + wb * s * b[0], wa * a[1] + wb * s * b[1], wa * a[2] + wb * s * b[2], wa * a[3] + wb * s * b[3]]
  const n = Math.hypot(...q) || 1
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

export function rotate(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q
  const tx = 2 * (y * v[2] - z * v[1])
  const ty = 2 * (z * v[0] - x * v[2])
  const tz = 2 * (x * v[1] - y * v[0])
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)]
}

export function multiply(a: Quat, b: Quat): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ]
}

export interface PathCamera {
  p: Vec3
  q: Quat
}

/**
 * Camera on the captured path at parameter s ∈ [0, n − 1] (s = i is exactly photo i).
 * Positions follow a Catmull-Rom spline through the photo positions; orientation is slerped.
 */
export function poseOnPath(cameras: readonly PathCamera[], s: number): PathCamera {
  const n = cameras.length
  const u = Math.min(Math.max(s, 0), n - 1)
  const i = Math.min(Math.floor(u), n - 2)
  if (n === 1 || i < 0) return cameras[0]!
  const t = u - i
  const p0 = cameras[Math.max(i - 1, 0)]!.p
  const p1 = cameras[i]!.p
  const p2 = cameras[i + 1]!.p
  const p3 = cameras[Math.min(i + 2, n - 1)]!.p
  const p = [0, 1, 2].map((a) => {
    const [a0, a1, a2, a3] = [p0[a]!, p1[a]!, p2[a]!, p3[a]!]
    return 0.5 * (2 * a1 + (a2 - a0) * t + (2 * a0 - 5 * a1 + 4 * a2 - a3) * t * t + (3 * a1 - a0 - 3 * a2 + a3) * t * t * t)
  }) as Vec3
  return { p, q: slerp(cameras[i]!.q, cameras[i + 1]!.q, t) }
}

export interface Look {
  /** Radians, positive = look left. */
  yaw: number
  /** Radians, positive = look up. */
  pitch: number
  /** Metres stepped back from the photo position along the viewing direction (negative = forward). */
  back: number
}

export const LOOK_LIMITS = { yaw: (50 * Math.PI) / 180, pitch: (30 * Math.PI) / 180, backMin: -0.3, backMax: 0.6 }
export const NO_LOOK: Look = { yaw: 0, pitch: 0, back: 0 }

const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi)

export function clampLook(look: Look): Look {
  return {
    yaw: clamp(look.yaw, -LOOK_LIMITS.yaw, LOOK_LIMITS.yaw),
    pitch: clamp(look.pitch, -LOOK_LIMITS.pitch, LOOK_LIMITS.pitch),
    back: clamp(look.back, LOOK_LIMITS.backMin, LOOK_LIMITS.backMax),
  }
}

/** Dragging the picture by (dx, dy) pixels turns the head the other way, like a street-view. */
export function dragLook(look: Look, dx: number, dy: number, viewHeightPx: number, fovYDeg: number): Look {
  const radPerPx = ((fovYDeg * Math.PI) / 180 / viewHeightPx) * 1.2
  return clampLook({ ...look, yaw: look.yaw + dx * radPerPx, pitch: look.pitch + dy * radPerPx })
}

/** Final camera = path pose, turned by yaw (about the world up axis) and pitch, then stepped back. */
export function walkCamera(base: PathCamera, look: Look): PathCamera {
  const half = look.yaw / 2
  const yaw: Quat = [0, Math.sin(half), 0, Math.cos(half)]
  const pitch: Quat = [Math.sin(look.pitch / 2), 0, 0, Math.cos(look.pitch / 2)]
  const q = multiply(multiply(yaw, base.q), pitch)
  const back = rotate(q, [0, 0, look.back]) // a three.js camera looks down −z, so +z is "back"
  return { p: [base.p[0] + back[0], base.p[1] + back[1], base.p[2] + back[2]], q }
}

export interface Orbit {
  /** Radians around the up axis. */
  azimuth: number
  /** Radians above the horizon. */
  elevation: number
  /** Metres from the target. */
  radius: number
}

export function clampOrbit(o: Orbit, minRadius: number, maxRadius: number): Orbit {
  return { azimuth: o.azimuth, elevation: clamp(o.elevation, (12 * Math.PI) / 180, (85 * Math.PI) / 180), radius: clamp(o.radius, minRadius, maxRadius) }
}

export function orbitPosition(target: Vec3, o: Orbit): Vec3 {
  const c = Math.cos(o.elevation)
  return [target[0] + o.radius * c * Math.sin(o.azimuth), target[1] + o.radius * Math.sin(o.elevation), target[2] + o.radius * c * Math.cos(o.azimuth)]
}

/** Distance from which a box of the given size fits a camera with this vertical field of view. */
export function overviewRadius(width: number, depth: number, height: number, fovYDeg: number, aspect: number): number {
  const r = Math.hypot(width, depth, height) / 2
  const half = (fovYDeg * Math.PI) / 360
  const halfH = Math.atan(Math.tan(half) * Math.min(aspect, 1))
  return (r / Math.sin(Math.min(half, halfH))) * 0.82
}

/** Photo whose position on the path is nearest to s, and whether the view is exactly there. */
export function nearestPhoto(photoCameras: readonly number[], s: number): { slot: number; exact: boolean } {
  let slot = 0
  for (let i = 1; i < photoCameras.length; i++) if (Math.abs(photoCameras[i]! - s) < Math.abs(photoCameras[slot]! - s)) slot = i
  return { slot, exact: Math.abs((photoCameras[slot] ?? Infinity) - s) < 1e-3 }
}

/** Top-down map of the camera path as an SVG polyline in a size × size box (x right, z down = viewer frame seen from above). */
export function pathMap(cameras: readonly PathCamera[], size: number, pad = 6): { points: string; at: (i: number) => [number, number] } {
  let minX = Infinity
  let maxX = -Infinity
  let minZ = Infinity
  let maxZ = -Infinity
  for (const c of cameras) {
    minX = Math.min(minX, c.p[0])
    maxX = Math.max(maxX, c.p[0])
    minZ = Math.min(minZ, c.p[2])
    maxZ = Math.max(maxZ, c.p[2])
  }
  const span = Math.max(maxX - minX, maxZ - minZ, 1e-6)
  const k = (size - 2 * pad) / span
  const ox = (size - (maxX - minX) * k) / 2
  const oz = (size - (maxZ - minZ) * k) / 2
  const at = (i: number): [number, number] => {
    const c = cameras[Math.min(Math.max(Math.round(i), 0), cameras.length - 1)]!
    return [ox + (c.p[0] - minX) * k, oz + (c.p[2] - minZ) * k]
  }
  return { points: cameras.map((_, i) => at(i).map((v) => v.toFixed(1)).join(',')).join(' '), at }
}

/** Advance the tour: returns the new s and whether the end was reached. */
export function advanceTour(s: number, dtSec: number, count: number, photosPerSec: number): { s: number; done: boolean } {
  const next = s + dtSec * photosPerSec
  return next >= count - 1 ? { s: count - 1, done: true } : { s: next, done: false }
}

export function formatMetres(m: number, lang: string): string {
  return new Intl.NumberFormat(lang, { minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(m)
}

export function formatCount(n: number, lang: string): string {
  return new Intl.NumberFormat(lang).format(n)
}
