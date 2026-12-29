import { useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react'
import {
  BufferGeometry,
  Color,
  CustomBlending,
  DataTexture,
  DoubleSide,
  Float32BufferAttribute,
  FloatType,
  GLSL3,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Line,
  LineBasicMaterial,
  Mesh,
  NearestFilter,
  OneFactor,
  OneMinusSrcAlphaFactor,
  PerspectiveCamera,
  Points,
  PointsMaterial,
  RawShaderMaterial,
  RGBAFormat,
  Scene,
  UnsignedByteType,
  Vector2,
  Vector3,
  WebGLRenderer,
} from 'three'
import { fetchBinary } from '@/lib/assets'
import {
  advanceTour,
  clampLook,
  clampOrbit,
  decodeSplats,
  dragLook,
  makeSortScratch,
  NO_LOOK,
  orbitPosition,
  overviewRadius,
  poseOnPath,
  sortBackToFront,
  walkCamera,
  type Look,
  type Orbit,
  type PathCamera,
  type SplatMeta,
  type Vec3,
} from './splat-logic'

const ROW = 1024 // Gaussians per texture row
const TOUR_PHOTOS_PER_SEC = 9
const GOTO_MS = 700
const BACKGROUND = '#050607' // the stage colour

const VERTEX = /* glsl */ `
precision highp float;
precision highp int;
uniform highp sampler2D uData;   // 3 texels per Gaussian: centre | cov xx xy xz yy | cov yz zz
uniform lowp sampler2D uColor;
uniform mat4 viewMatrix;
uniform mat4 projectionMatrix;
uniform vec2 uViewport;          // drawing-buffer size, px
uniform vec2 uFocal;             // focal length, px
in vec2 corner;
in float splatIndex;
out vec4 vColor;
out vec2 vPos;
void main() {
  int i = int(splatIndex);
  ivec2 at = ivec2((i % ${ROW}) * 3, i / ${ROW});
  vec4 t0 = texelFetch(uData, at, 0);
  vec4 cam = viewMatrix * vec4(t0.xyz, 1.0);
  vec4 clip = projectionMatrix * cam;
  float lim = 1.3 * clip.w;
  if (cam.z > -0.05 || abs(clip.x) > lim || abs(clip.y) > lim) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }
  vec4 t1 = texelFetch(uData, at + ivec2(1, 0), 0);
  vec4 t2 = texelFetch(uData, at + ivec2(2, 0), 0);
  mat3 cov = mat3(t1.x, t1.y, t1.z, t1.y, t1.w, t2.x, t1.z, t2.x, t2.y);
  // Jacobian of the perspective projection at this point (three.js cameras look down -z)
  float z = cam.z;
  mat3 J = mat3(uFocal.x / -z, 0.0, 0.0, 0.0, uFocal.y / -z, 0.0, uFocal.x * cam.x / (z * z), uFocal.y * cam.y / (z * z), 0.0);
  mat3 T = J * mat3(viewMatrix);
  mat3 c2 = T * cov * transpose(T);
  float a = c2[0][0] + 0.3;      // same 0.3 px low-pass as the optimiser used
  float d = c2[1][1] + 0.3;
  float b = c2[0][1];
  float mid = 0.5 * (a + d);
  float rad = length(vec2(0.5 * (a - d), b));
  float l1 = mid + rad;
  float l2 = max(mid - rad, 0.1);
  vec2 dir = abs(b) < 1e-6 ? (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(vec2(b, l1 - a));
  vec2 major = min(sqrt(2.0 * l1), 1024.0) * dir;
  vec2 minor = min(sqrt(2.0 * l2), 1024.0) * vec2(dir.y, -dir.x);
  vColor = texelFetch(uColor, ivec2(i % ${ROW}, i / ${ROW}), 0);
  vPos = corner;
  gl_Position = vec4(clip.xy / clip.w + (corner.x * major + corner.y * minor) * 2.0 / uViewport, 0.0, 1.0);
}`

const FRAGMENT = /* glsl */ `
precision highp float;
in vec4 vColor;
in vec2 vPos;
out vec4 outColor;
void main() {
  float A = -dot(vPos, vPos);
  if (A < -4.0) discard;
  float alpha = exp(A) * vColor.a;
  outColor = vec4(vColor.rgb * alpha, alpha);
}`

export type ViewMode = 'walk' | 'overview'
type Status = 'loading' | 'ready' | 'no-webgl' | 'context-lost'

export interface ViewerState {
  /** Position on the captured path, 0 … cameras − 1. */
  s: number
  playing: boolean
  /** True when the view is exactly a photo's view (no look-around, no step back). */
  aligned: boolean
}

export interface ViewerHandle {
  setS: (s: number) => void
  /** Glide to photo/camera index and face the way the photo was taken. */
  goTo: (camera: number) => void
  setPlaying: (on: boolean) => void
  zoom: (direction: 1 | -1) => void
  reset: () => void
}

export interface ViewerText {
  loading: string
  noWebgl: string
  contextLost: string
  reload: string
  zoomIn: string
  zoomOut: string
  hintWalk: string
  hintOverview: string
}

/**
 * Gaussian-splat viewer on plain three.js (WebGL2; no extra library).
 * - Gaussians live in two data textures; one instanced quad each, drawn back to front
 * - "walk": the camera stays on the captured path (look around ±50°, step back/forward a little),
 *   so every view is close to something that was photographed
 * - "overview": orbit the whole model from above, with the camera path drawn in
 * - renders on demand; the loop only runs during the tour or a glide, and stops when hidden
 */
export default function SplatViewer({
  urls,
  meta,
  cameras,
  fovYDeg,
  extent,
  mode,
  startCamera,
  label,
  text,
  handle,
  onState,
  onError,
}: {
  urls: { positions: string; scales: string; rotations: string; colors: string }
  meta: SplatMeta
  cameras: readonly PathCamera[]
  fovYDeg: number
  extent: { width: number; depth: number; height: number }
  mode: ViewMode
  startCamera: number
  label: string
  text: ViewerText
  handle: Ref<ViewerHandle>
  onState: (state: ViewerState) => void
  onError: (detail: string) => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const rig = useRef<(ViewerHandle & { setMode: (m: ViewMode) => void }) | null>(null)
  const [status, setStatus] = useState<Status>('loading')
  const [painted, setPainted] = useState<number | null>(null)
  const [drawn, setDrawn] = useState(0)
  const [generation, setGeneration] = useState(0)
  const latest = useRef({ mode, onState, onError })
  useEffect(() => {
    latest.current = { mode, onState, onError }
  })
  useImperativeHandle(handle, () => ({
    setS: (s) => rig.current?.setS(s),
    goTo: (c) => rig.current?.goTo(c),
    setPlaying: (on) => rig.current?.setPlaying(on),
    zoom: (d) => rig.current?.zoom(d),
    reset: () => rig.current?.reset(),
  }))

  useEffect(() => {
    const el = host.current
    if (!el) return
    let renderer: WebGLRenderer
    try {
      renderer = new WebGLRenderer({ antialias: false, powerPreference: 'high-performance' })
    } catch {
      queueMicrotask(() => setStatus('no-webgl'))
      return
    }
    const ac = new AbortController()
    let disposed = false
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setClearColor(new Color(BACKGROUND), 1)
    const canvas = renderer.domElement
    canvas.dataset.testid = 'viewer-canvas'
    Object.assign(canvas.style, { display: 'block', width: '100%', height: '100%', touchAction: 'none' })
    el.appendChild(canvas)

    const scene = new Scene()
    const camera = new PerspectiveCamera(fovYDeg, 4 / 3, 0.05, 60)
    const viewport = new Vector2(1, 1)
    const focal = new Vector2(1, 1)
    const centre: Vec3 = [0, Math.min(extent.height * 0.35, 0.9), 0]
    const radius0 = overviewRadius(extent.width, extent.depth, extent.height, fovYDeg, 4 / 3)
    const orbit0: Orbit = { azimuth: Math.atan2(cameras[startCamera]!.p[0], cameras[startCamera]!.p[2]), elevation: (38 * Math.PI) / 180, radius: radius0 }

    let s = startCamera
    let look: Look = NO_LOOK
    let orbit: Orbit = orbit0
    let playing = false
    let glide: { from: number; to: number; look: Look; t0: number } | null = null
    let currentMode: ViewMode = latest.current.mode
    let splatCount = 0
    let centers: Float32Array | null = null
    let order: Float32Array | null = null
    let orderAttr: InstancedBufferAttribute | null = null
    let scratch: ReturnType<typeof makeSortScratch> | null = null
    const sortedFor = new Vector3(0, 0, 0)
    const forward = new Vector3()
    const disposables: Array<{ dispose: () => void }> = []

    // camera path (overview only): line + photo positions + "you are here"
    const pathGeo = new BufferGeometry()
    pathGeo.setAttribute('position', new Float32BufferAttribute(cameras.flatMap((c) => c.p), 3))
    const pathLine = new Line(pathGeo, new LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.9, depthTest: false }))
    const pathDots = new Points(pathGeo, new PointsMaterial({ color: 0xe0f2fe, size: 2, sizeAttenuation: false, depthTest: false }))
    const hereGeo = new BufferGeometry()
    hereGeo.setAttribute('position', new Float32BufferAttribute([0, 0, 0], 3))
    const here = new Points(hereGeo, new PointsMaterial({ color: 0xfbbf24, size: 12, sizeAttenuation: false, depthTest: false }))
    for (const o of [pathLine, pathDots, here]) {
      o.renderOrder = 2
      o.frustumCulled = false
      scene.add(o)
    }
    disposables.push(pathGeo, hereGeo, pathLine.material, pathDots.material, here.material)

    const emit = () => latest.current.onState({ s, playing, aligned: currentMode === 'walk' && look.yaw === 0 && look.pitch === 0 && look.back === 0 && Number.isInteger(s) })

    const placeCamera = () => {
      const base = poseOnPath(cameras, s)
      if (currentMode === 'walk') {
        const c = walkCamera(base, look)
        camera.position.set(...c.p)
        camera.quaternion.set(...c.q)
      } else {
        camera.position.set(...orbitPosition(centre, orbit))
        camera.up.set(0, 1, 0)
        camera.lookAt(centre[0], centre[1], centre[2])
      }
      here.position.set(...base.p)
      const overview = currentMode === 'overview'
      pathLine.visible = pathDots.visible = here.visible = overview
      camera.updateMatrixWorld()
    }

    let frame = 0
    let needsRender = true
    let probe = true
    let lastTick = 0
    let visible = true

    const render = () => {
      placeCamera()
      if (centers && order && orderAttr && scratch) {
        camera.getWorldDirection(forward)
        if (forward.dot(sortedFor) < 0.9999) {
          sortBackToFront(centers, splatCount, [forward.x, forward.y, forward.z], order, scratch)
          orderAttr.needsUpdate = true
          sortedFor.copy(forward)
        }
      }
      renderer.render(scene, camera)
      if (probe && splatCount > 0) {
        probe = false
        const gl = renderer.getContext()
        const w = gl.drawingBufferWidth
        const h = gl.drawingBufferHeight
        const px = new Uint8Array(w * h * 4)
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px)
        let hit = 0
        let total = 0
        for (let i = 0; i < px.length; i += 4 * 97) {
          total++
          if (px[i]! + px[i + 1]! + px[i + 2]! > 40) hit++
        }
        setPainted(Math.round((hit / total) * 1000) / 1000)
      }
    }

    const tick = (now: number) => {
      frame = 0
      if (disposed) return
      const dt = Math.min((now - (lastTick || now)) / 1000, 0.1)
      lastTick = now
      if (glide) {
        const t = Math.min((now - glide.t0) / GOTO_MS, 1)
        const e = t * t * (3 - 2 * t)
        s = glide.from + (glide.to - glide.from) * e
        look = { yaw: glide.look.yaw * (1 - e), pitch: glide.look.pitch * (1 - e), back: glide.look.back * (1 - e) }
        if (t >= 1) {
          s = glide.to
          look = NO_LOOK
          glide = null
          probe = true
        }
        needsRender = true
        emit()
      } else if (playing) {
        const next = advanceTour(s, dt, cameras.length, TOUR_PHOTOS_PER_SEC)
        s = next.s
        if (next.done) playing = false
        needsRender = true
        emit()
      }
      if (needsRender) {
        needsRender = false
        render()
      }
      if ((playing || glide) && visible) schedule()
      else lastTick = 0
    }
    const schedule = () => {
      if (!frame && !disposed) frame = requestAnimationFrame(tick)
    }
    const invalidate = () => {
      needsRender = true
      schedule()
    }

    const resize = () => {
      const w = el.clientWidth
      const h = el.clientHeight
      if (!w || !h) return
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.getDrawingBufferSize(viewport)
      focal.set((camera.projectionMatrix.elements[0]! * viewport.x) / 2, (camera.projectionMatrix.elements[5]! * viewport.y) / 2)
      invalidate()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(el)

    const stopMotion = () => {
      playing = false
      glide = null
    }
    const zoomBy = (amount: number) => {
      // amount > 0 = closer
      if (currentMode === 'walk') look = clampLook({ ...look, back: look.back - amount * 0.25 })
      else orbit = clampOrbit({ ...orbit, radius: orbit.radius * Math.exp(-amount * 0.22) }, radius0 * 0.35, radius0 * 1.6)
      probe = true
      emit()
      invalidate()
    }

    rig.current = {
      setS: (v) => {
        stopMotion()
        s = Math.min(Math.max(v, 0), cameras.length - 1)
        emit()
        invalidate()
      },
      goTo: (c) => {
        playing = false
        glide = { from: s, to: Math.min(Math.max(Math.round(c), 0), cameras.length - 1), look, t0: performance.now() }
        lastTick = 0
        emit()
        schedule()
      },
      setPlaying: (on) => {
        glide = null
        if (on && s >= cameras.length - 1) s = 0
        playing = on
        if (on) look = { ...look, yaw: 0, pitch: 0 }
        lastTick = 0
        emit()
        invalidate()
      },
      zoom: (d) => zoomBy(d),
      reset: () => {
        stopMotion()
        s = startCamera
        look = NO_LOOK
        orbit = orbit0
        probe = true
        emit()
        invalidate()
      },
      setMode: (m) => {
        currentMode = m
        if (m === 'overview') playing = false
        probe = true
        emit()
        invalidate()
      },
    }

    // pointers: one finger looks around / orbits, two fingers pinch
    const pointers = new Map<number, { x: number; y: number }>()
    let pinch = 0
    const onDown = (e: PointerEvent) => {
      canvas.setPointerCapture(e.pointerId)
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY })
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()]
        pinch = Math.hypot(a!.x - b!.x, a!.y - b!.y)
      }
    }
    const onMove = (e: PointerEvent) => {
      const p = pointers.get(e.pointerId)
      if (!p) return
      const dx = e.clientX - p.x
      const dy = e.clientY - p.y
      p.x = e.clientX
      p.y = e.clientY
      if (pointers.size === 1) {
        if (!dx && !dy) return
        stopMotion()
        if (currentMode === 'walk') look = dragLook(look, dx, dy, el.clientHeight, fovYDeg)
        else orbit = clampOrbit({ ...orbit, azimuth: orbit.azimuth - dx * 0.008, elevation: orbit.elevation + dy * 0.006 }, radius0 * 0.35, radius0 * 1.6)
        emit()
        invalidate()
      } else if (pointers.size === 2) {
        const [a, b] = [...pointers.values()]
        const dist = Math.hypot(a!.x - b!.x, a!.y - b!.y)
        if (pinch > 0 && dist > 0) zoomBy(Math.log(dist / pinch) * 4)
        pinch = dist
      }
    }
    const onUp = (e: PointerEvent) => {
      pointers.delete(e.pointerId)
      pinch = 0
    }
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return // a plain wheel keeps scrolling the page
      e.preventDefault()
      zoomBy(-e.deltaY * 0.01)
    }
    canvas.addEventListener('pointerdown', onDown)
    canvas.addEventListener('pointermove', onMove)
    canvas.addEventListener('pointerup', onUp)
    canvas.addEventListener('pointercancel', onUp)
    canvas.addEventListener('wheel', onWheel, { passive: false })

    const onLost = (e: Event) => {
      e.preventDefault()
      stopMotion()
      setStatus('context-lost')
    }
    canvas.addEventListener('webglcontextlost', onLost)
    const onVisibility = () => {
      visible = document.visibilityState === 'visible'
      if (visible) invalidate()
    }
    document.addEventListener('visibilitychange', onVisibility)
    const io = new IntersectionObserver(([entry]) => {
      visible = !!entry?.isIntersecting && document.visibilityState === 'visible'
      if (visible) invalidate()
    })
    io.observe(el)

    void (async () => {
      try {
        const [pos, sc, rot, col] = await Promise.all([urls.positions, urls.scales, urls.rotations, urls.colors].map((u) => fetchBinary(u, ac.signal)))
        if (disposed) return
        const splats = decodeSplats(new Uint16Array(pos!), new Uint8Array(sc!), new Uint8Array(rot!), new Uint8Array(col!), meta)
        const n = splats.count
        const rows = Math.ceil(n / ROW)
        const data = new Float32Array(ROW * 3 * rows * 4)
        for (let i = 0; i < n; i++) {
          const o = i * 12
          data[o] = splats.centers[i * 3]!
          data[o + 1] = splats.centers[i * 3 + 1]!
          data[o + 2] = splats.centers[i * 3 + 2]!
          data[o + 4] = splats.covariances[i * 6]!
          data[o + 5] = splats.covariances[i * 6 + 1]!
          data[o + 6] = splats.covariances[i * 6 + 2]!
          data[o + 7] = splats.covariances[i * 6 + 3]!
          data[o + 8] = splats.covariances[i * 6 + 4]!
          data[o + 9] = splats.covariances[i * 6 + 5]!
        }
        const colors = new Uint8Array(ROW * rows * 4)
        colors.set(splats.colors)
        const dataTex = new DataTexture(data, ROW * 3, rows, RGBAFormat, FloatType)
        const colorTex = new DataTexture(colors, ROW, rows, RGBAFormat, UnsignedByteType)
        for (const t of [dataTex, colorTex]) {
          t.minFilter = t.magFilter = NearestFilter
          t.generateMipmaps = false
          t.needsUpdate = true
        }
        const geo = new InstancedBufferGeometry()
        geo.setAttribute('corner', new Float32BufferAttribute([-2, -2, 2, -2, -2, 2, 2, 2], 2))
        geo.setIndex([0, 1, 2, 2, 1, 3])
        order = new Float32Array(n)
        for (let i = 0; i < n; i++) order[i] = i
        orderAttr = new InstancedBufferAttribute(order, 1)
        geo.setAttribute('splatIndex', orderAttr)
        geo.instanceCount = n
        const material = new RawShaderMaterial({
          glslVersion: GLSL3,
          vertexShader: VERTEX,
          fragmentShader: FRAGMENT,
          uniforms: { uData: { value: dataTex }, uColor: { value: colorTex }, uViewport: { value: viewport }, uFocal: { value: focal } },
          side: DoubleSide, // the screen-space axes can mirror the quad
          depthTest: false,
          depthWrite: false,
          transparent: true,
          blending: CustomBlending,
          blendSrc: OneFactor,
          blendDst: OneMinusSrcAlphaFactor,
          blendSrcAlpha: OneFactor,
          blendDstAlpha: OneMinusSrcAlphaFactor,
        })
        const mesh = new Mesh(geo, material)
        mesh.frustumCulled = false
        mesh.renderOrder = 1
        scene.add(mesh)
        disposables.push(geo, material, dataTex, colorTex)
        centers = splats.centers
        scratch = makeSortScratch(n)
        splatCount = n
        resize()
        render()
        setDrawn(n)
        setStatus('ready')
        emit()
      } catch (e) {
        if (disposed || (e instanceof DOMException && e.name === 'AbortError')) return
        latest.current.onError(e instanceof Error ? e.message : String(e))
      }
    })()

    return () => {
      disposed = true
      ac.abort()
      rig.current = null
      if (frame) cancelAnimationFrame(frame)
      ro.disconnect()
      io.disconnect()
      document.removeEventListener('visibilitychange', onVisibility)
      canvas.removeEventListener('pointerdown', onDown)
      canvas.removeEventListener('pointermove', onMove)
      canvas.removeEventListener('pointerup', onUp)
      canvas.removeEventListener('pointercancel', onUp)
      canvas.removeEventListener('wheel', onWheel)
      canvas.removeEventListener('webglcontextlost', onLost)
      for (const d of disposables) d.dispose()
      renderer.dispose()
      canvas.remove()
    }
    // The component is re-mounted per sample (key), so the inputs are fixed for its lifetime.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [generation])

  useEffect(() => {
    rig.current?.setMode(mode)
  }, [mode, status])

  return (
    <div
      ref={host}
      className="absolute inset-0"
      role="img"
      aria-label={label}
      data-testid="viewer"
      data-status={status}
      data-mode={mode}
      data-splats={drawn}
      data-painted={painted ?? ''}
    >
      {status === 'loading' && <p className="pointer-events-none absolute inset-0 flex animate-pulse items-center justify-center text-sm text-faint">{text.loading}</p>}
      {status === 'no-webgl' && (
        <p className="absolute inset-0 flex items-center justify-center p-6 text-center text-sm text-muted" data-testid="viewer-no-webgl">
          {text.noWebgl}
        </p>
      )}
      {status === 'context-lost' && (
        <div className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-3 bg-black/70 p-6 text-center text-sm text-muted">
          <p>{text.contextLost}</p>
          <button
            type="button"
            className="btn"
            onClick={() => {
              setStatus('loading')
              setGeneration((g) => g + 1)
            }}
          >
            {text.reload}
          </button>
        </div>
      )}
      {status === 'ready' && (
        <>
          <p className="pointer-events-none absolute left-2 top-2 rounded bg-black/55 px-2 py-1 text-[11px] text-white/85">{mode === 'walk' ? text.hintWalk : text.hintOverview}</p>
          <div className="absolute bottom-2 right-2 flex flex-col gap-1.5">
            <button type="button" className="btn h-11 w-11 bg-black/55 p-0 text-lg" aria-label={text.zoomIn} onClick={() => rig.current?.zoom(1)}>
              +
            </button>
            <button type="button" className="btn h-11 w-11 bg-black/55 p-0 text-lg" aria-label={text.zoomOut} onClick={() => rig.current?.zoom(-1)}>
              −
            </button>
          </div>
        </>
      )}
    </div>
  )
}
