import { useEffect, useRef, useState } from 'react'
import {
  BufferAttribute,
  BufferGeometry,
  Color,
  DirectionalLight,
  DoubleSide,
  HemisphereLight,
  type Material,
  Mesh,
  MeshBasicMaterial,
  MeshNormalMaterial,
  MeshStandardMaterial,
  PerspectiveCamera,
  Points,
  PointsMaterial,
  Scene,
  type Texture,
  Vector3,
  WebGLRenderer,
  WebGLRenderTarget,
} from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { fetchBinary } from '@/lib/assets'
import {
  boundingRadius,
  decodePoints,
  frameDistance,
  lightDirection,
  orbitPosition,
  paintedFraction,
  viewModeConfig,
  type Vec3,
  type ViewMode,
} from './viewer-logic'

const FOV = 35
const PROBE = 48

const SRGB_TO_LINEAR = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
})

type Status = 'loading' | 'ready' | 'no-webgl' | 'context-lost'

interface Rig {
  setMode: (mode: ViewMode) => void
  setAutoRotate: (on: boolean) => void
  setLight: (azimuthDeg: number) => void
  resetView: () => void
  zoom: (factor: number) => void
}

export interface ViewerText {
  loading: string
  noWebgl: string
  contextLost: string
  reload: string
  zoomIn: string
  zoomOut: string
  gestureHint: string
}

/**
 * GLB viewer on plain three.js (no CDN assets, no extra decoders).
 * - renders on demand; an animation loop runs only while auto-rotating, and stops when the
 *   tab is hidden or the canvas is scrolled out of view
 * - plain mouse wheel keeps scrolling the page; Ctrl/⌘ + wheel, pinch and the +/− buttons zoom
 * - every GPU resource is released on unmount (the component is re-mounted per sample)
 */
export default function Viewer3D({
  glbUrl,
  pointsUrl,
  colorsUrl,
  pointCount,
  pointHalfExtent,
  inputView,
  mode,
  autoRotate,
  lightAzimuth,
  resetSignal,
  label,
  text,
  onError,
}: {
  glbUrl: string
  pointsUrl: string
  colorsUrl: string
  pointCount: number
  pointHalfExtent: number
  inputView: { azimuthDeg: number; elevationDeg: number }
  mode: ViewMode
  autoRotate: boolean
  lightAzimuth: number
  resetSignal: number
  label: string
  text: ViewerText
  onError: (detail: string) => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const rig = useRef<Rig | null>(null)
  const [status, setStatus] = useState<Status>('loading')
  const [loaded, setLoaded] = useState<{ vertices: number; faces: number } | null>(null)
  const [painted, setPainted] = useState<number | null>(null)
  const [generation, setGeneration] = useState(0) // bump to rebuild after a lost context
  const latest = useRef({ mode, autoRotate, lightAzimuth, inputView, onError })
  useEffect(() => {
    latest.current = { mode, autoRotate, lightAzimuth, inputView, onError }
  })

  useEffect(() => {
    const el = host.current
    if (!el) return
    let renderer: WebGLRenderer
    try {
      renderer = new WebGLRenderer({ antialias: true, powerPreference: 'low-power' })
    } catch {
      queueMicrotask(() => setStatus('no-webgl')) // no WebGL on this device/browser
      return
    }
    const ac = new AbortController()
    let disposed = false
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    const clearColor = new Color('#050607') // the stage colour
    renderer.setClearColor(clearColor, 1)
    const canvas = renderer.domElement
    canvas.dataset.testid = 'viewer-canvas'
    canvas.style.display = 'block'
    canvas.style.width = '100%'
    canvas.style.height = '100%'
    canvas.style.touchAction = 'none'
    el.appendChild(canvas)

    const scene = new Scene()
    const camera = new PerspectiveCamera(FOV, 1, 0.01, 50)
    const hemi = new HemisphereLight(0xffffff, 0x3a3f47, 1.5)
    const sun = new DirectionalLight(0xffffff, 1.9)
    scene.add(hemi, sun)

    // Plain wheel must keep scrolling the page: stop OrbitControls from seeing it.
    const wheelGate = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey && !document.fullscreenElement) e.stopImmediatePropagation()
    }
    canvas.addEventListener('wheel', wheelGate, { capture: true })
    const controls = new OrbitControls(camera, canvas)
    controls.enableDamping = false
    controls.autoRotateSpeed = 2.4

    const owned: Array<{ dispose: () => void }> = []
    const probeTarget = new WebGLRenderTarget(PROBE, PROBE)
    owned.push(probeTarget)

    let visible = true
    let raf = 0
    let inFrame = false
    let ready = false
    const render = () => renderer.render(scene, camera)
    const running = () => ready && controls.autoRotate && visible && !document.hidden
    const frame = () => {
      raf = 0
      if (disposed || !running()) return
      inFrame = true
      controls.update()
      inFrame = false
      render()
      raf = requestAnimationFrame(frame)
    }
    const kick = () => {
      if (!raf && running()) raf = requestAnimationFrame(frame)
    }
    const onChange = () => {
      if (!inFrame) render()
    }
    controls.addEventListener('change', onChange)
    const io = new IntersectionObserver((entries) => {
      visible = entries.some((e) => e.isIntersecting)
      kick()
    })
    io.observe(el)
    document.addEventListener('visibilitychange', kick)

    /** Render a tiny off-screen copy and report how much of it is not background. */
    const probe = () => {
      if (disposed) return
      renderer.setRenderTarget(probeTarget)
      renderer.setClearColor(0x000000, 0) // transparent, so "drawn" = alpha > 0
      render()
      const px = new Uint8Array(PROBE * PROBE * 4)
      renderer.readRenderTargetPixels(probeTarget, 0, 0, PROBE, PROBE, px)
      renderer.setRenderTarget(null)
      renderer.setClearColor(clearColor, 1)
      render()
      setPainted(Math.round(paintedFraction(px) * 1000) / 1000)
    }

    const resize = () => {
      const w = el.clientWidth
      const h = el.clientHeight
      if (w === 0 || h === 0) return
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      render()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(el)

    const onLost = (e: Event) => {
      e.preventDefault()
      ready = false
      setStatus('context-lost')
    }
    canvas.addEventListener('webglcontextlost', onLost)

    ;(async () => {
      const gltf = await new GLTFLoader().parseAsync(await fetchBinary(glbUrl, ac.signal), '')
      let mesh: Mesh | undefined
      gltf.scene.traverse((o) => {
        if (!mesh && (o as Mesh).isMesh) mesh = o as Mesh
      })
      if (!mesh) throw new Error('the model file contains no mesh')
      const geometry = mesh.geometry
      const textured = mesh.material as MeshStandardMaterial
      owned.push(geometry, textured)
      const map: Texture | null = textured.map
      if (map) {
        owned.push(map)
        const bitmap = map.image as { close?: () => void } | undefined
        if (bitmap?.close) owned.push({ dispose: () => bitmap.close?.() })
      }
      if (disposed) return
      const materials: Record<'textured' | 'clay' | 'wire' | 'normal', Material> = {
        textured,
        clay: new MeshStandardMaterial({ color: 0xcfcdc8, roughness: 0.9, metalness: 0, side: DoubleSide }),
        wire: new MeshBasicMaterial({ color: 0x7dd3fc, wireframe: true }),
        normal: new MeshNormalMaterial({ side: DoubleSide }),
      }
      owned.push(materials.clay, materials.wire, materials.normal)
      scene.add(mesh)

      geometry.computeBoundingBox()
      const bb = geometry.boundingBox!
      const { center, radius } = boundingRadius(bb.min.toArray() as Vec3, bb.max.toArray() as Vec3)
      controls.target.set(...center)
      controls.minDistance = radius * 0.6
      controls.maxDistance = radius * 8
      const resetView = () => {
        const d = frameDistance(radius, FOV, camera.aspect)
        const v = latest.current.inputView
        camera.position.set(...orbitPosition(center, d, v.azimuthDeg, v.elevationDeg))
        controls.target.set(...center)
        controls.update()
        render()
      }

      let cloud: Points | null = null
      let cloudLoading: Promise<void> | null = null
      const ensureCloud = () => {
        cloudLoading ??= (async () => {
          const [pb, cb] = await Promise.all([fetchBinary(pointsUrl, ac.signal), fetchBinary(colorsUrl, ac.signal)])
          const q = new Int16Array(pb)
          const rgb = new Uint8Array(cb)
          if (q.length !== pointCount * 3 || rgb.length !== pointCount * 3) throw new Error('point cloud size does not match the manifest')
          const col = new Float32Array(rgb.length)
          for (let i = 0; i < rgb.length; i++) col[i] = SRGB_TO_LINEAR[rgb[i]!]!
          const g = new BufferGeometry()
          g.setAttribute('position', new BufferAttribute(decodePoints(q, pointHalfExtent), 3))
          g.setAttribute('color', new BufferAttribute(col, 3))
          const m = new PointsMaterial({ size: radius * 0.012, sizeAttenuation: true, vertexColors: true })
          owned.push(g, m)
          if (disposed) return
          cloud = new Points(g, m)
          cloud.visible = false
          scene.add(cloud)
        })()
        return cloudLoading
      }

      let current: ViewMode | null = null
      const setMode = (next: ViewMode) => {
        current = next
        const cfg = viewModeConfig(next)
        const apply = () => {
          if (disposed || current !== next) return
          mesh!.visible = cfg.object === 'mesh'
          if (cfg.object === 'mesh') mesh!.material = materials[cfg.material]
          if (cloud) cloud.visible = cfg.object === 'points'
          el.dataset.mode = next
          probe()
        }
        if (cfg.object === 'points') ensureCloud().then(apply, fail)
        else apply()
      }

      rig.current = {
        setMode,
        setAutoRotate: (on) => {
          controls.autoRotate = on
          kick()
        },
        setLight: (az) => {
          sun.position.copy(new Vector3(...lightDirection(az)).multiplyScalar(4))
          render()
        },
        resetView,
        zoom: (factor) => {
          const offset = camera.position.clone().sub(controls.target)
          const d = Math.min(controls.maxDistance, Math.max(controls.minDistance, offset.length() * factor))
          camera.position.copy(controls.target).add(offset.setLength(d))
          controls.update()
          render()
        },
      }
      ready = true
      resize()
      resetView()
      rig.current.setLight(latest.current.lightAzimuth)
      rig.current.setAutoRotate(latest.current.autoRotate)
      setLoaded({ vertices: geometry.getAttribute('position').count, faces: (geometry.index?.count ?? 0) / 3 })
      setStatus('ready')
      setMode(latest.current.mode)
    })().catch((e: unknown) => fail(e))

    function fail(e: unknown) {
      if (disposed || ac.signal.aborted) return
      latest.current.onError(e instanceof Error ? e.message : String(e))
    }

    return () => {
      disposed = true
      ac.abort()
      if (raf) cancelAnimationFrame(raf)
      io.disconnect()
      ro.disconnect()
      document.removeEventListener('visibilitychange', kick)
      canvas.removeEventListener('webglcontextlost', onLost)
      canvas.removeEventListener('wheel', wheelGate, { capture: true })
      controls.removeEventListener('change', onChange)
      controls.dispose()
      for (const o of owned) o.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      canvas.remove()
      rig.current = null
    }
  }, [glbUrl, pointsUrl, colorsUrl, pointCount, pointHalfExtent, generation])

  useEffect(() => {
    if (status === 'ready') rig.current?.setMode(mode)
  }, [mode, status])
  useEffect(() => {
    if (status === 'ready') rig.current?.setAutoRotate(autoRotate)
  }, [autoRotate, status])
  useEffect(() => {
    if (status === 'ready') rig.current?.setLight(lightAzimuth)
  }, [lightAzimuth, status])
  useEffect(() => {
    if (status === 'ready' && resetSignal > 0) rig.current?.resetView()
  }, [resetSignal, status])

  const zoomBtn = 'btn !min-h-11 !w-11 !px-0 bg-ink/80 backdrop-blur'
  return (
    <>
      <div
        ref={host}
        role="img"
        aria-label={label}
        className="absolute inset-0"
        data-testid="viewer"
        data-status={status}
        data-vertices={loaded?.vertices}
        data-faces={loaded?.faces}
        data-painted={painted ?? undefined}
        data-autorotate={autoRotate}
      />
      {status === 'ready' ? (
        <>
          <p className="pointer-events-none absolute bottom-2 left-3 right-28 text-xs text-faint">{text.gestureHint}</p>
          <div className="absolute bottom-2 right-2 flex gap-1">
            <button type="button" aria-label={text.zoomOut} className={zoomBtn} onClick={() => rig.current?.zoom(1.25)}>
              −
            </button>
            <button type="button" aria-label={text.zoomIn} className={zoomBtn} onClick={() => rig.current?.zoom(0.8)}>
              +
            </button>
          </div>
        </>
      ) : (
        <div
          role={status === 'loading' ? 'status' : 'alert'}
          className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[#050607] px-6 text-center text-sm text-muted"
          data-testid={`viewer-${status}`}
        >
          <p className={status === 'loading' ? 'animate-pulse' : ''}>
            {status === 'loading' ? text.loading : status === 'no-webgl' ? text.noWebgl : text.contextLost}
          </p>
          {status === 'context-lost' && (
            <button
              type="button"
              className="btn"
              onClick={() => {
                setStatus('loading')
                setLoaded(null)
                setGeneration((n) => n + 1)
              }}
            >
              {text.reload}
            </button>
          )}
        </div>
      )}
    </>
  )
}
