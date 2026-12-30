import { useEffect, useRef, useState } from 'react'
import {
  type BufferGeometry,
  Color,
  DirectionalLight,
  EdgesGeometry,
  HemisphereLight,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshStandardMaterial,
  PerspectiveCamera,
  Scene,
  WebGLRenderer,
  WebGLRenderTarget,
} from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js'
import { fetchBinary } from '@/lib/assets'
import { boundingRadius, frameDistance, orbitPosition, paintedFraction, type Vec3 } from './logic'

const FOV = 32
const PROBE = 48
/** Faces meeting at less than this angle are shaded as one smooth surface; sharper ones get an edge line. */
const CREASE_DEG = 42

type Status = 'loading' | 'ready' | 'no-webgl' | 'context-lost'

interface Shape {
  solid: BufferGeometry
  edges: BufferGeometry
  triangles: number
}

interface Rig {
  show: (url: string) => void
  preload: (urls: string[]) => void
  setAutoRotate: (on: boolean) => void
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
 * Viewer for the CAD meshes (GLB with positions and indices only) on plain three.js.
 * - one camera framed on `frame` (the box around every step and variant), so switching the
 *   model never moves the view; loaded models are kept, so going back is instant
 * - shading normals and the dark feature-edge lines are computed here from the triangles
 * - renders on demand; an animation loop runs only while auto-rotating, and stops when the
 *   tab is hidden or the canvas is scrolled out of view
 * - plain mouse wheel keeps scrolling the page; Ctrl/⌘ + wheel, pinch and the +/− buttons zoom
 * - every GPU resource is released on unmount (the component is re-mounted per sample)
 */
export default function CadViewer({
  url,
  preload,
  frame,
  view,
  autoRotate,
  resetSignal,
  label,
  text,
  onError,
}: {
  url: string
  /** Other models to fetch in the background (the steps of a replay). */
  preload: string[]
  frame: { min: Vec3; max: Vec3 }
  view: { azimuthDeg: number; elevationDeg: number }
  autoRotate: boolean
  resetSignal: number
  label: string
  text: ViewerText
  onError: (detail: string) => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const rig = useRef<Rig | null>(null)
  const [status, setStatus] = useState<Status>('loading')
  const [shown, setShown] = useState<{ url: string; triangles: number } | null>(null)
  const [painted, setPainted] = useState<number | null>(null)
  const [generation, setGeneration] = useState(0) // bump to rebuild after a lost context
  const latest = useRef({ url, autoRotate, view, onError })
  useEffect(() => {
    latest.current = { url, autoRotate, view, onError }
  })
  const { min, max } = frame
  const [x0, y0, z0] = min
  const [x1, y1, z1] = max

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

    const { center, radius } = boundingRadius([x0, y0, z0], [x1, y1, z1])
    const scene = new Scene()
    const camera = new PerspectiveCamera(FOV, 1, radius * 0.02, radius * 40)
    const hemi = new HemisphereLight(0xffffff, 0x2a3038, 1.25)
    const key = new DirectionalLight(0xffffff, 2.1)
    const fill = new DirectionalLight(0xbfd9ff, 0.7)
    key.position.set(0.6, 1.0, 0.8)
    fill.position.set(-0.8, 0.3, -0.5)
    scene.add(hemi, key, fill)

    const solidMaterial = new MeshStandardMaterial({ color: 0xb9c4d0, roughness: 0.62, metalness: 0.12 })
    const edgeMaterial = new LineBasicMaterial({ color: 0x0d1420 })
    const mesh = new Mesh<BufferGeometry, MeshStandardMaterial>(undefined, solidMaterial)
    const lines = new LineSegments<BufferGeometry, LineBasicMaterial>(undefined, edgeMaterial)
    // draw the faces a hair behind their own edge lines
    solidMaterial.polygonOffset = true
    solidMaterial.polygonOffsetFactor = 1
    solidMaterial.polygonOffsetUnits = 1
    mesh.visible = false
    lines.visible = false
    scene.add(mesh, lines)

    // Plain wheel must keep scrolling the page: stop OrbitControls from seeing it.
    const wheelGate = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey && !document.fullscreenElement) e.stopImmediatePropagation()
    }
    canvas.addEventListener('wheel', wheelGate, { capture: true })
    const controls = new OrbitControls(camera, canvas)
    controls.enableDamping = false
    controls.autoRotateSpeed = 2.4
    controls.target.set(...center)
    controls.minDistance = radius * 0.5
    controls.maxDistance = radius * 8

    const probeTarget = new WebGLRenderTarget(PROBE, PROBE)
    const shapes = new Map<string, Promise<Shape>>()
    const built: Shape[] = []

    let visible = true
    let raf = 0
    let inFrame = false
    let ready = false
    const render = () => renderer.render(scene, camera)
    const running = () => ready && controls.autoRotate && visible && !document.hidden
    const tick = () => {
      raf = 0
      if (disposed || !running()) return
      inFrame = true
      controls.update()
      inFrame = false
      render()
      raf = requestAnimationFrame(tick)
    }
    const kick = () => {
      if (!raf && running()) raf = requestAnimationFrame(tick)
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

    const resetView = () => {
      const d = frameDistance(radius, FOV, camera.aspect)
      const v = latest.current.view
      camera.position.set(...orbitPosition(center, d, v.azimuthDeg, v.elevationDeg))
      controls.target.set(...center)
      controls.update()
      render()
    }
    let sized = false
    const resize = () => {
      const w = el.clientWidth
      const h = el.clientHeight
      if (w === 0 || h === 0) return
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      if (!sized) {
        sized = true
        resetView() // the first frame the canvas has a size
      } else render()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(el)

    const onLost = (e: Event) => {
      e.preventDefault()
      ready = false
      setStatus('context-lost')
    }
    canvas.addEventListener('webglcontextlost', onLost)

    const load = (u: string): Promise<Shape> => {
      let p = shapes.get(u)
      if (!p) {
        p = (async () => {
          const gltf = await new GLTFLoader().parseAsync(await fetchBinary(u, ac.signal), '')
          let source: Mesh | undefined
          gltf.scene.traverse((o) => {
            if (!source && (o as Mesh).isMesh) source = o as Mesh
          })
          if (!source) throw new Error('the model file contains no mesh')
          const raw = source.geometry
          const loaderMaterial = source.material as MeshStandardMaterial
          const triangles = (raw.index?.count ?? raw.getAttribute('position').count) / 3
          const shape: Shape = { solid: toCreasedNormals(raw, (CREASE_DEG * Math.PI) / 180), edges: new EdgesGeometry(raw, CREASE_DEG), triangles }
          raw.dispose()
          loaderMaterial.dispose()
          if (disposed) {
            shape.solid.dispose()
            shape.edges.dispose()
          } else built.push(shape)
          return shape
        })()
        shapes.set(u, p)
        p.catch(() => shapes.delete(u)) // a failed download can be tried again
      }
      return p
    }

    let wanted = ''
    const show = (u: string) => {
      wanted = u
      load(u).then((shape) => {
        if (disposed || wanted !== u) return
        mesh.geometry = shape.solid
        lines.geometry = shape.edges
        mesh.visible = true
        lines.visible = true
        ready = true
        setStatus('ready')
        setShown({ url: u, triangles: shape.triangles })
        probe()
        kick()
      }, fail)
    }

    function fail(e: unknown) {
      if (disposed || ac.signal.aborted) return
      latest.current.onError(e instanceof Error ? e.message : String(e))
    }

    rig.current = {
      show,
      preload: (urls) => {
        for (const u of urls) load(u).catch(() => undefined) // shown models report their own errors
      },
      setAutoRotate: (on) => {
        controls.autoRotate = on
        kick()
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
    resize()
    rig.current.setAutoRotate(latest.current.autoRotate)
    show(latest.current.url)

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
      for (const s of built) {
        s.solid.dispose()
        s.edges.dispose()
      }
      solidMaterial.dispose()
      edgeMaterial.dispose()
      probeTarget.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      canvas.remove()
      rig.current = null
    }
  }, [x0, y0, z0, x1, y1, z1, generation])

  useEffect(() => {
    rig.current?.show(url)
  }, [url])
  const preloadKey = preload.join('|')
  useEffect(() => {
    if (status === 'ready' && preloadKey) rig.current?.preload(preloadKey.split('|'))
  }, [preloadKey, status])
  useEffect(() => {
    rig.current?.setAutoRotate(autoRotate)
  }, [autoRotate, status])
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
        data-url={shown?.url}
        data-triangles={shown?.triangles}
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
          <p className={status === 'loading' ? 'animate-pulse' : ''}>{status === 'loading' ? text.loading : status === 'no-webgl' ? text.noWebgl : text.contextLost}</p>
          {status === 'context-lost' && (
            <button
              type="button"
              className="btn"
              onClick={() => {
                setStatus('loading')
                setShown(null)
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
