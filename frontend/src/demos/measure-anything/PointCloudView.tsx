import { useEffect, useRef, useState } from 'react'
import {
  BufferAttribute,
  BufferGeometry,
  Color,
  Group,
  Line,
  LineBasicMaterial,
  LineLoop,
  Mesh,
  MeshBasicMaterial,
  PerspectiveCamera,
  Points,
  PointsMaterial,
  Scene,
  SphereGeometry,
  Vector3,
  WebGLRenderer,
} from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { fetchBinary } from '@/lib/assets'
import type { Vec3 } from './geometry'

export interface Shape3d {
  key: string
  points: Vec3[]
  closed: boolean
  active: boolean
  verified?: boolean
}

interface Rig {
  scene: Scene
  marks: Group
  render: () => void
  markerSize: number
}

// Camera frame (x right, y down, z forward) -> three.js (x right, y up, z towards the viewer).
const toThree = (p: ArrayLike<number>) => new Vector3(p[0]!, -p[1]!, -p[2]!)

const SRGB_TO_LINEAR = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
})

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b)
  return s[s.length >> 1] ?? 0
}

function disposeMarks(group: Group) {
  for (const child of [...group.children]) {
    group.remove(child)
    const obj = child as Mesh | Line
    obj.geometry.dispose()
    ;(obj.material as LineBasicMaterial | MeshBasicMaterial).dispose()
  }
}

/**
 * Point cloud of the RGB-D frame with the current measurements, drawn with three.js.
 * Renders on demand (no animation loop) and releases every GPU resource on unmount.
 */
export default function PointCloudView({
  pointsUrl,
  colorsUrl,
  count,
  shapes,
  label,
  text,
}: {
  pointsUrl: string
  colorsUrl: string
  count: number
  shapes: Shape3d[]
  label: string
  text: { loading: string; noWebgl: string; error: string }
}) {
  const host = useRef<HTMLDivElement>(null)
  const rig = useRef<Rig | null>(null)
  const [status, setStatus] = useState<'loading' | 'ready' | 'no-webgl' | 'error'>('loading')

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
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setClearColor(new Color('#050607'))
    const canvas = renderer.domElement
    canvas.dataset.testid = 'pointcloud-canvas'
    canvas.style.display = 'block'
    canvas.style.width = '100%'
    canvas.style.height = '100%'
    el.appendChild(canvas)

    const scene = new Scene()
    const camera = new PerspectiveCamera(50, 4 / 3, 0.05, 60)
    const controls = new OrbitControls(camera, canvas)
    controls.enableDamping = false
    controls.zoomToCursor = true
    const marks = new Group()
    scene.add(marks)
    const render = () => renderer.render(scene, camera)
    controls.addEventListener('change', render)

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

    const geometry = new BufferGeometry()
    const material = new PointsMaterial({ size: 0.012, sizeAttenuation: true, vertexColors: true })
    const cloud = new Points(geometry, material)
    cloud.frustumCulled = false
    scene.add(cloud)
    rig.current = { scene, marks, render, markerSize: 0.012 }

    Promise.all([fetchBinary(pointsUrl, ac.signal), fetchBinary(colorsUrl, ac.signal)])
      .then(([pb, cb]) => {
        const xyz = new Float32Array(pb)
        const rgb = new Uint8Array(cb)
        if (xyz.length !== count * 3 || rgb.length !== count * 3) throw new Error('point cloud size does not match the manifest')
        const pos = new Float32Array(xyz.length)
        const col = new Float32Array(rgb.length)
        const depths: number[] = []
        for (let i = 0; i < count; i++) {
          pos[3 * i] = xyz[3 * i]!
          pos[3 * i + 1] = -xyz[3 * i + 1]!
          pos[3 * i + 2] = -xyz[3 * i + 2]!
          if (i % 16 === 0) depths.push(xyz[3 * i + 2]!)
        }
        for (let i = 0; i < rgb.length; i++) col[i] = SRGB_TO_LINEAR[rgb[i]!]!
        geometry.setAttribute('position', new BufferAttribute(pos, 3))
        geometry.setAttribute('color', new BufferAttribute(col, 3))
        // Start a little to the side of where the real camera stood, looking at the scene.
        const d = median(depths) || 1
        camera.position.set(0.3 * d, 0.28 * d, 0.22 * d)
        controls.target.set(0, 0, -d)
        controls.update()
        if (rig.current) rig.current.markerSize = Math.max(0.008, d * 0.011)
        resize()
        setStatus('ready')
      })
      .catch((e: unknown) => {
        if (!ac.signal.aborted) setStatus(e instanceof Error && e.name === 'AbortError' ? 'loading' : 'error')
      })

    return () => {
      ac.abort()
      ro.disconnect()
      controls.removeEventListener('change', render)
      controls.dispose()
      disposeMarks(marks)
      geometry.dispose()
      material.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      canvas.remove()
      rig.current = null
    }
  }, [pointsUrl, colorsUrl, count])

  // Measurements: rebuilt whenever they change, so the 3-D view mirrors the photo.
  useEffect(() => {
    const r = rig.current
    if (!r || status !== 'ready') return
    disposeMarks(r.marks)
    for (const s of shapes) {
      const color = new Color(s.verified ? '#4ade80' : s.active ? '#22d3ee' : '#7dd3fc')
      const pts = s.points.map(toThree)
      for (const p of pts) {
        const dot = new Mesh(new SphereGeometry(r.markerSize, 16, 12), new MeshBasicMaterial({ color, depthTest: false }))
        dot.position.copy(p)
        dot.renderOrder = 11
        r.marks.add(dot)
      }
      if (pts.length >= 2) {
        const geo = new BufferGeometry().setFromPoints(pts)
        const mat = new LineBasicMaterial({ color, depthTest: false })
        const line = s.closed && pts.length >= 3 ? new LineLoop(geo, mat) : new Line(geo, mat)
        line.renderOrder = 10
        r.marks.add(line)
      }
    }
    r.render()
  }, [shapes, status])

  return (
    <div className="stage mx-auto w-full" style={{ aspectRatio: '4 / 3', maxHeight: '70dvh', maxWidth: 'calc(70dvh * 4 / 3)' }}>
      <div ref={host} role="img" aria-label={label} className="absolute inset-0 touch-none" data-testid="pointcloud" data-status={status} data-shapes={shapes.length} />
      {status !== 'ready' && (
        <p role={status === 'loading' ? 'status' : 'alert'} className="absolute inset-0 flex items-center justify-center px-6 text-center text-sm text-muted" data-testid={`pointcloud-${status}`}>
          {status === 'loading' ? text.loading : status === 'no-webgl' ? text.noWebgl : text.error}
        </p>
      )}
    </div>
  )
}
