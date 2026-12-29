import { useEffect, useRef, useState } from 'react'
import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  DirectionalLight,
  HemisphereLight,
  InstancedMesh,
  LineBasicMaterial,
  LineSegments,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  SRGBColorSpace,
  WebGLRenderer,
} from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { cellColor } from './fill'

interface Rig {
  columns: InstancedMesh
  truth: LineSegments
  limitFrame: LineSegments
  render: () => void
}

type Status = 'loading' | 'ready' | 'no-webgl'

const EDGES = [0, 1, 1, 3, 3, 2, 2, 0, 4, 5, 5, 7, 7, 6, 6, 4, 0, 4, 1, 5, 2, 6, 3, 7]

/** 12 edges of a box given its 8 corners (index bit 0: x, bit 1: y, bit 2: z) as line-segment vertices. */
function boxEdges(corner: (i: number) => [number, number, number]): number[] {
  const out: number[] = []
  for (const i of EDGES) out.push(...corner(i))
  return out
}

/**
 * The measured height map as columns inside the load space, drawn with three.js.
 * Container frame (x length, y width, z up) → three.js (x, z, −y), centred on the floor.
 * Renders on demand and releases every GPU resource on unmount.
 */
export default function Volume3D({
  height,
  nx,
  ny,
  cell,
  length,
  width,
  limit,
  maxLimit,
  threshold,
  truthBoxes,
  showTruth,
  label,
  text,
}: {
  height: Uint16Array
  nx: number
  ny: number
  cell: number
  length: number
  width: number
  limit: number
  maxLimit: number
  threshold: number
  truthBoxes: number[][]
  showTruth: boolean
  label: string
  text: { loading: string; noWebgl: string }
}) {
  const host = useRef<HTMLDivElement>(null)
  const rig = useRef<Rig | null>(null)
  const [status, setStatus] = useState<Status>('loading')

  useEffect(() => {
    const el = host.current
    if (!el) return
    let renderer: WebGLRenderer
    try {
      renderer = new WebGLRenderer({ antialias: true, powerPreference: 'low-power' })
    } catch {
      queueMicrotask(() => setStatus('no-webgl'))
      return
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setClearColor(new Color('#050607'))
    const canvas = renderer.domElement
    canvas.dataset.testid = 'volume3d-canvas'
    canvas.style.display = 'block'
    canvas.style.width = '100%'
    canvas.style.height = '100%'
    el.appendChild(canvas)

    const scene = new Scene()
    scene.add(new HemisphereLight(0xffffff, 0x30343a, 1.5))
    const sun = new DirectionalLight(0xffffff, 1.6)
    sun.position.set(-1.5, 3, 2.2)
    scene.add(sun)

    const size = Math.max(length, width, maxLimit)
    const camera = new PerspectiveCamera(38, 4 / 3, 0.05, 60)
    camera.position.set(-0.55 * size, 0.95 * size + maxLimit * 0.4, 1.55 * size)
    const controls = new OrbitControls(camera, canvas)
    controls.enableDamping = false
    controls.target.set(0, maxLimit * 0.35, 0)
    controls.maxPolarAngle = Math.PI / 2 - 0.02
    controls.minDistance = size * 0.6
    controls.maxDistance = size * 5
    controls.update()
    const render = () => renderer.render(scene, camera)
    controls.addEventListener('change', render)

    // floor
    const floorGeo = new PlaneGeometry(length, width)
    const floorMat = new MeshBasicMaterial({ color: new Color('#0f5560') })
    const floor = new Mesh(floorGeo, floorMat)
    floor.rotation.x = -Math.PI / 2
    floor.position.y = -0.002
    scene.add(floor)

    // columns: one unit cube per cell, scaled/coloured in the update effect
    const cubeGeo = new BoxGeometry(1, 1, 1)
    const cubeMat = new MeshLambertMaterial()
    const columns = new InstancedMesh(cubeGeo, cubeMat, nx * ny)
    columns.frustumCulled = false
    scene.add(columns)

    // load space: floor outline (solid) and the limit frame (moves with the slider)
    const toThree = (x: number, y: number, z: number): [number, number, number] => [x - length / 2, z, -(y - width / 2)]
    const frameGeo = new BufferGeometry()
    const frameMat = new LineBasicMaterial({ color: new Color('#22d3ee'), transparent: true, opacity: 0.9 })
    const limitFrame = new LineSegments(frameGeo, frameMat)
    limitFrame.frustumCulled = false
    scene.add(limitFrame)

    // ground truth: the edges of every box that was placed in the simulation
    const truthPos: number[] = []
    for (const [cx, cy, yaw, l, w, z0, z1] of truthBoxes as Array<[number, number, number, number, number, number, number]>) {
      const c = Math.cos(yaw)
      const s = Math.sin(yaw)
      truthPos.push(
        ...boxEdges((i) => {
          const lx = (i & 1 ? 0.5 : -0.5) * l
          const ly = (i & 2 ? 0.5 : -0.5) * w
          return toThree(cx + lx * c - ly * s, cy + lx * s + ly * c, i & 4 ? z1 : z0)
        }),
      )
    }
    const truthGeo = new BufferGeometry()
    truthGeo.setAttribute('position', new BufferAttribute(new Float32Array(truthPos), 3))
    const truthMat = new LineBasicMaterial({ color: new Color('#ffffff'), depthTest: false, transparent: true, opacity: 0.85 })
    const truth = new LineSegments(truthGeo, truthMat)
    truth.renderOrder = 5
    truth.frustumCulled = false
    truth.visible = false
    scene.add(truth)

    const resize = () => {
      const cw = el.clientWidth
      const ch = el.clientHeight
      if (cw === 0 || ch === 0) return
      renderer.setSize(cw, ch, false)
      camera.aspect = cw / ch
      camera.updateProjectionMatrix()
      render()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(el)
    rig.current = { columns, truth, limitFrame, render }
    resize()
    queueMicrotask(() => setStatus('ready'))

    return () => {
      ro.disconnect()
      controls.removeEventListener('change', render)
      controls.dispose()
      for (const g of [floorGeo, cubeGeo, frameGeo, truthGeo]) g.dispose()
      for (const m of [floorMat, cubeMat, frameMat, truthMat]) m.dispose()
      columns.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      canvas.remove()
      rig.current = null
    }
  }, [nx, ny, length, width, maxLimit, truthBoxes])

  // heights, colours and the limit frame follow the controls
  useEffect(() => {
    const r = rig.current
    if (!r || status !== 'ready') return
    const m = new Matrix4()
    const color = new Color()
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i
        const hm = height[k]! / 1000
        const shown = hm > threshold ? hm : 0
        m.makeScale(shown > 0 ? cell : 0, Math.max(shown, 1e-6), shown > 0 ? cell : 0) // free cells: hidden, the floor shows
        m.setPosition((i + 0.5) * cell - length / 2, shown / 2, -((j + 0.5) * cell - width / 2))
        r.columns.setMatrixAt(k, m)
        const [cr, cg, cb] = cellColor(hm, threshold, limit)
        r.columns.setColorAt(k, color.setRGB(cr / 255, cg / 255, cb / 255, SRGBColorSpace))
      }
    }
    r.columns.instanceMatrix.needsUpdate = true
    if (r.columns.instanceColor) r.columns.instanceColor.needsUpdate = true
    const toThree = (x: number, y: number, z: number): [number, number, number] => [x - length / 2, z, -(y - width / 2)]
    const frame = boxEdges((i) => toThree(i & 1 ? length : 0, i & 2 ? width : 0, i & 4 ? limit : 0))
    r.limitFrame.geometry.setAttribute('position', new BufferAttribute(new Float32Array(frame), 3))
    r.truth.visible = showTruth
    r.render()
  }, [status, height, nx, ny, cell, length, width, limit, threshold, showTruth])

  return (
    <div className="stage relative mx-auto w-full" style={{ aspectRatio: '4 / 3', maxHeight: '70dvh', maxWidth: 'calc(70dvh * 4 / 3)' }}>
      <div ref={host} role="img" aria-label={label} className="absolute inset-0 touch-none" data-testid="volume3d" data-status={status} data-truth={showTruth ? 'on' : 'off'} />
      {status !== 'ready' && (
        <p role={status === 'loading' ? 'status' : 'alert'} className="absolute inset-0 flex items-center justify-center px-6 text-center text-sm text-muted" data-testid={`volume3d-${status}`}>
          {status === 'loading' ? text.loading : text.noWebgl}
        </p>
      )}
    </div>
  )
}
