import { useEffect, useRef, useState } from 'react'
import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  EdgesGeometry,
  Group,
  HemisphereLight,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshStandardMaterial,
  type Object3D,
  PerspectiveCamera,
  Points,
  PointsMaterial,
  Scene,
  SphereGeometry,
  Vector3,
  WebGLRenderer,
  WebGLRenderTarget,
} from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { fetchBinary } from '@/lib/assets'
import { decodePoints, frameAt, graspEndpoints, groupPoints, liftedAt, POSE_STRIDE, samplePose, type Vec3 } from './replay-logic'
import type { SampleData } from './types'

const FOV = 35
const PROBE = 48
const TARGET: Vec3 = [0.38, 0, 0.1] // world: the middle of the work cell
const VIEW_DIR: Vec3 = [1.0, -0.62, 0.62] // world direction from the target to the camera
const RADIUS = 0.78 // world radius that must stay in view

const SRGB_TO_LINEAR = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
})

type Status = 'loading' | 'ready' | 'no-webgl' | 'context-lost'

export interface SceneRig {
  zoom: (factor: number) => void
  resetView: () => void
}

interface Rig extends SceneRig {
  setTime: (t: number) => void
  setCloud: (on: boolean) => void
  setDetections: (on: boolean, selected: number | null) => void
}

export interface SceneText {
  loading: string
  noWebgl: string
  contextLost: string
  reload: string
}

/** World (z up) → three.js (y up). */
const toThree = (p: Vec3): Vec3 => [p[0], p[2], -p[1]]

/**
 * Replays the recorded simulation with plain three.js: every frame it only copies recorded
 * poses onto the meshes — there is no physics in the browser.
 * - renders on demand (when the time, the camera or an overlay changes)
 * - plain mouse wheel keeps scrolling the page; Ctrl/⌘ + wheel and pinch zoom
 * - every GPU resource is released on unmount (the component is re-mounted per sample)
 */
export default function Scene3D({
  data,
  robotUrl,
  posesUrl,
  timesUrl,
  pointsUrl,
  pointColorsUrl,
  pointLabelsUrl,
  time,
  showCloud,
  showDetections,
  selectedDetection,
  label,
  text,
  onRig,
  onError,
}: {
  data: SampleData
  robotUrl: string
  posesUrl: string
  timesUrl: string
  pointsUrl: string
  pointColorsUrl: string
  pointLabelsUrl: string
  time: number
  showCloud: boolean
  showDetections: boolean
  selectedDetection: number | null
  label: string
  text: SceneText
  onRig: (rig: SceneRig | null) => void
  onError: (detail: string) => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const rig = useRef<Rig | null>(null)
  const [status, setStatus] = useState<Status>('loading')
  const [generation, setGeneration] = useState(0) // bump to rebuild after a lost context
  const latest = useRef({ time, showCloud, showDetections, selectedDetection, onError, onRig })
  useEffect(() => {
    latest.current = { time, showCloud, showDetections, selectedDetection, onError, onRig }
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
    const clearColor = new Color('#0b0d10')
    renderer.setClearColor(clearColor, 1)
    const canvas = renderer.domElement
    canvas.dataset.testid = 'scene-canvas'
    canvas.style.display = 'block'
    canvas.style.width = '100%'
    canvas.style.height = '100%'
    canvas.style.touchAction = 'none'
    el.appendChild(canvas)

    const scene = new Scene()
    const camera = new PerspectiveCamera(FOV, 1, 0.02, 30)
    const sun = new DirectionalLight(0xffffff, 2.0)
    sun.position.set(1.2, 3, 1.6)
    scene.add(new HemisphereLight(0xffffff, 0x444a55, 1.6), sun)
    const world = new Group() // children use the recording's frame: metres, z up
    world.rotation.x = -Math.PI / 2
    scene.add(world)

    const owned: Array<{ dispose: () => void }> = []
    const own = <T extends { dispose: () => void }>(o: T): T => {
      owned.push(o)
      return o
    }
    const solid = (rgb: Vec3 | number, roughness = 0.7) => {
      const color = typeof rgb === 'number' ? new Color(rgb) : new Color().setRGB(rgb[0], rgb[1], rgb[2], 'srgb')
      return own(new MeshStandardMaterial({ color, roughness, metalness: 0 }))
    }
    const boxAt = (center: Vec3, size: Vec3, material: MeshStandardMaterial) => {
      const m = new Mesh(own(new BoxGeometry(size[0], size[1], size[2])), material)
      m.position.set(...center)
      world.add(m)
      return m
    }

    // static cell: table and bins
    boxAt(data.scene.table.center, data.scene.table.size, solid(0xc4c1b8, 0.9))
    const binMaterial = solid(0x566070, 0.8)
    for (const bin of data.scene.bins) for (const slab of bin.slabs) boxAt(slab.center, slab.size, binMaterial)

    // moving bodies: objects now, robot links once the GLB is parsed
    const nodes: Array<Object3D | null> = data.bodies.map((b) => {
      if (b.kind !== 'object') return null
      const geometry =
        b.shape === 'cylinder' ? own(new CylinderGeometry(b.size[0] / 2, b.size[0] / 2, b.size[2], 40).rotateX(Math.PI / 2)) : own(new BoxGeometry(...b.size))
      const mesh = new Mesh(geometry, solid(b.color, 0.55))
      world.add(mesh)
      return mesh
    })

    // where the depth camera sits: a small wire pyramid
    {
      const c = data.camera
      const f = 0.09
      const hw = (f * c.width) / 2 / c.k[0]![0]!
      const hh = (f * c.height) / 2 / c.k[1]![1]!
      const corners: Vec3[] = [
        [-hw, -hh, f],
        [hw, -hh, f],
        [hw, hh, f],
        [-hw, hh, f],
      ]
      const toWorld = (p: Vec3): Vec3 => [0, 1, 2].map((r) => c.camToWorld[r]![0]! * p[0] + c.camToWorld[r]![1]! * p[1] + c.camToWorld[r]![2]! * p[2] + c.camToWorld[r]![3]!) as Vec3
      const apex = toWorld([0, 0, 0])
      const w = corners.map(toWorld)
      const pts: number[] = []
      for (let i = 0; i < 4; i++) pts.push(...apex, ...w[i]!, ...w[i]!, ...w[(i + 1) % 4]!)
      const g = own(new BufferGeometry())
      g.setAttribute('position', new BufferAttribute(new Float32Array(pts), 3))
      world.add(new LineSegments(g, own(new LineBasicMaterial({ color: 0x7dd3fc }))))
    }

    // what vision found: a wire box per detection and the chosen fingertip positions
    const overlay = new Group()
    overlay.visible = false
    world.add(overlay)
    const lineIdle = own(new LineBasicMaterial({ color: 0xffffff }))
    const lineSelected = own(new LineBasicMaterial({ color: 0x34d399 }))
    const tipMaterial = own(new MeshStandardMaterial({ color: 0x34d399, emissive: 0x0f5132 }))
    const tipGeometry = own(new SphereGeometry(0.006, 12, 8))
    const detectionBoxes = data.detections.map((d) => {
      const pad = 0.004
      const edges = own(new EdgesGeometry(own(new BoxGeometry(d.size[0] + pad, d.size[1] + pad, d.size[2] + pad))))
      const box = new LineSegments(edges, lineIdle)
      box.position.set(...d.center)
      box.rotation.z = d.yaw
      overlay.add(box)
      return box
    })
    const graspGroups = data.detections.map((d, i) => {
      const g = new Group()
      const grasp = data.grasps[i]
      if (grasp) {
        const [a, b] = graspEndpoints(grasp, d)
        const line = own(new BufferGeometry())
        line.setAttribute('position', new BufferAttribute(new Float32Array([...a, ...b]), 3))
        g.add(new LineSegments(line, lineSelected))
        for (const p of [a, b]) {
          const tip = new Mesh(tipGeometry, tipMaterial)
          tip.position.set(...p)
          g.add(tip)
        }
      }
      g.visible = false
      overlay.add(g)
      return g
    })

    // Plain wheel must keep scrolling the page: stop OrbitControls from seeing it.
    const wheelGate = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey && !document.fullscreenElement) e.stopImmediatePropagation()
    }
    canvas.addEventListener('wheel', wheelGate, { capture: true })
    const controls = new OrbitControls(camera, canvas)
    controls.enableDamping = false
    controls.target.set(...toThree(TARGET))
    controls.minDistance = 0.5
    controls.maxDistance = 6
    controls.maxPolarAngle = Math.PI * 0.495 // stay above the table

    const render = () => {
      if (!disposed) renderer.render(scene, camera)
    }
    controls.addEventListener('change', render)

    const resetView = () => {
      const half = (FOV * Math.PI) / 360
      const fit = Math.min(half, Math.atan(Math.tan(half) * camera.aspect)) // narrower of the two half-angles
      const d = Math.min(controls.maxDistance, RADIUS / Math.sin(fit))
      const dir = new Vector3(...toThree(VIEW_DIR)).normalize()
      controls.target.set(...toThree(TARGET))
      camera.position.copy(controls.target).addScaledVector(dir, d)
      controls.update()
      render()
    }
    const resize = () => {
      const w = el.clientWidth
      const h = el.clientHeight
      if (w === 0 || h === 0) return
      const first = camera.aspect === 1 && !el.dataset.sized
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      if (first) {
        el.dataset.sized = '1'
        resetView()
      } else render()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(el)

    const onLost = (e: Event) => {
      e.preventDefault()
      setStatus('context-lost')
    }
    canvas.addEventListener('webglcontextlost', onLost)

    const probeTarget = own(new WebGLRenderTarget(PROBE, PROBE))
    /** Render a tiny off-screen copy and report how much of it is not background (for tests). */
    const probe = () => {
      if (disposed) return
      renderer.setRenderTarget(probeTarget)
      renderer.setClearColor(0x000000, 0)
      render()
      const px = new Uint8Array(PROBE * PROBE * 4)
      renderer.readRenderTargetPixels(probeTarget, 0, 0, PROBE, PROBE, px)
      renderer.setRenderTarget(null)
      renderer.setClearColor(clearColor, 1)
      render()
      let drawn = 0
      for (let i = 3; i < px.length; i += 4) if (px[i]! > 0) drawn++
      el.dataset.painted = (drawn / (PROBE * PROBE)).toFixed(3)
    }

    function fail(e: unknown) {
      if (disposed || ac.signal.aborted) return
      latest.current.onError(e instanceof Error ? e.message : String(e))
    }

    ;(async () => {
      const [glb, poseBuf, timeBuf] = await Promise.all([fetchBinary(robotUrl, ac.signal), fetchBinary(posesUrl, ac.signal), fetchBinary(timesUrl, ac.signal)])
      const bodyCount = data.bodies.length
      const poses = new Float32Array(poseBuf)
      const times = new Float32Array(timeBuf)
      if (times.length !== data.frameCount || poses.length !== data.frameCount * bodyCount * POSE_STRIDE) {
        throw new Error('recording size does not match the manifest')
      }
      const gltf = await new GLTFLoader().parseAsync(glb, '')
      if (disposed) return
      const robotMaterial = own(new MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.05 }))
      let vertices = 0
      data.bodies.forEach((b, i) => {
        if (b.kind !== 'link') return
        let mesh: Mesh | undefined
        gltf.scene.getObjectByName(b.name)?.traverse((o) => {
          if (!mesh && (o as Mesh).isMesh) mesh = o as Mesh
        })
        if (!mesh) throw new Error(`the robot file has no mesh for ${b.name}`)
        own(mesh.geometry)
        const old = mesh.material as MeshStandardMaterial
        own(old)
        mesh.geometry.computeVertexNormals() // the file stores positions and colours only
        mesh.material = robotMaterial
        vertices += mesh.geometry.getAttribute('position').count
        const node = new Group()
        node.add(mesh)
        mesh.position.set(0, 0, 0)
        mesh.quaternion.identity()
        world.add(node)
        nodes[i] = node
      })

      const pose = new Float32Array(POSE_STRIDE)
      const setTime = (t: number) => {
        const { i0, i1, f } = frameAt(times, t)
        for (let b = 0; b < bodyCount; b++) {
          const node = nodes[b]
          if (!node) continue
          samplePose(poses, bodyCount, i0, i1, f, b, pose)
          node.position.set(pose[0]!, pose[1]!, pose[2]!)
          node.quaternion.set(pose[3]!, pose[4]!, pose[5]!, pose[6]!)
        }
        const now = liftedAt(data.steps, t)
        if (now.length !== lifted.size) {
          lifted = new Set(now)
          applyVisibility()
        }
        el.dataset.frame = String(i0)
        el.dataset.time = t.toFixed(2)
        const firstObject = data.bodies.findIndex((b) => b.kind === 'object')
        const n = nodes[firstObject]
        if (n) el.dataset.object0 = [n.position.x, n.position.y, n.position.z].map((v) => v.toFixed(3)).join(',')
        render()
      }

      // The point cloud and the detections show what the camera saw at the start. Once an object
      // has been lifted away, its points and its box are hidden so no "ghost" stays behind.
      let lifted = new Set<number>()
      let selectedDetection: number | null = null
      const clouds: Points[] = [] // [0] = table and background, [n] = detection n − 1
      let cloudLoading: Promise<void> | null = null
      let cloudWanted = false
      const applyVisibility = () => {
        clouds.forEach((c, i) => {
          c.visible = cloudWanted && (i === 0 || !lifted.has(i - 1))
        })
        detectionBoxes.forEach((box, i) => {
          box.visible = !lifted.has(i)
          box.material = i === selectedDetection ? lineSelected : lineIdle
        })
        graspGroups.forEach((g, i) => {
          g.visible = i === selectedDetection && !lifted.has(i)
        })
        el.dataset.cloud = String(cloudWanted && clouds.length > 0)
        el.dataset.lifted = String(lifted.size)
      }
      const ensureCloud = () => {
        cloudLoading ??= (async () => {
          const [pb, cb, lb] = await Promise.all([fetchBinary(pointsUrl, ac.signal), fetchBinary(pointColorsUrl, ac.signal), fetchBinary(pointLabelsUrl, ac.signal)])
          const q = new Int16Array(pb)
          const rgb = new Uint8Array(cb)
          const labels = new Uint8Array(lb)
          if (q.length !== data.pointCount * 3 || rgb.length !== data.pointCount * 3 || labels.length !== data.pointCount) {
            throw new Error('point cloud size does not match the manifest')
          }
          const pos = decodePoints(q, data.pointScale)
          const material = own(new PointsMaterial({ size: 0.0045, sizeAttenuation: true, vertexColors: true }))
          if (disposed) return
          for (const group of groupPoints(labels, data.detections.length)) {
            const p = new Float32Array(group.length * 3)
            const c = new Float32Array(group.length * 3)
            group.forEach((src, dst) => {
              for (let k = 0; k < 3; k++) {
                p[dst * 3 + k] = pos[src * 3 + k]! + (k === 2 ? 0.003 : 0) // just above the surface it was measured on
                c[dst * 3 + k] = SRGB_TO_LINEAR[rgb[src * 3 + k]!]!
              }
            })
            const g = own(new BufferGeometry())
            g.setAttribute('position', new BufferAttribute(p, 3))
            g.setAttribute('color', new BufferAttribute(c, 3))
            const points = new Points(g, material)
            points.visible = false
            world.add(points)
            clouds.push(points)
          }
        })()
        return cloudLoading
      }
      const setCloud = (on: boolean) => {
        cloudWanted = on
        const apply = () => {
          if (disposed) return
          applyVisibility()
          render()
        }
        if (on) ensureCloud().then(apply, fail)
        else apply()
      }
      const setDetections = (on: boolean, selected: number | null) => {
        overlay.visible = on
        selectedDetection = selected
        applyVisibility()
        el.dataset.detections = String(on)
        render()
      }

      rig.current = {
        setTime,
        setCloud,
        setDetections,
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
      const now = latest.current
      setTime(now.time)
      setDetections(now.showDetections, now.selectedDetection)
      setCloud(now.showCloud)
      el.dataset.vertices = String(vertices)
      el.dataset.bodies = String(nodes.filter(Boolean).length)
      probe()
      setStatus('ready')
      now.onRig({ zoom: rig.current.zoom, resetView })
    })().catch(fail)

    return () => {
      disposed = true
      ac.abort()
      latest.current.onRig(null)
      ro.disconnect()
      canvas.removeEventListener('webglcontextlost', onLost)
      canvas.removeEventListener('wheel', wheelGate, { capture: true })
      controls.removeEventListener('change', render)
      controls.dispose()
      for (const o of owned) o.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      canvas.remove()
      delete el.dataset.sized
      rig.current = null
    }
  }, [data, robotUrl, posesUrl, timesUrl, pointsUrl, pointColorsUrl, pointLabelsUrl, generation])

  useEffect(() => {
    if (status === 'ready') rig.current?.setTime(time)
  }, [time, status])
  useEffect(() => {
    if (status === 'ready') rig.current?.setCloud(showCloud)
  }, [showCloud, status])
  useEffect(() => {
    if (status === 'ready') rig.current?.setDetections(showDetections, selectedDetection)
  }, [showDetections, selectedDetection, status])

  return (
    <>
      <div ref={host} role="img" aria-label={label} className="absolute inset-0" data-testid="scene" data-status={status} />
      {status !== 'ready' && (
        <div
          role={status === 'loading' ? 'status' : 'alert'}
          className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[#0b0d10] px-6 text-center text-sm text-muted"
          data-testid={`scene-${status}`}
        >
          <p className={status === 'loading' ? 'animate-pulse' : ''}>{status === 'loading' ? text.loading : status === 'no-webgl' ? text.noWebgl : text.contextLost}</p>
          {status === 'context-lost' && (
            <button
              type="button"
              className="btn"
              onClick={() => {
                setStatus('loading')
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
