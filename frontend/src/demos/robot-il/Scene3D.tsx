import { useEffect, useRef, useState } from 'react'
import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  DirectionalLight,
  Group,
  HemisphereLight,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshStandardMaterial,
  type Object3D,
  PerspectiveCamera,
  Scene,
  Vector3,
  WebGLRenderer,
  WebGLRenderTarget,
} from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { fetchBinary } from '@/lib/assets'
import { frameAt, JOINTS, linkPoses, POSE, sampleFrame, STRIDE, type Vec3 } from './replay-logic'
import type { Episode, SampleData } from './types'

const FOV = 35
const PROBE = 48
const TARGET: Vec3 = [0.42, 0, 0.2] // world: the middle of the work cell
const VIEW_DIR: Vec3 = [1.0, -0.55, 0.7] // world direction from the target to the camera
const RADIUS = 0.74 // world radius that must stay in view

type Status = 'loading' | 'ready' | 'no-webgl' | 'context-lost'

export interface SceneRig {
  zoom: (factor: number) => void
  resetView: () => void
}

interface Rig extends SceneRig {
  show: (episode: Episode, t: number) => void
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
 * Replays recorded episodes with plain three.js. Per frame it reads the recorded joint values
 * and cube pose, computes the link poses by forward kinematics and copies them onto the meshes
 * — there is no physics and no policy in the browser.
 * - renders on demand (when the time, the episode or the camera changes)
 * - plain mouse wheel keeps scrolling the page; Ctrl/⌘ + wheel and pinch zoom
 * - every GPU resource is released on unmount
 */
export default function Scene3D({
  data,
  robotUrl,
  recordingsUrl,
  episode,
  time,
  label,
  text,
  onRig,
  onError,
}: {
  data: SampleData
  robotUrl: string
  recordingsUrl: string
  episode: Episode
  time: number
  label: string
  text: SceneText
  onRig: (rig: SceneRig | null) => void
  onError: (detail: string) => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const rig = useRef<Rig | null>(null)
  const [status, setStatus] = useState<Status>('loading')
  const [generation, setGeneration] = useState(0) // bump to rebuild after a lost context
  const latest = useRef({ time, episode, onError, onRig })
  useEffect(() => {
    latest.current = { time, episode, onError, onRig }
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

    // static cell: table and the two trays (tinted like the cubes that belong in them)
    boxAt(data.scene.table.center, data.scene.table.size, solid(0xc4c1b8, 0.9))
    for (const tray of data.scene.trays) {
      const material = solid(tray.color, 0.8)
      for (const slab of tray.slabs) boxAt(slab.center, slab.size, material)
    }

    // the cube: one mesh, recoloured per episode
    const cubeMaterials: Record<string, MeshStandardMaterial> = {}
    for (const [name, rgb] of Object.entries(data.scene.cube.colors)) cubeMaterials[name] = solid(rgb, 0.55)
    const s = data.scene.cube.size
    const cube = new Mesh(own(new BoxGeometry(s, s, s)), cubeMaterials.red ?? solid(0xcc3333))
    world.add(cube)

    // where the policy's camera sits: a small wire pyramid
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
      const [glb, recBuf] = await Promise.all([fetchBinary(robotUrl, ac.signal), fetchBinary(recordingsUrl, ac.signal)])
      const rec = new Int16Array(recBuf)
      if (rec.length !== data.recording.frameCount * STRIDE) throw new Error('recording size does not match the manifest')
      const gltf = await new GLTFLoader().parseAsync(glb, '')
      if (disposed) return
      const robotMaterial = own(new MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.05 }))
      const nodes: Object3D[] = data.links.map((l) => {
        let mesh: Mesh | undefined
        gltf.scene.getObjectByName(l.name)?.traverse((o) => {
          if (!mesh && (o as Mesh).isMesh) mesh = o as Mesh
        })
        if (!mesh) throw new Error(`the robot file has no mesh for ${l.name}`)
        own(mesh.geometry)
        own(mesh.material as MeshStandardMaterial)
        mesh.geometry.computeVertexNormals() // the file stores positions and colours only
        mesh.material = robotMaterial
        const node = new Group()
        node.add(mesh)
        mesh.position.set(0, 0, 0)
        mesh.quaternion.identity()
        world.add(node)
        return node
      })

      const q = new Float32Array(JOINTS)
      const cubePose = new Float32Array(POSE)
      const poses = new Float32Array(data.links.length * POSE)
      const show = (ep: Episode, t: number) => {
        if (ep.offset + ep.frames > data.recording.frameCount) throw new Error('episode lies outside the recording')
        const { i0, i1, f } = frameAt(ep.frames, data.recording.fps, t)
        sampleFrame(rec, data.recording, ep.offset + i0, ep.offset + i1, f, q, cubePose)
        linkPoses(data.links, q, poses)
        nodes.forEach((node, i) => {
          const o = i * POSE
          node.position.set(poses[o]!, poses[o + 1]!, poses[o + 2]!)
          node.quaternion.set(poses[o + 3]!, poses[o + 4]!, poses[o + 5]!, poses[o + 6]!)
        })
        cube.position.set(cubePose[0]!, cubePose[1]!, cubePose[2]!)
        cube.quaternion.set(cubePose[3]!, cubePose[4]!, cubePose[5]!, cubePose[6]!)
        cube.material = cubeMaterials[ep.color] ?? cube.material
        el.dataset.frame = String(ep.offset + i0)
        el.dataset.time = t.toFixed(2)
        el.dataset.episode = `${ep.group}:${ep.seed}`
        el.dataset.cube = [cubePose[0]!, cubePose[1]!, cubePose[2]!].map((v) => v.toFixed(3)).join(',')
        el.dataset.cubeColor = ep.color
        render()
      }

      rig.current = {
        show,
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
      show(now.episode, now.time)
      el.dataset.bodies = String(nodes.length + 1)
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
  }, [data, robotUrl, recordingsUrl, generation])

  useEffect(() => {
    if (status !== 'ready') return
    try {
      rig.current?.show(episode, time)
    } catch (e) {
      latest.current.onError(e instanceof Error ? e.message : String(e))
    }
  }, [episode, time, status])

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
