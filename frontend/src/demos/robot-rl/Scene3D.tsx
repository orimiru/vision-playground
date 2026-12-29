import { useEffect, useRef, useState } from 'react'
import {
  BoxGeometry,
  Color,
  DirectionalLight,
  Group,
  HemisphereLight,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  PerspectiveCamera,
  Scene,
  SphereGeometry,
  Vector3,
  WebGLRenderer,
  WebGLRenderTarget,
} from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { fetchBinary } from '@/lib/assets'
import { distance, gridOffset, linkPoses, parentIndices, POSE_STRIDE, type RecordingLayout, sampleFrame, type Vec3 } from './replay-logic'
import type { SampleData } from './types'

const FOV = 35
const PROBE = 48
const GRID_SPACING = 1.3 // metres between neighbouring arms in the "many" view (display only)
const TILE: { center: Vec3; size: Vec3 } = { center: [0.33, 0, -0.01], size: [1.12, 1.12, 0.02] }
const VIEW_ONE: Vec3 = [1.0, -0.72, 0.62] // world direction from the target to the camera
const VIEW_MANY: Vec3 = [1.0, -0.72, 1.0] // steeper, so that the arms at the back are not hidden

const COLORS = { tile: 0xc4c1b8, ok: 0x4ade80, fail: 0xf87171, cube: 0xf59e0b, target: 0x7dd3fc }

type Status = 'loading' | 'ready' | 'no-webgl' | 'context-lost'

export interface SceneRig {
  zoom: (factor: number) => void
  resetView: () => void
}

interface Rig extends SceneRig {
  show: (stage: number, time: number) => void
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
 * Replays recorded episodes with plain three.js. Per frame it reads the recorded joint values,
 * computes where each link is (forward kinematics) and copies the recorded cube pose — there is
 * no physics and no neural network in the browser.
 * - `episodes` lists the published episodes to show: one arm each, side by side
 * - with `failureUrl`, the one recorded failure of the final policy is shown instead
 * - renders on demand; plain mouse wheel keeps scrolling the page
 * - every GPU resource is released on unmount
 */
export default function Scene3D({
  data,
  robotUrl,
  recordingUrl,
  failureUrl,
  episodes,
  stage,
  time,
  label,
  text,
  onRig,
  onError,
}: {
  data: SampleData
  robotUrl: string
  recordingUrl: string
  /** when given, the single failed episode (data.failure) is shown instead of `episodes` */
  failureUrl?: string
  episodes: number[]
  stage: number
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
  const latest = useRef({ stage, time, onError, onRig })
  useEffect(() => {
    latest.current = { stage, time, onError, onRig }
  })
  const episodeKey = episodes.join(',')

  useEffect(() => {
    const el = host.current
    if (!el) return
    const failure = failureUrl !== undefined ? data.failure : null
    const shown = failure ? [0] : episodeKey.split(',').map(Number)
    const targetOf = (episode: number): Vec3 => (failure ? failure.target : data.episodes[episode]!.target)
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
    const camera = new PerspectiveCamera(FOV, 1, 0.05, 60)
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

    // one cell per shown episode: table tile, cube, target mark; the arm is added once the GLB is parsed
    const many = shown.length > 1
    const tileGeometry = own(new BoxGeometry(...TILE.size))
    const cubeGeometry = own(new BoxGeometry(data.task.cubeSize, data.task.cubeSize, data.task.cubeSize))
    const cubeMaterial = own(new MeshStandardMaterial({ color: COLORS.cube, roughness: 0.55 }))
    const targetGeometry = own(new SphereGeometry(data.task.successRadius, 20, 14))
    const coreGeometry = own(new SphereGeometry(many ? 0.022 : 0.012, 10, 8))
    const cells = shown.map((episode, i) => {
      const group = new Group()
      const [gx, gy] = many ? gridOffset(i, shown.length, GRID_SPACING) : [0, 0]
      group.position.set(gx, gy, 0)
      const tileMaterial = own(new MeshStandardMaterial({ color: COLORS.tile, roughness: 0.9 }))
      const tile = new Mesh(tileGeometry, tileMaterial)
      tile.position.set(...TILE.center)
      const cube = new Mesh(cubeGeometry, cubeMaterial)
      const targetMaterial = own(new MeshBasicMaterial({ color: COLORS.target, transparent: true, opacity: 0.28, depthWrite: false }))
      const target = new Mesh(targetGeometry, targetMaterial)
      const coreMaterial = own(new MeshBasicMaterial({ color: COLORS.target }))
      const core = new Mesh(coreGeometry, coreMaterial)
      const at = targetOf(episode)
      target.position.set(...at)
      core.position.set(...at)
      group.add(tile, cube, core, target)
      world.add(group)
      return { episode, group, tileMaterial, cube, targetMaterial, coreMaterial, links: [] as Group[], state: '' }
    })
    const verdictColors = many ? { ok: COLORS.ok, fail: COLORS.fail } : { ok: 0xa5dcb8, fail: 0xe9aaaa } // one large tile: softer
    const centre: Vec3 = many ? [TILE.center[0], 0, 0.1] : [0.36, 0, 0.24]
    const cols = Math.ceil(Math.sqrt(shown.length))
    const radius = many ? (((cols - 1) * GRID_SPACING) / 2 + TILE.size[0] / 2) * Math.SQRT2 + 0.15 : 0.66 // the grid's corners must fit

    // Plain wheel must keep scrolling the page: stop OrbitControls from seeing it.
    const wheelGate = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey && !document.fullscreenElement) e.stopImmediatePropagation()
    }
    canvas.addEventListener('wheel', wheelGate, { capture: true })
    const controls = new OrbitControls(camera, canvas)
    controls.enableDamping = false
    controls.target.set(...toThree(centre))
    controls.minDistance = 0.6
    controls.maxDistance = 30
    controls.maxPolarAngle = Math.PI * 0.495 // stay above the table

    const render = () => {
      if (!disposed) renderer.render(scene, camera)
    }
    controls.addEventListener('change', render)

    const resetView = () => {
      const half = (FOV * Math.PI) / 360
      const fit = Math.min(half, Math.atan(Math.tan(half) * camera.aspect)) // narrower of the two half-angles
      const d = Math.min(controls.maxDistance, radius / Math.sin(fit))
      const dir = new Vector3(...toThree(many ? VIEW_MANY : VIEW_ONE)).normalize()
      controls.target.set(...toThree(centre))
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
      const [glb, recBuf] = await Promise.all([fetchBinary(robotUrl, ac.signal), fetchBinary(failure && failureUrl ? failureUrl : recordingUrl, ac.signal)])
      const r = data.recording
      const layout: RecordingLayout = failure
        ? { stages: 1, episodes: 1, frames: r.frameCount, channels: r.channels }
        : { stages: data.stages.length, episodes: data.episodes.length, frames: r.frameCount, channels: r.channels }
      if (recBuf.byteLength !== layout.stages * layout.episodes * layout.frames * layout.channels * 2 || r.scales.length !== r.channels) {
        throw new Error('recording size does not match the manifest')
      }
      const rec = new Int16Array(recBuf)
      const links = data.kinematics.links
      const parents = parentIndices(links)
      const gltf = await new GLTFLoader().parseAsync(glb, '')
      if (disposed) return
      const robotMaterial = own(new MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.05 }))
      let vertices = 0
      const linkMeshes = links.map((l) => {
        let mesh: Mesh | undefined
        gltf.scene.getObjectByName(l.name)?.traverse((o) => {
          if (!mesh && (o as Mesh).isMesh) mesh = o as Mesh
        })
        if (!mesh) throw new Error(`the robot file has no mesh for ${l.name}`)
        own(mesh.geometry)
        own(mesh.material as MeshStandardMaterial)
        mesh.geometry.computeVertexNormals() // the file stores positions and colours only
        vertices += mesh.geometry.getAttribute('position').count
        return mesh.geometry
      })
      for (const cell of cells) {
        for (const geometry of linkMeshes) {
          const node = new Group()
          node.add(new Mesh(geometry, robotMaterial)) // geometry and material are shared by every arm
          cell.group.add(node)
          cell.links.push(node)
        }
      }

      const frame = new Float32Array(r.channels)
      const poses = new Float32Array(links.length * POSE_STRIDE)
      const c = r.cubeChannel
      const duration = (r.frameCount - 1) / r.fps
      const show = (stage: number, t: number) => {
        const s = Math.min(Math.max(stage, 0), layout.stages - 1)
        const ended = t >= duration - 1e-3
        let near = 0
        for (const cell of cells) {
          sampleFrame(rec, layout, r.scales, c, r.fps, s, cell.episode, t, frame)
          linkPoses(links, parents, frame, poses)
          cell.links.forEach((node, i) => {
            const o = i * POSE_STRIDE
            node.position.set(poses[o]!, poses[o + 1]!, poses[o + 2]!)
            node.quaternion.set(poses[o + 3]!, poses[o + 4]!, poses[o + 5]!, poses[o + 6]!)
          })
          cell.cube.position.set(frame[c]!, frame[c + 1]!, frame[c + 2]!)
          cell.cube.quaternion.set(frame[c + 3]!, frame[c + 4]!, frame[c + 5]!, frame[c + 6]!)
          const inside = distance(frame, c, targetOf(cell.episode)) < data.task.successRadius
          if (inside) near++
          // the mark lights up while the cube is inside it; the tile shows the recorded verdict at the end
          const verdict = ended ? (!failure && data.stages[s]!.shownSuccess[cell.episode] ? 'ok' : 'fail') : 'run'
          const state = `${inside ? 1 : 0}${verdict}`
          if (state !== cell.state) {
            cell.state = state
            cell.targetMaterial.color.setHex(inside ? COLORS.ok : COLORS.target)
            cell.targetMaterial.opacity = inside ? 0.45 : 0.28
            cell.coreMaterial.color.setHex(inside ? COLORS.ok : COLORS.target)
            cell.tileMaterial.color.setHex(verdict === 'ok' ? verdictColors.ok : verdict === 'fail' ? verdictColors.fail : COLORS.tile)
          }
        }
        const first = cells[0]!.cube.position
        el.dataset.stage = String(s)
        el.dataset.time = t.toFixed(2)
        el.dataset.near = String(near)
        el.dataset.ended = String(ended)
        el.dataset.cube0 = [first.x, first.y, first.z].map((v) => v.toFixed(3)).join(',')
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
      show(now.stage, now.time)
      el.dataset.vertices = String(vertices)
      el.dataset.arms = String(cells.length)
      el.dataset.links = String(cells.reduce((n, cell) => n + cell.links.length, 0))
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
  }, [data, robotUrl, recordingUrl, failureUrl, episodeKey, generation])

  useEffect(() => {
    if (status === 'ready') rig.current?.show(stage, time)
  }, [stage, time, status])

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
