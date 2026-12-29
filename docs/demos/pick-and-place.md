# Pick and Place

A depth camera looks at a table; the pipeline finds each object, measures its position, size,
orientation, shape and colour, decides how to grasp it, and a robot arm picks it up and puts
it into the right tray. The whole thing is **a physics simulation run in advance in NVIDIA
Isaac Sim; the website replays the recording** — no real robot, and the browser simulates
nothing. The UI says so permanently above the 3D view, and that **no trained AI model is
used** in this demo.

Business story: bin picking, sorting, kitting and palletising in logistics and factories, and
checking a cell (camera position, reach, time per item) in simulation before buying hardware.

## Pipeline (`pipelines/pick-and-place/`)

1. **Scene** (`samples.json`, `layout.py`) — a table, two open trays, 6–8 boxes/cylinders
   (40–90 mm, all narrower than the gripper, ≥ 95 mm apart), one fixed RGB-D camera
   0.98 m above the table (640×480, fx = 900 px, tilted 16°). All of it is primitive geometry
   authored here.
2. **Robot** (`fetch_robot.py`, `robot.json`) — the Franka Research 3 arm with the Franka
   Hand from `frankarobotics/franka_description` (Apache-2.0, pinned commit). The xacro is
   expanded to a URDF without ROS and imported with Isaac Sim's URDF importer
   (collision = the URDF's own collision shapes; the fingers' are boxes).
3. **Simulation** (`sim_worker.py`, own uv env, child process under the GPU lock)
   - PhysX rigid bodies/articulation, TGS solver, 240 Hz, **CPU**; friction 1.4/1.2 on
     objects, fingers, table, trays; objects 350 kg/m³.
   - The RTX renderer (**GPU**) renders the camera's colour image and depth
     ("distance to image plane") once, before the arm moves, with the arm parked out of view.
   - Arm: position targets on acceleration drives (stiffness 60 000, damping 490) plus a
     velocity feed-forward. Gravity is switched off **for the robot's own links only** — a
     stand-in for the gravity compensation every real arm controller does. Fingers: force
     drives limited to 45 N each; they close to 6 mm inside the measured width, so the
     object is held by squeezing and friction. **Nothing is attached, teleported or moved by
     script** — only joint targets are sent.
4. **Perception** (`perception.py`, pure numpy/scipy, unit-tested) — depth back-projection
   to a world point cloud → RANSAC plane (the table) → points 12–200 mm above it inside the
   pick area → 4-connected grouping where neighbours agree in height (< 12 mm) and colour →
   per object: top-face points (within 6 mm of the 90th-percentile height) → minimum-area
   rectangle → centre, length, width, height, yaw; box vs cylinder from how much of that
   rectangle the hull fills (≈ 1 vs ≈ π/4); colour name from the hue.
5. **Grasp and plan** (`perception.plan_grasp`, `planner.py`, `kinematics.py`, pure,
   unit-tested) — top-down parallel-jaw grasp across the narrow side, fingertips 35 mm below
   the top but ≥ 12 mm above the table; tray and slot from the sorting rule; damped-least-
   squares IK with joint limits; straight Cartesian lines for the vertical moves; minimum-jerk
   joint moves at 35 % of the joint speed limits, each followed by 0.6 s standing still.
6. **Export** (`pipeline.py`) — link poses by forward kinematics from the *recorded* joint
   positions, recorded object poses, the camera image, a coloured depth picture, the point
   cloud, detections, grasps, step times, results.

### Two passes

`make infer DEMO=pick-and-place` first runs the simulations and stops with
"simulation finished and cached"; running it **again** exports. The runner writes the wall
time of `run()` into every manifest, and the split keeps the simulator's runtime out of it
(see *Numbers kept internal*). Changing only the export does not re-simulate.

## What is AI, what is classical

| Part | Kind |
|---|---|
| Camera image and depth | simulated sensor (RTX renderer), **noise-free** |
| Finding and measuring objects | classical geometry (back-projection, RANSAC, connected components, minimum-area rectangle) — **no learned model** |
| Grasp choice | rule (close across the narrow side, top-down) |
| Motion | classical (IK, min-jerk trajectories); a fixed routine, **not** learned, not called AI |
| Contact, grasping, falling into the tray | physics simulation (PhysX) |
| Web page | replay of recorded poses with linear interpolation |

Manifest `generation.dataKind` is `classical-cv`. The page frame's generic badge reads
"Precomputed AI Results" (shared string for the `precomputed` mode); the demo's own notes
state that no AI model is involved.

## Measured (2026-12-29, the published run)

| Scene | Objects | In the right tray | Classified right | Position error mean / max | Simulated time |
|---|---|---|---|---|---|
| sort-by-color | 6 | 6 | 6 | 0.73 / 0.76 mm | 62.4 s |
| sort-by-size | 6 | 6 | 6 | 0.75 / 0.77 mm | 55.9 s |
| mixed-shapes | 8 | 8 | 8 | 0.65 / 0.75 mm | 75.1 s |
| **all** | **20** | **20 (100 %)** | **20** | **0.70 / 0.77 mm** | |

- Success = the object's centre ends inside the footprint of the tray its true class belongs
  to. Every object also ends upright (tilt 0.0°).
- Vision vs simulator ground truth (object pose before the arm moved): size error mean
  0.51 mm, max 1.82 mm; orientation error of the 6 non-square boxes mean 0.02°, max 0.09°;
  height error ≤ 0.02 mm. **The depth image has no sensor noise**, so these are best-case
  numbers; the ≈ 0.7 mm position offset is about half a pixel on the table.
- Grasp check per object: finger opening after the lift equals the object's width to within
  0.1 mm (no interpenetration, nothing slipped); the object had moved ≤ 0.11 mm before the
  fingers closed (the gripper did not bump it on the way down).
- Arm tracking: at most 0.046 rad behind the plan during swings, ≤ 0.016 rad when a
  vertical move starts.
- Our own code, CPU: perception 117–134 ms per scene; planning (IK + trajectories for all
  objects) 1.0–1.2 s per scene.

### Numbers kept internal

Isaac Sim's runtime, simulation speed and memory use are **not published** — not in
manifests, not on the site, not here. The NVIDIA Software License Agreement says results of
benchmarking or performance data relating to the software may not be disclosed to third
parties without NVIDIA's permission; the owner decided to publish only timings of this
project's own perception and planning code. The internal figures are in the git-ignored
`logs/pick-and-place-internal.jsonl` and each scene's `sim.json` (`internal`).
`Result.peak_vram_mb` is deliberately not set for this pipeline.

## Simulator, licences

- **NVIDIA Isaac Sim 6.2.0.0** (pip, `pypi.nvidia.com`), Kit 110.4, Python 3.12, torch
  2.11.0+cu130, in `pipelines/pick-and-place/.venv` (23 GB). 6.2 is the newest release whose
  requirements page still lists Ubuntu 22.04 (marked deprecated there; 6.3 lists 24.04/26.04).
  NVIDIA tested 6.2 on Linux driver 595.58.03; this machine runs 580.178.04.
- **Licence acceptance.** The pip packages are "NVIDIA Proprietary Software": the
  [NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/)
  and the [Product Specific Terms for NVIDIA AI Products](https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/)
  ([Omniverse licensing page](https://docs.omniverse.nvidia.com/ov/latest/common/NVIDIA_Omniverse_License_Agreement.html):
  "By downloading or using NVIDIA Omniverse, you agree to the terms"). **The owner accepted
  them on 2026-12-29** and the install was run on the owner's instruction.
  `OMNI_KIT_ACCEPT_EULA=YES` is set in `isaac_env.py` only, for the worker process — never in
  dotfiles or the global environment.
- **No NVIDIA asset** (robots, props, environments, materials under the Isaac Sim Asset
  License) is loaded, shown or published. The camera image shows only our primitives.
- **Robot meshes**: Franka Research 3 + Franka Hand,
  <https://github.com/frankarobotics/franka_description> @ `7aeeddc449edf8d62b594f9e36a81da53e7796f9`,
  Apache-2.0 (repo `LICENSE`, `NOTICE` "Copyright 2023 Franka Robotics GmbH", and the same
  notice in each `.dae` header). Published as `robot.glb`: visual meshes reduced from
  ≈ 240 000 to 61 226 triangles, material colours as vertex colours. `robot-license.txt`
  next to it carries the licence text, the upstream NOTICE and the change statement.
- **Telemetry**: switched off before the first start by the documented settings
  (`--/structuredLog/outputLevel=none`, `OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1`, privacy
  consents false, crash reporter off, extension registry off; `extscache` wheels so nothing is
  downloaded at start-up). The `omni.kit.telemetry` extension still loads (it is a dependency
  of the app) but no transmitter process is started. Sampling the process's sockets 10× per
  second during a 24 s run showed no non-local connection; short-lived connections could be
  missed by that method and no packet capture was possible without root.
- Kit's own caches and logs are inside the venv (`…/isaacsim/kit/{cache,logs}`, portable
  mode); `HOME` is redirected to `.tools/isaac/home` for the worker.

### Driver workaround

The system's NVIDIA user-space libraries (580.196.07) are newer than the loaded kernel module
(580.178.04), so Kit first saw no GPU (NVML mismatch, Vulkan fell back to Mesa, CUDA error
804). `stage_nvidia_userspace.sh` extracts the matching libraries (CUDA **and** Vulkan/RTX)
from NVIDIA's public 580.178.04 driver package into `.tools/nvidia/580.178.04-full/` and
`isaac_env.driver_env()` points the Kit process at them (`LD_LIBRARY_PATH`,
`VK_ICD_FILENAMES`). Nothing is installed system-wide; no reboot. After a reboot the
versions agree and the override switches itself off.

## Samples

Order = clearest first (`sampleOrder` in `metadata.ts`).

| Id | Rule | Objects |
|---|---|---|
| `sort-by-color` | red → tray A, blue → tray B | 6 cubes, 50 mm |
| `sort-by-size` | long side > 68 mm → A, else → B | 3 boxes 90×45×40, 3 boxes 45×45×40, all green |
| `mixed-shapes` | box → A, cylinder → B | 4 boxes, 4 cylinders, four colours |

A scene whose objects do not all reach the right tray is refused by `pipeline.py` and not
published.

## Quality assessment (looked at: the camera overlays, the 12-frame sheets rendered in Isaac, and the page at 390×844 and 1440×900)

- All three scenes look right: the arm comes down straight, the fingers close on the object,
  it rises with the hand, travels, is lowered into the tray and stays where it is released.
  No interpenetration or teleporting visible; objects land flat, 2×2 per tray.
- The motion is deliberately unhurried (about 9 s per object including 0.6 s pauses after
  each swing); the page defaults to 2× playback.
- An earlier run with faster swings and no pause clipped one cube on the way down and
  carried it twisted; the pause and lower speed removed that (bump ≤ 0.11 mm now). Joint 1
  converges more slowly than the other joints after a fast swing; the cause was not found
  (see Open questions).
- Web view: the robot is drawn with smooth shading from reduced meshes — fine at phone
  size, slightly soft up close. No shadows in the browser view. With "overlay point cloud"
  on, an object's points and the shadow it cast disappear when it is lifted; the places the
  camera could not see (under the object) remain as faint lighter patches on the table.
- The depth picture has low contrast between objects and table because the camera is tilted
  (the table itself spans 0.94–1.11 m).

## Limits

- Simulation, not a real robot; noise-free depth; known camera pose.
- Only separated, simple, rigid, opaque shapes that fit an 80 mm gripper on a flat table.
  Touching objects of the same colour and height would merge into one detection.
- No collision-aware path planning: lift to a fixed height, swing, lower.
- Three precomputed scenes; visitors cannot rearrange objects.
- Not attempted: a soft/deformable object (the stretch goal) — the core took the time, and a
  deformable body needs GPU PhysX and a different grasp check; left out rather than shown badly.

## Published assets (per scene, ≈ 2.4–2.8 MB; 7–8 MB for the demo)

| Asset | Content |
|---|---|
| `robot.glb` (1.25 MB) | arm + hand, one node per link, link frames, vertex colours |
| `robot-license.txt` | Apache-2.0 text, upstream NOTICE, change statement |
| `poses.f32` | `[frames, bodies, 7]` world pose x y z qx qy qz qw, 15 frames/s |
| `times.f32`, `gripper.f32` | time of each frame; finger opening |
| `camera.webp`, `depth.webp` | camera image; coloured depth picture |
| `points.i16`, `point-colors.u8`, `point-labels.u8` | point cloud (76 800 points), colour, object label |
| `thumb.webp` | review-camera frame rendered in Isaac (robot + our primitives) |
| `manifest.json` | bodies, scene geometry, camera, detections, grasps, steps, results, conventions |

Conventions (world metres, z up, origin at the robot base; quaternion order; camera matrix)
are in each manifest's `conventions.notes`.

## Frontend (`frontend/src/demos/pick-and-place/`)

- `Scene3D.tsx` — plain three.js (as in image-to-3d; R3F is not used): builds table, trays
  and objects from the manifest, loads `robot.glb`, and on every time change copies the
  interpolated recorded poses onto the meshes. Renders on demand; plain wheel scrolls the
  page; all GPU resources are released on unmount. Overlays: point cloud, detection boxes
  and fingertip positions (hidden for an object once it has been lifted away).
- `Demo.tsx` — play/pause, timeline slider, speed, zoom and view reset **below** the stage
  (nothing is drawn over the 3D view), five step buttons (see → locate → grasp → move →
  place) that jump within the current object's cycle, "robot's eyes" (camera / depth /
  objects / grasp) with SVG overlays projected from the manifest, results, the notes.
- `replay-logic.ts` — pure, Vitest-tested: frame lookup, pose interpolation, step lookup and
  jumps, camera projection, fingertip positions, point grouping.

## Verified vs. not

Verified (2026-12-29): `uv run pytest tests/test_pick_and_place.py` (23 tests: IK/FK/Jacobian,
trajectories, plan continuity, back-projection, plane fit, rectangle fit, colour naming,
detection accuracy on a ray-cast scene, grasp rules, layout); Vitest (14 tests); typecheck;
lint; `E2E_PORT=4188 make e2e ARGS="pick-and-place"` — 20/20 on desktop/mobile Chromium and
WebKit (load, play/pause, scrub, steps, overlays, sample switching, failed download + retry,
English); `make assets-check`.

Not verified: a real iPhone (emulated WebKit only); frame rate on a low-end phone; behaviour
of the simulation on another machine or driver; anything about a real robot.

Port note: WebKit refuses port 4190 ("restricted network port"), so e2e for this demo was
run on 4188.

## Open questions

- Why joint 1 settles slowly after fast swings (other joints do not). Mitigated, not explained.
- An outer integral loop on the joint error made tracking unstable in this setup and was removed.

## Reproduce

```bash
uv sync --project pipelines/pick-and-place          # downloads Isaac Sim = accepts NVIDIA's terms
pipelines/pick-and-place/stage_nvidia_userspace.sh   # only while driver module and libraries differ
uv run --project pipelines/pick-and-place python pipelines/pick-and-place/fetch_robot.py
uv run python pipelines/pick-and-place/smoke.py      # boots Kit under the GPU lock
make infer DEMO=pick-and-place                       # pass 1: simulate (stops on purpose)
make infer DEMO=pick-and-place                       # pass 2: export
uv run pytest tests/test_pick_and_place.py
E2E_PORT=4188 make e2e ARGS="pick-and-place"
```
