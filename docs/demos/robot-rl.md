# Robot RL

A robot arm learns, by trial and error alone, to grasp a cube and hold it at a target point.
The page shows the same robot at seven stages of training — from "does nothing useful" to
"succeeds 98 times out of 100" — as 16 arms side by side or one arm up close, with the learning curve
as the switch. Everything shown is **a physics simulation run in advance in NVIDIA Isaac Sim;
the website replays the recording**. No real robot was used, and the browser neither
simulates nor runs a neural network. Unlike `pick-and-place`, the motion here **is the output
of a learned model** (a small policy network trained with reinforcement learning); the page
says so permanently above the 3D view, together with what was learned and what a human
designed.

Business story: motions that are hard to program step by step (contact-rich insertion, items
whose pose differs every time) can be practised in simulation, and the result checked in
numbers before hardware exists — without claiming that the simulated result carries over to a
real robot as it is.

## Task (`pipelines/robot-rl/task.py`)

- Franka Research 3 arm (7 joints) with the Franka Hand, fixed on a table.
- A 5 cm cube (400 kg/m³ → 50 g) lies at a uniformly random place in a 20 × 50 cm area in
  front of the arm (x 0.40–0.60 m, y ±0.25 m, random yaw).
- A target point is drawn uniformly in x 0.40–0.60 m, y ±0.25 m, **z 0.25–0.50 m** above the
  table. Bring the cube's centre to it and keep it there.
- Episode: 5 s. The policy acts 50 times per second (250 decisions per episode); physics
  runs at 100 Hz.
- **Action** (8 numbers): 7 joint position targets (default pose + 0.5 rad × action) and the
  gripper (≥ 0 open, < 0 close). The joints follow through PD drives (stiffness 400, damping
  80; fingers 2000 / 100, at most 70 N). Gravity is switched off **for the robot's own links
  only** — a stand-in for the gravity compensation of a real arm controller.
- **Observation** (35 numbers): joint positions relative to the default pose (9), joint
  velocities (9), cube position (3), target position (3), vector from the point between the
  fingertips to the cube (3), previous action (8). **No camera**: the cube's position is read
  from the simulator.
- **Nothing is attached, teleported or scripted** during an episode: the cube moves only
  because the fingers squeeze and carry it (friction 1.2 / 1.0 on cube, fingers and table).

### Reward (designed by a human)

Per policy step, multiplied by the step length (0.02 s):

| Term | Weight | Meaning |
|---|---|---|
| reach | 1 | 1 − tanh(distance hand → cube / 0.1 m) |
| lift | 15 | cube centre higher than 6.5 cm (4 cm of air under it) |
| goal | 16 | lifted × (1 − tanh(distance cube → target / 0.3 m)) |
| goalFine | 5 | lifted × (1 − tanh(distance cube → target / 0.05 m)) |
| actionRate | −1e-4, later −1e-1 | Σ (aₜ − aₜ₋₁)² |
| jointVel | −1e-4, later −1e-1 | Σ arm joint velocity² |

The two penalties become 1000× larger after 10 000 policy steps per environment (≈ update
417): first explore freely, then move smoothly. Terms, weights, the curriculum, the action
scale and the PPO settings below are those of the **"lift cube" task of Isaac Lab**
(BSD-3-Clause), re-implemented here on plain Isaac Sim; the extra observation
(hand → cube vector) and the success criterion are ours. Isaac Lab itself is not installed,
and its stock task (which loads NVIDIA Nucleus assets) is not used.

### Success (fixed before the final evaluation was looked at)

An episode succeeds when the cube's centre stays **within 5 cm of the target (one cube width)
for the whole last 0.5 s**. An episode in which the cube leaves the work area counts as a
failure. The criterion is not part of the reward.

## Training (`sim_worker.py train`)

| | |
|---|---|
| Algorithm | PPO, `rsl_rl` 6.1.0 (`rsl-rl-lib`, BSD-3-Clause): `rsl_rl.algorithms.PPO` + `MLPModel`, driven by our own loop (rollout → `compute_returns` → `update`), not `OnPolicyRunner` |
| Policy / value networks | separate MLPs 35 → 256 → 128 → 64 → 8 (resp. 1), ELU; Gaussian policy with a learned, state-independent standard deviation (initial 1.0); 50 896 policy parameters |
| Parallel environments | 4096 copies in one PhysX scene on the GPU |
| Rollout | 24 policy steps per environment per update → 98 304 environment steps per update |
| Updates | 1500 → 147 456 000 environment steps ≈ 819 hours of time *inside the simulation* |
| PPO | 5 epochs × 4 mini-batches, clip 0.2, γ 0.98, λ 0.95, entropy 0.006, value-loss 1.0 (clipped), gradient norm ≤ 1.0, learning rate 1e-4 adapted from the KL divergence (target 0.01) |
| Randomisation | cube pose, target, ±0.05 rad on the start joints; episode ends spread over time |
| Seed | 1 — no seed sweep (see "Two training runs were made") |
| Checkpoints | every 25 updates (61 files, `data/intermediate/robot-rl/runs/lift-cube/`), resumable from `latest.pt` |

What is learned and what is not:

| Part | Kind |
|---|---|
| Joint targets 50 times a second | **learned** policy network (reinforcement learning) |
| Task, reward, observations, action space, training settings | designed by a human (after Isaac Lab's lift task) |
| Contact, grasping, falling | physics simulation (PhysX), not learned |
| Cube and target positions | exact values from the simulator — no perception |
| Web page | replay of recorded joint angles; link positions by forward kinematics (geometry) |

Manifest `generation.dataKind` is `model-output`.

## Evaluation (`sim_worker.py evaluate`, `stress`)

- **Protocol**: every saved policy (61 checkpoints, update 0 = the untrained network) on the
  **same 100 episodes** — starts and targets drawn once with a fixed seed (20261229) — with
  **deterministic actions** (the mean of the policy; no exploration noise), 100 environments.
- **Stress test**: the final policy alone on **1000 further episodes** (seed 20261230).

### Measured (2026-12-29, the published run)

| Updates | Environment steps | Successes / 100 | Note |
|---|---|---|---|
| 0 (untrained) | 0 | 0 | arm drifts to a pose; cube untouched |
| 50 | 4.9 M | 0 | reaches down to the cube and touches it; no lift |
| 125 | 12.3 M | 4 | first successes (in training, 82 % of episodes already lifted the cube at some point by update 100) |
| 200 | 19.7 M | 18 | lifts, usually stops short of the target |
| 250 | 24.6 M | 42 | |
| 300 | 29.5 M | 50 | |
| 400 | 39.3 M | 74 | |
| 425 | 41.8 M | 98 | first checkpoint ≥ 90 % |
| 450–1475 | | 96–100 | never below 96 after update 425 |
| **1500 (final)** | **147.5 M** | **98** | median distance to the target at the end 0.29 cm |

- The curve is **not monotone**: 76 → 50 between updates 325 and 350, and the last checkpoint
  (98) is not the best one (several reached 100). The final checkpoint is published as the
  "trained" policy because that was the rule set in advance; every checkpoint is in the curve.
- **The two failures of the final policy** (test episodes 3 and 88): the arm swings back over
  its base instead of reaching forward and the cube is knocked or flung away (end distance
  92 cm in episode 3). Episode 3 is among the 16 shown, so the trained grid shows 15 green
  tiles and one red; "Show a failure" plays it alone.
- **Stress test of the final policy: 992 / 1000** (median final distance 0.28 cm). Of the 8
  failures, 6 end 44–69 cm from the target (the same swing-back behaviour) and 2 end within
  0.5 cm but had not stayed inside the 5 cm radius for the whole last 0.5 s.
- Training-time statistics (with exploration noise, from `train-log.jsonl`): mean episode
  return −0.0 (update 10) → 24 (100) → 104 (200) → 130 (400) → 148 (900) → 151 (1500); the
  policy's action standard deviation ended at 0.72.
- The seven replayable stages are chosen by a rule from the curve
  (`recording.pick_stages`): first, last, one "early" checkpoint halfway to the first
  success, and the checkpoints nearest to 20/40/60/80 % around the first crossing →
  updates 0, 50, 200, 250, 300, 400, 1500. The rule was written after a first curve had been
  seen (see below); it only selects what can be replayed — the curve shows all 61 checkpoints.
- The 16 arms shown are test episodes 1–16 in order (not selected); of them
  0 / 0 / 1 / 6 / 5 / 12 / 15 succeed at the seven stages.

### Two training runs were made — which one is published and why

1. **First run, arm self-collisions off** (`runs/lift-cube-nosc`, kept locally, not
   published): 100 / 100 at update 1500, first ≥ 90 % at update 875. Looking at its replay
   raised the question whether links could pass through each other, which PhysX allowed in
   that setup.
2. **Second run, self-collisions on** (`runs/lift-cube`, **published**): everything else
   identical, same seed. 98 / 100 and 992 / 1000.

The switch was decided for physical plausibility before the second run's result existed; the
second run is published although its headline number is lower. The stress test and the stage
rule were added between the two runs. Self-collisions being on is recorded in the manifest
(`data.simulator.selfCollisions`). Two runs with different physics settings say nothing
reliable about run-to-run variance.

### Numbers kept internal

Isaac Sim's runtime, simulation speed and memory use are **not published** — not in
manifests, not on the site, not here (NVIDIA Software License Agreement: no disclosure of
benchmark or performance data about the software without NVIDIA's permission). That covers
training and evaluation wall-clock time, environment steps per second and device memory.
They are in the git-ignored `logs/robot-rl-internal.jsonl` (per GPU job) and
`data/intermediate/robot-rl/runs/*/internal.jsonl`. Published instead: counts that describe
the experiment, not the software's speed — policy updates, environment steps, episodes, and
simulated time (environment steps × 0.02 s; the page labels it "time inside the simulation,
not the time it actually took"). `pipeline.py` never starts the simulator, so the manifest's
`generation.durationSec` is the export alone, and `peakVramMb` is absent (`NEEDS_GPU = False`).

## Pipeline (`pipelines/robot-rl/`)

| File | Role |
|---|---|
| `task.py` | task constants, reward terms, success criterion (pure; numpy or torch) |
| `sim_worker.py` | Isaac worker (own uv env): scene authoring, 4096-environment `LiftEnv`, `probe` / `train` / `evaluate` / `stress` |
| `run_gpu.py` | starts the worker under the machine-wide GPU lock, logs runtime and memory internally |
| `recording.py` | pure: exported kinematic chain, int16 encoding, stage selection |
| `visualize.py` | review renders (side-view drawings, curve) for `outputs/robot-rl/` |
| `pipeline.py` | export only (CPU, seconds): `make infer DEMO=robot-rl` |
| `isaac_env.py`, `stage_nvidia_userspace.sh`, `fetch_robot.py`, `robot_assets.py`, `kinematics.py`, `robot.json` | copies of pick-and-place's helpers (licence flag, telemetry off, driver workaround, robot download, mesh reduction, FK); `robot_assets.py` gained a second, far-view reduction |

Scene: the arm is imported from the URDF with Isaac Sim's URDF importer (collision = the
URDF's own shapes as convex hulls, self-collisions between the arm's links enabled); cube and table are `UsdGeom.Cube` primitives. The 4096
environments are clones of one prototype placed **at the same spot** and separated by PhysX
environment ids (`Cloner.clone(..., enable_env_ids=True)`): the arm's base joint is fixed to
the world and cannot be shifted per clone. The 4 × 4 grid on the page is a display layout.

`pipeline.py` refuses to export when the final policy succeeds in fewer than 80 of the 100
test episodes ("not published as a trained policy").

## Published assets (one sample, `lift-cube`; 1.93 MB in total)

| Asset | Content |
|---|---|
| `recording.i16` (0.45 MB) | `[7 stages, 16 episodes, 126 frames, 16 channels]` int16, 25 frames/s: 7 joint angles, 2 finger positions, cube position and quaternion |
| `failure.i16` (4 kB) | `[126, 16]`: one episode the final policy failed — the first failed test episode; written only when one exists |
| `robot.glb` (1.25 MB) | arm + hand, 61 226 triangles — identical to pick-and-place's; used for one arm |
| `robot-lite.glb` (0.18 MB) | 8 415 triangles (parts under 4 cm left out, 7 mm vertex clustering); used for 16 arms |
| `robot-license.txt` | Apache-2.0 text, upstream NOTICE, change statement |
| `thumb.webp` | screenshot of the web replay (16 trained arms) |
| `manifest.json` | kinematic chain, stages, episodes (start, target), curve, task and training parameters, evaluation counts, conventions |

The trained weights are **not** published (nothing on the site runs them).

## Frontend (`frontend/src/demos/robot-rl/`)

- `Scene3D.tsx` — plain three.js. One cell per shown episode (table tile, cube, target
  sphere, arm). Per frame: recorded joint values → forward kinematics → link transforms; the
  recorded cube pose is copied. The target sphere turns green **while** the cube is inside it
  (computed in the browser from the recording); when the episode ends the tile turns green
  or red from the recorded verdict. Geometry and material are shared by all 16 arms. Renders
  on demand; plain wheel scrolls the page; resources are released on unmount.
- `Demo.tsx` — starts on the trained stage with 16 arms, playing in a loop. View switch
  above the stage; stage buttons, play/pause, timeline, speed, zoom below it (nothing is
  drawn over the 3D view). Learning curve (SVG): a tap selects the nearest replayable stage
  and scrolls the robots back into view on a phone. "1 robot" view with ‹ › through the 16
  layouts; "Show a failure" when the manifest has one.
- `replay-logic.ts` — pure, Vitest-tested: frame interpolation, forward kinematics (checked
  against the pipeline's Python FK through `fk-fixture.json`), grid layout, curve geometry,
  count formatting.

## Simulator, licences

- **NVIDIA Isaac Sim 6.2.0.0** (pip, `pypi.nvidia.com`), torch 2.11.0+cu130, in
  `pipelines/robot-rl/.venv` (own `pyproject.toml` / `uv.lock`; the wheels are shared with
  pick-and-place through the uv cache). Licence and acceptance as documented in
  `docs/demos/pick-and-place.md`: the owner accepted NVIDIA's terms on 2026-12-29;
  `OMNI_KIT_ACCEPT_EULA=YES` is set in `isaac_env.py` only, for the worker process.
- **GPU PhysX works without a reboot**: with the libraries staged in
  `.tools/nvidia/580.178.04-full/` (driver workaround, see pick-and-place) the PhysX GPU
  pipeline and CUDA tensors inside Kit start normally.
- **Telemetry** off by the same settings as pick-and-place (`isaac_env.KIT_ARGS`,
  `OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1`). Not re-measured for this demo.
- **rsl_rl 6.1.0** — BSD-3-Clause (PyPI `rsl-rl-lib`; ETH Zurich / NVIDIA). Used as a library;
  not redistributed.
- **Isaac Lab** — not installed. Its lift task's reward and PPO settings (BSD-3-Clause source)
  were re-implemented; no code was copied. Which Isaac Lab release pairs with Isaac Sim 6.2
  was not established (the current documentation names Isaac Sim 6.3.0), one reason for
  building on plain Isaac Sim.
- **No NVIDIA asset** is loaded, shown or published: robot = `franka_description`
  (Apache-2.0, commit `7aeeddc449edf8d62b594f9e36a81da53e7796f9`), everything else primitives.
  `robot-license.txt` ships next to the meshes.

## Quality assessment

Looked at: the side-view sheets of all 100 test episodes per stage and the stage-over-time
strip in `outputs/robot-rl/`, and the page at 390×844 and 1440×900 (Chromium and WebKit),
including close-ups of the grasp.

- The improvement is visible without reading: with 16 arms the tiles go from all red
  (untrained, update 50) through mixed (1, 6, 5, 12 green) to 15 green and 1 red. The
  untrained arm barely moves; at update 50 it pokes at the cube; from update 200 it lifts.
- The trained motion is quick and direct and then
  holds still. It is not how a human programmer would move the arm: wrist and elbow take
  unusual angles, and the grasp is sometimes on the cube's edges rather than flat on two
  faces. Up close the finger pads can look a few millimetres inside the cube (the fingers'
  collision shapes are convex hulls that do not match the drawn pads exactly).
- The one red tile in the trained grid is a real, ugly failure (arm swings back, cube
  thrown off). It is shown, not hidden.
- 16 arms on a phone are small (each about 50 px); cube and target are only a few pixels,
  so the tile colour carries the message there and the "1 robot" view the detail.
  `robot-lite.glb` is visibly coarser than `robot.glb` but this is not noticeable at that size.
- No shadows; the target is a translucent sphere that does not exist physically — the
  legend says what it is.
- In the failure view the arm ends outside the default framing (it swings behind its base);
  the visitor has to scrub back or rotate.

## Limits

- Simulation only. No real robot, no sim-to-real measures (no domain randomisation of
  friction, mass, delays or sensor noise); the policy would not be expected to work on
  hardware as it is.
- The policy is told the cube's exact position. A real system needs perception, with its
  own errors.
- One object (a 5 cm cube), one work area, one seed. Other seeds or settings will give a
  different curve; the spread was not measured.
- About 1 episode in 100 fails badly (the arm swings backwards and throws the cube). On a
  real machine that would be a safety problem, not a statistic.
- The reward was designed by hand (taken from an existing task); reward design is where
  most of the human effort in such projects goes, and this demo does not show that effort.
- The policy holds the cube in the air at the target; it does not place it anywhere.
- Precomputed replay; visitors cannot move the cube or the target.

## Verified vs. not

Verified (2026-12-29): `uv run pytest tests/test_robot_rl.py` (12 tests: exported chain vs
URDF forward kinematics, int16 round trip and clipping, quaternion continuity, stage
selection, reward ordering, penalty curriculum, success criterion); Vitest (13 tests,
including browser FK against the Python FK fixture); typecheck; oxlint; ruff;
`E2E_PORT=4187 make e2e ARGS="robot-rl"` — 16/16 on desktop/mobile Chromium and WebKit (load
and autoplay, pause, scrub, stage buttons, curve taps, single view and layout stepping,
stress-test note, failure view, tap-target sizes, failed download + retry, English);
`make assets-check`. GPU PhysX with 4096 environments, training, evaluation and the stress
test ran on the project GPU under the GPU lock.

Not verified: a real iPhone (emulated WebKit only); frame rate of the 16-arm view on a
low-end phone; variance across seeds; that no two links ever interpenetrate (self-collision
is enabled in PhysX, but it was not measured from the recordings); telemetry behaviour was
not re-measured for this environment (same settings as pick-and-place); anything about a
real robot.

## Reproduce

```bash
uv sync --project pipelines/robot-rl                 # downloads Isaac Sim = accepts NVIDIA's terms
pipelines/robot-rl/stage_nvidia_userspace.sh          # only while driver module and libraries differ
uv run --project pipelines/robot-rl python pipelines/robot-rl/fetch_robot.py
uv run python pipelines/robot-rl/run_gpu.py probe     # GPU physics check, under the GPU lock
uv run python pipelines/robot-rl/run_gpu.py train --envs 4096 --iterations 1500
uv run python pipelines/robot-rl/run_gpu.py evaluate
uv run python pipelines/robot-rl/run_gpu.py stress
make infer DEMO=robot-rl                              # export (CPU)
uv run pytest tests/test_robot_rl.py
E2E_PORT=4187 make e2e ARGS="robot-rl"
```
