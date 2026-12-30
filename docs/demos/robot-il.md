# Teach a Robot by Showing (`robot-il`)

A robot arm is shown demonstrations of a small sorting task and a neural network learns to do
it **from the camera image** — nobody programs where the block is or which colour goes where.
The page's main message is the chart *demonstrations vs. success rate*: the same network is
trained on 10 / 25 / 50 / 100 / 200 demonstrations and each version is scored on the same 50
unseen scenes, every one of which can be replayed.

Everything is **a physics simulation run in advance in NVIDIA Isaac Sim; the website replays
recordings**. No real robot was used, the browser runs neither the policy nor a simulation, and
nothing here shows that the result carries over to real hardware. The UI says so permanently
above the 3D view.

Business story: teaching a robot a new task by showing it instead of programming it — small-lot
production, frequent changeovers, sorting/packing rules that are hard to write down — and
estimating *how many demonstrations* a task might need before buying hardware.

## Task

One 45 mm cube lies somewhere in a 22 × 26 cm pick area at any orientation; it is red or blue.
Red belongs in the left tray, blue in the right tray (trays are tinted in the matching colour).
The arm starts above the table (± 3 cm random offset). An episode is stopped after 12 simulated
seconds. Scenes are fully determined by a seed (`layout.sample_scene`): demonstrations use seeds
0…229, test scenes seeds 100000…100049 — different random layouts from the **same** range.

Outcome, judged from the simulator's ground truth at the end (`layout.judge`):
`success` (cube resting in the tray of its colour, released) · `wrong-tray` · `dropped` (was
lifted, did not end in a tray) · `missed` (never lifted) · `holding` (time ran out).

## Pipeline (`pipelines/robot-il/`)

| File | Role |
|---|---|
| `layout.py` | task constants, scene sampling, camera, outcome rule (pure) |
| `expert.py` | scripted demonstrator, hand controller (IK), demonstration "wobble" (pure) |
| `sim_worker.py` | Isaac Sim worker: runs demonstrations / the expert / a policy, records |
| `policy.py` | the network, action chunks, temporal ensembling (PyTorch) |
| `train.py` | behaviour cloning on the first N demonstrations |
| `job.py` | the heavy stages under the GPU lock, restartable: collect → expert → train → evaluate |
| `recording.py` | compact recording format, link tree for the browser, Wilson interval (pure) |
| `pipeline.py` | export for the site (second pass) |
| `kinematics.py`, `isaac_env.py`, `fetch_robot.py`, `robot_assets.py`, `robot.json` | copies of the pick-and-place files (paths changed), so the two demos do not import each other |

### Simulation

Same set-up as pick-and-place: Isaac Sim 6.2.0.0, PhysX rigid bodies/articulation on the
**CPU** (TGS, 240 Hz), friction 1.4/1.2, cube 350 kg/m³, arm on stiff acceleration drives with
velocity feed-forward and gravity switched off for the robot's own links (stand-in for a real
controller's gravity compensation), fingers force-limited to 45 N each. The RTX renderer
(**GPU**) renders the policy's camera: fixed, in front of the robot, 320×240 box-filtered to
**160×120**. During an episode only joint targets are sent; the cube moves because the fingers
squeeze and carry it. Between episodes the cube and arm are put back by script (a reset).

### Action and observation (the same for the demonstrator and the policy)

- 10 decisions per simulated second. An **action** is "where the hand should go next":
  x, y, z, yaw, gripper open/closed (5 numbers). `expert.HandController` converts it to joint
  targets by damped-least-squares IK, limited to 90 % of the joint speed limits — classical.
- **Observation of the policy**: the 160×120 RGB image and the hand's state from the joint
  encoders (x, y, z, sin/cos yaw, finger opening). **Not** the cube's pose or colour.

### Demonstrations

`expert.Expert` is a hand-written state machine (reach above → descend → close → lift → carry
→ lower → open → up) that reads the cube's **exact pose and colour from the simulator**. It
stands in for a person teleoperating the arm; the page says so. Differences from human
demonstrations that matter and are stated on the page: the routine is identical every time
(no variety of strategy), and it never hesitates.

While demonstrating, a smooth random push of about 1 cm (`expert.Wobble`) is added to the hand
target during free motion, fading out near the cube/tray; the **recorded label is the expert's
own answer before the push**. The demonstrations therefore also contain "how to get back from
a slightly wrong place" (the idea of DART, Laskey et al. 2017). Without something like this,
pure behaviour cloning drifts off the demonstrated path. This is visible on the page as a
slight unsteadiness in the "Demonstrations" view and is explained there.

230 demonstrations were recorded (seeds 0…229); all 230 succeeded; the first 200 are used.
A demonstration lasts 4.5–6.3 simulated seconds (51 decisions on average; 10 193 frames in the 200).

### Policy and training — the learned part

- Behaviour cloning with **action chunking**: image + hand state → the next 12 actions
  (1.2 s). At run time the policy is queried at every step and all predictions made so far for
  the current step are averaged (temporal ensembling, weight exp(−0.1·age) favouring older
  predictions, as in ACT — Zhao et al. 2023). Closed loop: a new image at every decision.
- Network, **written for this demo, trained from scratch, no pretrained weights**: 5×5 stem
  + 6 residual blocks with GroupNorm (32→256 channels, 15×20 feature map) → 1×1 conv to 64
  maps → spatial soft-argmax (128 numbers) ‖ 64-d embedding of the hand state → MLP 512-512 →
  12×5 outputs. 2.0 M parameters.
- Loss: L1 on normalised actions. AdamW, lr 5e-4 one-cycle, batch 128, **6000 steps for every
  dataset size**, bf16 autocast, augmentation: random shift ≤ 6 px and ±5 % brightness.
- One training run per size, seed 0. PyTorch 2.11.0+cu130 on the project GPU.

No code was taken from LeRobot, ACT or Diffusion Policy; the ideas (action chunks, temporal
ensembling, spatial soft-argmax, DART-style noise) are from the papers.

## What is learned, what is not

| Part | Kind |
|---|---|
| Where to move the hand given the image (finding the block, choosing the tray by colour, when to close/open) | **learned** — behaviour cloning |
| Demonstrator | scripted routine with ground-truth access — **not** learned |
| Hand target → joint angles | classical IK |
| Contact, grasping, falling into the tray | physics simulation (PhysX) |
| Camera image | simulated sensor (RTX renderer), no sensor noise |
| Web page | replay; link poses by forward kinematics from recorded joint angles |

Manifest `generation.dataKind` is `model-output`; inference modes `simulation` + `interactive`.

## Evaluation and results (2026-12-29, the published run)

Each policy drives the arm closed-loop in Isaac on the 50 test scenes (same seeds, same order
for every policy and for the expert). 95 % intervals are Wilson score intervals.

| Policy | Demonstrations (frames) | Success | 95 % interval | Failures |
|---|---|---|---|---|
| scripted expert (ground-truth access) | — | **50 / 50** | 93–100 % | — |
| n10 | 10 (519) | **8 / 50 (16 %)** | 8–29 % | 41 missed the grasp, 1 dropped |
| n25 | 25 (1 282) | **30 / 50 (60 %)** | 46–72 % | 20 missed |
| n50 | 50 (2 549) | **46 / 50 (92 %)** | 81–97 % | 4 missed |
| n100 | 100 (5 125) | **46 / 50 (92 %)** | 81–97 % | 3 ran out of time while holding the cube, 1 dropped |
| n200 | 200 (10 193) | **49 / 50 (98 %)** | 90–100 % | 1 missed |

No policy ever put a cube into the wrong tray. 42 of the 50 scenes are solved by all of n50,
n100 and n200.

Reading: the curve rises steeply up to 50 demonstrations and then flattens. With 50 scenes
the intervals of n50, n100 and n200 overlap, so "100 is no better than 50" and "200 is better
than 100" are **not** established — only "10 ≪ 25 < 50 and more" is. Each size was trained once.

Looked at (review sheets rendered in Isaac under `outputs/robot-il/`, camera sheets, and the
page at 390×844 and 1440×900):

- n200 / n50: indistinguishable from the expert at a glance — reach, straight descent, squeeze,
  lift, carry, release. Slightly less crisp stops than the expert.
- n10: typically moves towards the cube but stops 2–5 cm off, closes on air (sometimes pushing
  the cube), then still carries out "carry and release" over a tray with an empty hand — in the
  reviewed case over the tray of the wrong colour — and hovers there. Clearly a fumble without reading anything.
- n200's single failure (test scene 36): the cube lies at ≈ 35° to the gripper; the policy kept
  the hand at ≈ 0° yaw and 5 mm off, the fingers pushed the cube away. Yaw is the weakest part
  of what was learned.
- n100's three "ran out of time" cases are the same failure: the cube was grasped corner to
  corner (finger opening 62 mm instead of 45 mm — the hand's yaw was about 45° off), lifted and
  carried, and then the hand stops 6 cm short of the tray centre and hovers until the 12 s
  limit. A diagonal grasp never occurs in the demonstrations, so the policy is in a state it
  was never shown. Again yaw.
- Camera images are coarse and show slight ghosting from the renderer's temporal filtering
  (one render per decision); the policy was trained and tested on the same kind of image.

### Numbers kept internal

Isaac Sim's runtime, simulation speed and memory use are **not published** — not in the
manifest, not on the site, not here (benchmark clause of the NVIDIA Software License Agreement;
same decision as pick-and-place). They are in the git-ignored `logs/robot-il-internal.jsonl`.
`Result.peak_vram_mb` is not set, and the export runs as a second `make infer` pass so that the
runner's `generation.durationSec` only measures the export. Training time of our own PyTorch
code is not NVIDIA-software performance, but it is not needed for the story and is only in the
git-ignored checkpoint `.json` files.

## Licences

- **NVIDIA Isaac Sim 6.2.0.0** — same terms and acceptance as pick-and-place (owner accepted
  on 2026-12-29; `OMNI_KIT_ACCEPT_EULA=YES` only inside `isaac_env.py`; telemetry settings
  identical; `HOME` redirected to `.tools/isaac/home`). Own venv `pipelines/robot-il/.venv`
  from a copy of pick-and-place's `uv.lock`.
- **No NVIDIA asset** is loaded, shown or published. The camera frames on the page show only
  the Apache-licensed robot and our primitives.
- **Robot meshes**: franka_description @ `7aeeddc449edf8d62b594f9e36a81da53e7796f9`,
  Apache-2.0; `robot.glb` + `robot-license.txt` as in pick-and-place.
- **Policy**: own code, own weights, trained only on data generated here. No pretrained
  backbone, no third-party dataset, no third-party training code.

## Published assets (`frontend/public/demos/robot-il/sort-cubes/`)

| Asset | Content |
|---|---|
| `recordings.i16` (1.00 MB) | 306 episodes (6 demonstrations + 6 × 50 test episodes), 31 184 frames × 16 int16 at 15 frames/s: 9 joint values + cube pose |
| `robot.glb` (1.25 MB) | arm + hand, one node per link, vertex colours |
| `robot-license.txt` | Apache-2.0 text, upstream NOTICE, change statement |
| `camera-demo.webp`, `camera-policy.webp` (17 kB each) | six 160×120 camera frames of a demonstration / of n200 on a test scene |
| `thumb.webp` | review-camera frame rendered in Isaac (robot + our primitives) |
| `manifest.json` (72 kB) | scene, camera, link tree, groups with statistics, episode index, conventions |

Total 2.37 MB. Not published: training data, weights, any timing or memory figure of the simulator.

Kept local (git-ignored `data/intermediate/robot-il/sort-cubes/`): the 230 demonstrations with
images (`demos/`), all evaluation episodes with images (`eval/`), the five checkpoints
(`checkpoints/n*.pt`, 8 MB each) and worker logs.

## Frontend (`frontend/src/demos/robot-il/`)

- `Demo.tsx` — three views: **Trained AI** (default; chart + 50 scene tiles), **Demonstrations**
  (6 examples), **Scripted demonstrator** (same 50 scenes). Chart points are 44 px+ buttons;
  choosing a point or a tile restarts playback. The scene index is kept when the policy
  changes, so the same layout can be compared across policies. Status line and controls are
  outside the 3D stage.
- `Scene3D.tsx` — plain three.js; loads `robot.glb` and `recordings.i16` once, then per frame:
  recorded joints → forward kinematics → meshes. Renders on demand, releases GPU resources.
- `replay-logic.ts` — pure, Vitest-tested: frame lookup and blending, forward kinematics
  (checked against the pipeline's reference in the manifest), chart geometry, selection.

## Verified vs. not

Verified (2026-12-29): `uv run pytest tests/test_robot_il.py` (13 tests); Vitest (12 tests, one
checks the browser's forward kinematics against the pipeline's reference in the published
manifest and that every policy's episode list matches its statistics); typecheck; oxlint; ruff;
`E2E_PORT=4189 make e2e ARGS="robot-il"` — 24/24 on desktop/mobile Chromium and WebKit (load,
chart switching, same-scene comparison, next failure, play/pause/scrub, views, tap-target
sizes, failed download + retry, English); `make assets-check`.

Not verified: a real iPhone (emulated WebKit only); frame rate on a low-end phone; repeat
training runs (seed variance); test scenes outside the training range; anything on a real robot.

Known oddity: running several Isaac Sim processes at once stalled at start-up on this machine
(workers 2–4 never got past scene set-up), so `job.py` runs one worker.

## Limits

- Simulation only; no sensor noise; fixed camera and lighting; nothing about sim-to-real.
- Scripted, uniform demonstrations — human demonstrations are multi-modal and noisier.
- One object, two colours, top-down grasps only; test scenes from the training distribution.
- One training run per dataset size, 50 test scenes: see the interval column.
- One sample only (the Definition of Done asks for ≥ 3 "where feasible"): a second task would
  need its own demonstrations, five trainings and evaluations; not done.

## Reproduce

```bash
uv sync --frozen --project pipelines/robot-il        # downloads Isaac Sim = accepts NVIDIA's terms
pipelines/pick-and-place/stage_nvidia_userspace.sh    # only while driver module and libraries differ
uv run --project pipelines/robot-il python pipelines/robot-il/fetch_robot.py
make infer DEMO=robot-il      # pass 1: collect, train, evaluate (stops on purpose; restartable)
make infer DEMO=robot-il      # pass 2: export
uv run pytest tests/test_robot_il.py
E2E_PORT=4189 make e2e ARGS="robot-il"
```

Single stages: `uv run python pipelines/robot-il/job.py {smoke,collect,expert,train,evaluate,all}`.
