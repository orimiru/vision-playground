# Demo 09 — Motion Coach

Real-time pose estimation in the visitor's browser (`inferenceModes: ['on-device']`).
Two inputs: a public-domain **sample video** and the **live camera**. Nothing is
precomputed: the manifests hold only the clips, and the same model runs for both inputs.

## What was built

| Area | Where |
|---|---|
| UI, start/stop, camera lifecycle, render loop | `frontend/src/demos/motion-coach/Demo.tsx` |
| Lazy model loading, GPU→CPU fallback, telemetry guard | `landmarker.ts` |
| Camera access and error classification | `camera.ts` |
| Skeleton overlay and angle graph (Canvas 2D, no chart library) | `draw.ts` |
| Pure logic + Vitest (88 tests) | `logic/{angles,reps,similarity,smoothing,tracker}.ts` |
| Sample clip download/transcode and publishing | `pipelines/motion-coach/{fetch_sample,pipeline}.py`, `samples.json` |
| E2E | `frontend/e2e/motion-coach.spec.ts` |

Features: skeleton overlay; elbow/shoulder/hip/knee angles (left, right, difference);
arm-raise and squat counters; 10 s angle graph for a chosen joint; FPS, delegate and mean
landmark visibility; front/back camera switch; mirror toggle; similarity to a reference
pose (T-pose, arms up) and a "hold for 3 s" challenge; lite/full model switch.

## Model

| | |
|---|---|
| Model | MediaPipe Pose Landmarker (BlazePose GHUM 3D), `float16`, version `1` |
| Files | `frontend/public/demos/motion-coach/models/pose_landmarker_lite.task` — 5,777,746 B, sha256 `59929e1d…690d574a` (default) |
| | `…/pose_landmarker_full.task` — 9,398,198 B, sha256 `5134a3aa…839011b1` |
| Source | `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{lite,full}/float16/1/pose_landmarker_{lite,full}.task` (object last-modified 2023-04-27 / 2023-04-28) |
| License | Apache-2.0 — stated in the model card ("LICENSED UNDER Apache License, Version 2.0"), checked 2026-12-28 |
| Model card | <https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf> · docs: <https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker> |
| Runtime | `@mediapipe/tasks-vision` 1.5.0 (Apache-2.0). `wasm/vision_wasm_internal.wasm` 13,793,926 B and `.js` 345,233 B are copied unmodified from `node_modules/@mediapipe/tasks-vision/wasm/`; `wasm/LICENSE.txt` is the package licence |

Lite is the default because it is the safer choice for phones (Google's published
benchmark has lite ahead of full on both CPU and GPU); "full" is offered as a toggle.
**Which one actually looks better on an iPhone has not been measured.**

Everything is loaded only after the visitor taps start (asserted in e2e). Total published
size of the demo folder: 30.4 MB (budget 40 MB), of which ~20 MB is downloaded with the
lite model.

After upgrading `@mediapipe/tasks-vision`, re-copy the two wasm files — the JS bundle and
the wasm must be the same version.

### Usage metrics in tasks-vision 1.x — blocked

`@mediapipe/tasks-vision` 1.5.0 queues usage metrics and POSTs them to
`https://odml.pa.googleapis.com/v1/log` every 60 s and when a task is closed; its README
says so and there is no opt-out. That contradicts this site's "no third-party requests, no
analytics" rule and the on-device privacy statement, so `landmarker.ts` refuses every
cross-origin `fetch` while a landmarker exists (the library then disables its logger).

- Confirmed: with the guard disabled in a throw-away test, closing the landmarker
  attempted `POST https://odml.pa.googleapis.com/v1/log` (aborted by the test, never sent).
- With the guard, e2e sees no third-party request during load, inference, and close.
- The guard patches `globalThis.fetch` for as long as the model is loaded. A sturdier fix
  is a site-wide `Content-Security-Policy: connect-src 'self'` and/or pinning a
  tasks-vision release without the logger — both outside this demo's files.

## Sample video provenance

Both clips are excerpts of U.S. CDC exercise videos hosted on Wikimedia Commons, licence
template `PD-USGov-HHS-CDC` (work of the U.S. federal government, public domain). Licence
metadata of the exact files was read through the Commons API on 2026-12-28.

| Sample | Commons file | Source SHA-1 | Excerpt | Published |
|---|---|---|---|---|
| `half-squat` | [Muscle Strengthening at Home - Half squat.webm](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_Home_-_Half_squat.webm) | `ae93e0dbccd3d866a9193aace507ec4ef387f642` | 16.75–32.65 s | `clip.mp4` 1,263,149 B, 640×480 |
| `overhead-press` | [Muscle Strengthening at Home - Overhead Press.webm](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_Home_-_Overhead_Press.webm) | `dc06e551d8be426f040826a75b58c929992ae8f6` | 24.2–36.4 s, letterbox cropped | `clip.mp4` 1,202,157 B, 640×424 |

Author: Centers for Disease Control and Prevention (YouTube channel CDCStreamingHealth,
uploaded to Commons by a volunteer in 2017). The sources are only 320×240; they are
upscaled 2× (Lanczos) and re-encoded as H.264 main / yuv420p / 30 fps / no audio /
faststart. No other change. A recognisable person appears in the footage; use does not
imply endorsement by the CDC or HHS (recorded in the manifest's licence notes).

Reproduce:

```bash
uv run --with imageio-ffmpeg python pipelines/motion-coach/fetch_sample.py   # download, verify SHA-1, transcode
make infer DEMO=motion-coach                                                  # copy + poster + thumbnail + manifest
```

`generation.dataKind` is `ground-truth` because the schema has no value for "input media
only"; the manifest notes say that no pose data is stored.

## Thresholds

All angles in degrees, from MediaPipe **world** landmarks (3-D), exponentially smoothed
(τ = 120 ms; a joint missing for > 400 ms becomes "—").

| Quantity | Definition | Rule |
|---|---|---|
| Visibility gate | landmark `visibility` | < 0.5 → the joint's angle is not reported |
| Elbow / hip / knee | shoulder–elbow–wrist / shoulder–hip–knee / hip–knee–ankle | 180° = straight |
| Shoulder (arm elevation) | hip–shoulder–elbow; if the hip is not visible, angle of the upper arm against image-down | 0° = arm down, 180° = overhead |
| Arm raise | mean of left/right shoulder angle | up ≥ 135°, down ≤ 115°; one rep = up then down |
| Squat | mean of left/right knee angle | down ≤ 110°, up ≥ 140°; one rep = down then up |
| Dwell / minimum rep | | threshold must hold 80 ms; cycles < 400 ms are ignored |
| Similarity | limb directions in a shoulder-line body frame vs. reference | 0° off = 100, ≥ 90° off = 0, mean over visible limbs; arms required |
| Pose challenge | smoothed similarity | ≥ 80 for 3 s; dips ≤ 350 ms tolerated |

The rep thresholds were set from traces of the two sample clips (lite and full): standing
knee 150–168°, squat bottom 60–100°; arms overhead 143–170°, lowered 40–55°. They give 2
squats and 2 arm raises per loop of the respective clip with both models. They were not
tuned on live-camera footage of other people.

## Known limitations

- Not a medical or health assessment (stated in the page's limitations).
- One person only. Out-of-frame or occluded joints show "—".
- Frontal squats rely on the model's depth estimate; the lite model is noisier.
- With hips out of frame the shoulder angle assumes an upright torso.
- Left/right are the person's own; a person facing away may be labelled inconsistently by the model.
- The sample footage is low resolution (320×240 source).
- The first start downloads ~20 MB; there is no progress bar, only a loading message.
- A hidden tab stops the session; it must be restarted by tapping (by design for the camera).

## Verification

Done (2026-12-28, this PC, headless browsers):

- `npx tsc -b` clean; `npx oxlint src/demos/motion-coach` clean; `ruff` clean; `make assets-check` no errors.
- `npx vitest run src/demos/motion-coach` — 88 tests pass.
- `E2E_PORT=4181 make e2e ARGS="motion-coach"` — 28 pass, 4 skipped (the two fake-camera
  tests are Chromium-only) across desktop/mobile Chromium and WebKit. Covers: no camera
  request and no model download before the tap; denied permission → localized error →
  sample fallback; missing model → error → plain-video fallback; model loads and finds
  the person in the sample (all four projects); rep counting (Chromium); sample switch;
  fake camera start, mirror, camera switch; tracks stopped on stop, hidden tab and page
  leave; no third-party requests.
- Screenshots at 390×844 and 1440×900 in `outputs/motion-coach/` were inspected: the
  skeleton lies on the person in both clips, with lite and full.
- Measured inference rate in headless Chromium (software WebGL, one page at a time — **not
  a phone measurement**): lite 12 fps (1440×900) / 10 fps (390×844 emulation), full 8 / 6
  fps. Headless Linux WebKit ran at about 2 fps.

Not verified:

- **Real iPhone Safari** — camera permission flow, front/back switch, orientation change,
  WebGL delegate, memory, actual FPS. Emulated WebKit is not an iPhone.
- Any real camera or real person in live mode (the Chromium fake device shows a test
  pattern, so live mode was only verified to run inference and report "no person").
- The pose challenge end to end in a browser (unit-tested only; the clips never hold a
  reference pose for 3 s).
- Landscape phone layout (844×390), CPU-delegate fallback and the WebAssembly-unavailable
  path in a real browser (the code paths exist; only error classification is unit-tested).
- Insecure-context (`http://`) behaviour in a real browser.
