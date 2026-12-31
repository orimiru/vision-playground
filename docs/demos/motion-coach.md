# Demo 09 — Motion Coach

Two clearly separated modes (`inferenceModes: ['precomputed', 'interactive', 'on-device']`):

| Mode | What runs | Label on the page |
|---|---|---|
| **Sample analysis** (default, opens by itself) | Keypoints computed in advance by a large pose model are replayed over the clip; angles, repetitions, tempo, range of motion, left/right difference and posture time shares are computed from them in the browser. No model download, no camera. | "事前計算したAIの結果を再生中" / "Replaying precomputed AI results" |
| **Try your camera** (optional, one tap away) | A small pose model (MediaPipe Pose Landmarker lite) runs in the visitor's browser on their own camera. | "端末内AI" / "On-device AI" |

Reworked on 2026-12-31. Before that the page ran the in-browser model on a sample video as
its main experience, so a visitor whose phone could not load or run the model saw nothing.
(The symptom the owner reported, "AIモデルを読み込めませんでした", was a deployment fault: the
`.task` files were git-ignored and missing on the live site. That is fixed separately; this
rework makes the page independent of the on-device model either way.)

## What was built

| Area | Where |
|---|---|
| Mode switch | `frontend/src/demos/motion-coach/Demo.tsx` |
| Sample analysis UI (video sync, overlay, timeline, target slider, summary, per-rep list) | `SampleAnalysis.tsx` |
| Live camera UI (camera lifecycle, progress, fallbacks, diagnostics) | `LiveCamera.tsx` |
| Lazy model loading with progress/timeouts, GPU→CPU fallback, telemetry guard | `landmarker.ts` |
| Camera access and error classification | `camera.ts` |
| Canvas drawing: skeleton, angle badges, lean guide, whole-clip timeline, live graph | `draw.ts` |
| Pure logic + Vitest (120 tests in this demo) | `logic/{track,analysis,angles,reps,similarity,smoothing,tracker}.ts`, `landmarker.test.ts`, `camera.test.ts` |
| Offline pipeline: detection + keypoints, smoothing, face blur, wordmark removal, encode | `pipelines/motion-coach/{pipeline,adapter,postprocess,media,visualize,fetch_sample}.py`, `samples.json` |
| pytest (12 tests) | `tests/test_motion_coach.py` |
| E2E (16 tests × 4 projects) and screenshots | `frontend/e2e/motion-coach.spec.ts`, `review-motion.spec.ts` |

## Models

### Sample analysis — computed in advance (through the project's GPU lock)

| | Person detector | Pose estimator |
|---|---|---|
| Model | RT-DETR R50vd (COCO + Objects365) | ViTPose+ Huge, COCO head (`dataset_index = 0`), 17 keypoints, 2-D |
| Source | <https://huggingface.co/PekingU/rtdetr_r50vd_coco_o365> | <https://huggingface.co/usyd-community/vitpose-plus-huge> |
| Revision | `457857cec8ac28ddede40ecee9eed2beca321af8` | `9f36d7aec1800d23e97f10c2e74393aee92aa53f` |
| Licence | Apache-2.0 | Apache-2.0 |
| Read at the source (2026-12-31) | model-card metadata `license: apache-2.0`; upstream repo `lyuwenyu/RT-DETR` `LICENSE` = Apache License 2.0 | model card: "**License:** Apache-2.0", metadata `license: apache-2.0`; upstream repo `ViTAE-Transformer/ViTPose` `LICENSE` = Apache License 2.0 |
| Runtime | `transformers` (root environment), FP16, `torch.inference_mode()` | same; batch 8 |

Apache-2.0 allows commercial use and places no restriction on publishing a model's outputs.
Neither model is shipped to the browser: only their output (`pose.bin`) is.

Measured (a single consumer GPU, 16 GB; includes model loading for every sample): lunge
282 frames 48 s, lift 174 frames 18 s, press 115 frames 17 s; peak VRAM 1.9 GB.

Other candidates considered and not run: MediaPipe Pose "heavy" offline (same family as
the live model and has 3-D, but the goal here was the tightest 2-D overlay, where ViTPose's
COCO accuracy is the stronger published result); RTMPose/RTMW (Apache-2.0 code, but needs
the mmpose stack as an extra isolated environment — unnecessary once ViTPose worked from the
root environment).

### Live camera — in the visitor's browser

| | |
|---|---|
| Model | MediaPipe Pose Landmarker (BlazePose GHUM 3D) **lite**, `float16`, version `1` |
| File | `frontend/public/demos/motion-coach/models/pose_landmarker_lite.task` — 5,777,746 B, sha256 `59929e1d…690d574a` |
| Source | `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task` |
| License | Apache-2.0 — stated in the model card ("LICENSED UNDER Apache License, Version 2.0"), checked 2026-12-28 |
| Model card | <https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf> |
| Runtime | `@mediapipe/tasks-vision` 1.5.0 (Apache-2.0). `wasm/vision_wasm_internal.wasm` 13,793,926 B and `.js` 345,233 B are copied unmodified from `node_modules/@mediapipe/tasks-vision/wasm/`; `wasm/LICENSE.txt` is the package licence |

The "full" variant (`pose_landmarker_full.task`, 9.4 MB) and its toggle were **removed**:
one fewer choice on a phone, 9.4 MB less in the repository, and the precomputed mode now
carries the quality story. After upgrading `@mediapipe/tasks-vision`, re-copy the two wasm
files and update the byte counts in `landmarker.ts` (`DOWNLOADS`).

`@mediapipe/tasks-vision` 1.x POSTs usage metrics to `https://odml.pa.googleapis.com/v1/log`
with no opt-out. `landmarker.ts` refuses every cross-origin `fetch` while a landmarker
exists, and the published build's CSP (`connect-src 'self' data: blob:`) blocks it as well.
E2E sees no third-party request during load, inference and close.

## Sample footage

Three excerpts of U.S. Army instructional videos (channel "Army Combat Fitness Test", 2018)
hosted on Wikimedia Commons under `{{PD-USGov-Military-Army}}`:

> "This file is a work of a U.S. Army soldier or employee, taken or made as part of that
> person's official duties. As a work of the U.S. federal government, it is in the public
> domain in the United States."

Licence template, author, size and SHA-1 of the exact files were read from the Commons
API and the file pages' wikitext on 2026-12-31; downloads are verified against the SHA-1.

| Sample | Commons file | Source SHA-1 | Excerpt → published |
|---|---|---|---|
| `lunge` (side view, 2 reps) | [Strength Training Circuit- Forward Lunge.webm](https://commons.wikimedia.org/wiki/File:Strength_Training_Circuit-_Forward_Lunge.webm) (1920×1080) | `01cf3b5fedef10e67d676ac9bf8bbd9cca68160f` | 43.35–52.75 s, crop 1440×1080 → 960×720, 282 frames, `clip.mp4` 1,060,607 B |
| `lift` (side view, lifting a loaded bar from the floor and setting it down) | [Free Weight Training Assistive Exercise- Assistive Sumo Deadlift.webm](https://commons.wikimedia.org/wiki/File:Free_Weight_Training_Assistive_Exercise-_Assistive_Sumo_Deadlift.webm) (1920×1080) | `7dac9a063859947c37ee75b757937c3f38a33a76` | 58.4–64.2 s, crop 864×1080 → 576×720, 174 frames, `clip.mp4` 361,212 B |
| `overhead-press` (front view, 1 rep) | [Strength Training Circuit- Overhead Push Press.webm](https://commons.wikimedia.org/wiki/File:Strength_Training_Circuit-_Overhead_Push_Press.webm) (1920×1080) | `5d84315cb95c4fa32f731a0491ce207196bc41b5` | 42.5–46.3 s, crop 810×1080 → 540×720, 115 frames, `clip.mp4` 222,003 B |

Each excerpt is one continuous camera shot (cuts were located with ffmpeg's scene filter
and by eye). Published as H.264 main / yuv420p / 30 fps / no audio / faststart, one
keyframe per second.

**Edits to the footage** (stated on the page and in each manifest):

- **Face blurred** in every frame of the clip and in the poster: a disc placed from the
  head keypoints (pixelated to ~6 cells, then Gaussian-blurred, feathered edge; radius
  floored by torso size and taken as the maximum over a 7-frame window).
- **Clothing wordmark removed**: the yellow "ARMY" print on shirt and shorts is painted
  out (colour-keyed mask between shoulders and knees, dilated, Telea inpainting), so the
  page does not display a military service mark next to a commercial offer.
- Manifest licence note: "The appearance of U.S. Department of Defense (DoD) visual
  information does not imply or constitute DoD endorsement. The person shown is not
  identified…".

Why these: 1080p sources on a plain studio background, full body visible, filmed square-on
from the side or the front (so 2-D angles mean something), and one of them is a
lift-from-the-floor movement that carries the work-posture angle. The slow instructional
cadence and frequent cuts mean the clips are short (4–9 s) and hold only 1–2 repetitions.

Rejected: the previous CDC clips (320×240); NIOSH "Protéjase en el trabajo" videos
(public domain, but drawings and interviews, no usable full-body lifting shot); ACFT
"3 Repetition Maximum Deadlift" (three continuous lifts, but outdoors with other soldiers
in frame and filmed obliquely); CC BY-SA clips (share-alike) and a CC BY 3.0 clip marked
"License review needed" on Commons.

Reproduce:

```bash
uv run --with imageio-ffmpeg python pipelines/motion-coach/fetch_sample.py   # download, verify SHA-1, cut masters into data/raw/
make infer DEMO=motion-coach                                                  # pose (GPU lock) + blur + encode + manifests
```

`generation.dataKind` is `model-output`, `inferenceMode` is `precomputed`.

## Published data

`pose.bin`: int16 little-endian, shape `[frames, 17, 3]` = (x, y, score); x, y in 1/8 px of
the published clip, score in 1/1000; COCO keypoint order (listed in `manifest.data.keypoints`).
12–29 KB per clip. Coordinates are the raw model output after a 5-frame score-weighted
moving average. `manifest.data.posterFrame` tells the page which frame the poster shows, so
a skeleton is on screen before the video has loaded a single frame.

Total published size of the demo folder: **20.7 MB** (budget 40 MB): wasm 13.5 MB, model
5.5 MB, three samples 1.7 MB. A visitor who never opens the camera mode downloads only one
sample: ≤ 1.1 MB.

## Thresholds (sample analysis)

All angles in degrees, **2-D in the image plane**. A keypoint with score < 0.3 is not used;
gaps up to ⅓ s are interpolated.

| Sample | Metric | Repetition rule | Adjustable line |
|---|---|---|---|
| lunge | mean of left/right knee angle (hip–knee–ankle; 180° = straight) | below 110° = deep; back above 150° = done | target depth, 40–130°, initial 90° — "reached" when the deepest value ≤ line |
| press | mean of left/right arm elevation (hip–shoulder–elbow; 0° = down) | above 135° = up; back below 115° = done | target height, 120–180°, initial 160° |
| lift | trunk forward lean (hip-mid → shoulder-mid against vertical; 0° = upright) | from > 45° to < 25° and back to > 45° = one lift | caution line, 20–80°, initial 45° — time at or beyond it is summed; bands: upright < 20°, leaning, ≥ line |

A repetition already past the first line when the clip starts is counted if its bottom/top
is seen (`startClipped`); one already in the active zone at frame 0, or unfinished at the
end, is not. Per repetition: duration and its split into way-in / held / way-back, the
headline value, and a second value (lunge: trunk lean at the bottom; press: left/right
difference at the top; lift: knee angle at the deepest forward bend).

Measured on the published tracks: lunge 2 reps (mean knee 57° and 50° at the bottom, 2.6 s
and 2.9 s); lift 1 lift (starts from a 63° lean, knee 114°; 30 % of the clip at ≥ 45°);
press 1 rep (176° at the top, left/right difference 3°, elbows 171°).

The live-camera thresholds are unchanged from the first version (3-D world landmarks,
arm raise 135°/115°, squat 110°/140°, 80 ms dwell, pose challenge ≥ 80 for 3 s).

## Pose quality as observed (overlay sheets in `outputs/motion-coach/`)

Contact sheets (`<sample>-pose-sheet.jpg`, 12 frames each) and overlay videos were looked at
for all three clips: the skeleton sits on the joints throughout, including the far-side
limbs in the two side views. Mean body-keypoint score 0.86 / 0.87 / 0.95.

Where it is wrong or weak:

- **lunge, standing phase**: the head and shoulders leave the top of the frame; the model
  still places the shoulders at the frame edge with fair confidence, so the trunk lean reads
  ~1° there. Harmless for the knee metric; the page's limits say out-of-frame joints are guessed.
- **lift**: the ankles are hidden behind the weight plates (scores down to 0.1–0.15 on some
  frames); they are interpolated or dropped, and the knee angle at the bottom is the least
  certain number on the page.
- 2-D only: the far knee in the lunge reads differently from the near one mainly because of
  perspective, which is why the lunge shows the mean and not a "left/right difference".

## On-device mode: robustness

What changed:

- **Real download progress**: the 13.8 MB wasm and the 5.8 MB model are fetched by our code
  (streamed), shown as "x.x / 18.7 MB" with a bar; the wasm bytes are then handed to the
  runtime through a blob URL, so nothing is downloaded twice.
- **Stall timeout**: 20 s without a byte aborts with its own message (`timeout`);
  a 404 or a tiny HTML fallback body is reported as `model` with the HTTP status;
  initialisation is limited to 45 s per delegate.
- **GPU → CPU fallback** at creation, at inference (first or any later `detectForVideo`
  throw) and on `webglcontextlost` of the GPU delegate's canvas — without stopping the camera.
- **"Run on CPU" button** for the case where the GPU path produces nothing or is very slow
  without throwing.
- **Diagnostics line** (selectable text): state/stage, delegate, fps, inference ms, last
  error text. Shown while running and in the error state.
- **Way back**: every error offers "サンプル解析に戻る"; switching mode unmounts the camera
  component, which stops the tracks.
- Camera rules unchanged: opened only from a tap, no upload, no storage, released on stop,
  hidden tab and page leave; no identification.

CSP review (`frontend/vite.config.ts`, build only — **not changed**): `script-src 'self'
'wasm-unsafe-eval'` allows WebAssembly compilation and the same-origin loader script;
`connect-src 'self' data: blob:` allows the model/wasm downloads and the blob URL the wasm is
instantiated from; `worker-src 'self' blob:` is not needed by this demo. E2E runs against
the production build with this CSP in Chromium and WebKit, and the model loads and finds a
person in both. Known gap by specification: Safari < 16 does not implement
`'wasm-unsafe-eval'` and would refuse to compile WebAssembly under this policy — that
would surface as the `runtime` error with the browser's message in the diagnostics line.

## Known limitations

- Not a medical or health assessment and not a safety judgement (stated on the page).
- Sample analysis is a replay: visitors cannot analyse their own video.
- Sample angles are 2-D; clips are 4–9 s with 1–2 repetitions.
- Out-of-frame and occluded joints are guessed (see above).
- Live mode: one person; depends on the device; first use downloads ~19 MB.
- A hidden tab stops the camera session; it must be restarted by tapping (by design).
- The sample clip autoplays muted; where the browser refuses (Low Power Mode, reduced
  motion) the poster with its skeleton and the full analysis are shown with a play button.

## Verification

Done (2026-12-31, headless browsers):

- `make lint` and `make typecheck` clean; `make assets-check` no errors or warnings.
- `npx vitest run` — 498 tests pass (120 in this demo). `uv run pytest tests/test_motion_coach.py` — 12 pass.
- `E2E_PORT=4183 npx playwright test motion-coach` — 60 pass, 4 skipped (the two
  fake-device tests are Chromium-only) on desktop/mobile Chromium and WebKit. Covers: the
  analysis is on screen without any model download or camera request; the clip plays and the
  counter counts up; target slider changes verdicts; tapping a repetition and the timeline
  seek; all three samples; ja/en; a clip that cannot be played; a missing pose file with
  retry; camera not requested before the tap; denied permission; missing model file;
  stalled download → timeout after 20 s; with a person in view the model downloads with
  progress, runs, finds the pose (all four projects) and counts arm raises (Chromium);
  "Run on CPU"; tracks stopped on stop, hidden tab, mode switch and page leave; no
  third-party requests.
- In those tests the camera is replaced by a canvas stream: the sample clip in Chromium, a
  still frame of it in WebKit (headless WebKit's canvas streams are black when fed a video).
- Screenshots at 390×844 and 1440×900 (`outputs/motion-coach/review-*.png`) were looked at
  for the three samples and the camera mode.
- Measured inference rate in headless browsers with software rendering — **not a phone
  measurement**: 2–4 fps.

Not verified:

- **Real iPhone Safari**: muted autoplay of the sample, `requestVideoFrameCallback` sync,
  seeking latency, and everything in camera mode (permission flow, front/back switch,
  orientation change, WebGL delegate, memory, actual fps). Emulated WebKit is not an iPhone.
- A real camera with a real person (only the stand-in streams above).
- Every automatic GPU→CPU fallback (at creation, at inference, on `webglcontextlost`) in a
  browser: the headless GPU delegate never failed, and there is no way to make it fail on
  demand. Only the manual "Run on CPU" switch, which uses the same CPU path, is exercised.
- Safari < 16 (WebAssembly under this CSP), landscape phone layout, `http://` contexts.
- The pose challenge end to end (unit-tested only).
