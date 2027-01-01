# Changelog

Completed changes, newest first. (State → `docs/STATUS.md`, open work → `docs/TASKS.md`.)

## Unreleased

### 2026-12-29 — First impressions, on `dev`

- Stale statements corrected against the code and the published data: Robot RL (4,096 scene copies), Room 3D (per-sample counts, windows and timings), Empty Room (how the candidate is chosen), Image to 3D (generation time), Product Studio (cut-out sizes); model registry rows for count-anything, motion-coach, image-to-3d and room-3d; stale `Demo NN` numbers dropped from demo doc headings.
- The name of the allowed GPU is no longer in the repository: it is read from the git-ignored `gpu.local` (or `ORIMIRU_ALLOWED_GPU`); without it no GPU job starts (rule 11).
- `anomaly-inspect`: "Try it with your own photos" (On-device AI) — register 2–8 good photos, check another, heat map of areas that differ; reproducible int8 export script; `PhotoInput` gains an optional `multiple`.
- The shared on-device badge hint no longer reads as if AI were running before the visitor starts it.
- `paper-to-excel`: "Try it with your own photo" (On-device AI) — in-browser OCR with PP-OCRv5 mobile models, TypeScript ports of page detection, rectification, lighting normalisation and ruled-grid detection, manual four-corner fallback, text-line list fallback, doubtful-reading warning.
- Shared on-device runtime (`src/lib/ondevice`, `OnDevice` / `PhotoInput` components, `docs/ONDEVICE.md`) and `product-studio` 1.1.0: "Try it with your own photo" — the cut-out is computed in the browser by U²-Netp; nothing is downloaded before an explicit tap (19 MB), cached afterwards.
- `video-manual` is held back from the published site (`unlisted: true`: no card, no page, files left out of the build) until footage that gives a presentable result is ready; the code, pipeline and tests stay. New `unlisted` flag in demo metadata.
- `video-manual` v2: the captioned samples are replaced by two caption-free work clips; six-stage watch → plan → write pipeline on Qwen3.5-9B; per-step tools and check point; the model's observation notes are shown; reference procedures and per-step verdicts, with the counts on the page (3 right / 4 partly / 3 wrong of 10); stays beta.
- `motion-coach` 0.2.0: the default is now a replay of precomputed pose tracks with in-browser analysis (reps, tempo, range of motion, posture shares, adjustable target line); three new 720p samples (lunge, lift from the floor, overhead press) with blurred faces; live camera kept as an optional on-device mode with real download progress, stall timeout, GPU→CPU fallback and a visible diagnostics line; the full model variant was removed.
- Fix: the pose model files were git-ignored and missing from the live site ("could not load the AI model"); ignore rules anchored to the repo root, test added.
- `cad-agent`: new demo "AI-built CAD Parts" — four parts modelled from written requests by an AI agent issuing SolidCraft commands at development time; step replay, 9 precomputed parametric variants each with measured size/volume/weight, STEP + 3MF downloads, independent geometry check on every build (5.5 MB). Shown second in the list.
- `load-rate`: fill rate of a truck bed, roll cage or pallet from simulated depth cameras, with estimate vs known truth (error within 2 points on the published scenes), a height map and a 3D view.
- Final display order for sixteen demos; README demo tables regenerated.
- `room-3d`: a whole office room (`room`, TUM `freiburg1_room`) added as the first sample; a person visible in the recording is removed from the data and the model.
- `room-3d` (beta): two desk-scale scenes reconstructed with 3D Gaussian splatting from RGB-D keyframes, viewable in the browser with our own splat renderer; not yet a whole room.
- `anomaly-inspect`: visual inspection trained on good products only (DINOv2 patch memory), on four VisA categories with a live threshold, misses and false alarms shown.
- Demo order changed so the most striking, complete demos come first (Empty Room AI opens the list; Count Anything is 11th; the two beta demos are last).
- Image to 3D opens on a harder object, a Meissen candelabrum with a parrot (thin branches, holes, mixed materials); a microscope was added too. The four earlier samples are byte-identical.

### 2026-12-29 — Learning by trial and error (demo 12), on `dev`

- `robot-rl`: a Franka arm learns to grasp and lift a cube with PPO on 4096 GPU-simulated environments in Isaac Sim; seven training stages replay as a grid of 16 arms or a single arm, tied to the learning curve (final policy 98/100, 992/1000 on a stress set; a failure is shown).
- GPU PhysX works without a reboot through the staged driver libraries.

### 2026-12-29 — Learning from demonstrations (demo 13), on `dev`

- `robot-il`: 230 demonstrations collected in Isaac Sim from a scripted expert, an image-based behaviour-cloning policy trained locally for 10/25/50/100/200 demonstrations, each evaluated on the same 50 unseen scenes (16 % → 98 %); every test episode is replayable in 3D.
- The `simulation` badge hint no longer says "not an AI model's output" (wrong for demos with a learned policy); each robot demo states what is learned.

### 2026-12-29 — Pick and Place (demo 11), on `dev`

- Vision-guided pick and place simulated in NVIDIA Isaac Sim 6.2 (Franka arm, depth camera → point cloud → detection → grasp → sort into trays), replayed in the browser in 3D; three scenes, 20/20 objects placed correctly.
- New result-type badge `simulation` ("Precomputed Simulation Results") so a demo without a learned model is not labelled as AI results.
- Isaac runs without a reboot through matching driver libraries staged under `.tools/nvidia/`.

### 2026-12-29 — Published

- Site live on GitHub Pages; README links to it with a QR code (`docs/assets/qr-site.png`).
- Deep links answer 200: the build writes one `<route>.html` per page instead of relying on the 404 fallback alone (which made link previews and crawlers see dead pages).

### 2026-12-29 — Pre-publish verification

- Fixed: the ImageStage zoom buttons sat over the image and, at phone width, hid objects and swallowed taps (a Count Anything tap zoomed instead of counting). They now sit in a row below the image.
- Review specs: `review-count` scrolls the stage into view and names screenshots per browser profile; new `review-motion` captures the in-browser pose result.
- Samples are ordered for first-time visitors (`sampleOrder` in each demo's `metadata.ts`, clearest result first): count-anything opens on `tools`, paper-to-excel on `order-form`, find-anything on `tool-wall`; the weak `slicing-steak`, `office` (empty-room) and `work-desk` samples are shown last. The count-anything `push-pins` sample was removed.
- Full run with every review switch on (before the reordering): e2e 478 passed / 6 skipped; `make check` green. Report written to `outputs/verification/index.html` (git-ignored).

### 2026-12-29 — All ten demos landed

- Measure Anything (ArUco/homography + RGB-D samples), Paper to Excel (PP-OCRv5, xlsx/csv export), Motion Coach (MediaPipe pose in the browser, beta), Spot the Difference (SIFT alignment + DINOv2 feature diff)
- Image to 3D (TRELLIS → GLB viewer), Video to Manual (DINOv2 segmentation + Qwen3-VL step text, beta), Product Studio (BiRefNet_HR matte + in-browser compositing), Find Anything (SAM 2.1 + SigLIP 2, ja/en word search)
- Empty Room AI (Grounding DINO + SAM 2.1 + LaMa/SDXL inpainting, per-object patches composed in the browser)
- Build-time Content-Security-Policy; GitHub-Pages-like static server for e2e; per-port e2e output; thumbnails on every demo card
- oxlint no longer scans `public/` (vendored wasm) or build output
- Whole repo: `make check` green (pytest 220 passed / 1 skipped, Vitest 356 passed), `make e2e` 324 passed / 156 skipped on four browser profiles

### 2026-12-28 — Foundation and first vertical slice

- Environment audit; project-local Node (`.tools/`), uv Python 3.12 env, PyTorch 2.14.1+cu130 verified on the project GPU (sm_120)
- No-root workarounds: matching NVIDIA user-space libraries (driver upgraded without reboot); WebKit codec libraries for Playwright
- Frontend foundation: React 19 + TypeScript strict + Vite 8 + Tailwind 4; design tokens; logo and favicon; hero concept animation; Home / Playground / Projects / About / Contact; ja/en
- Demo registry (folder-discovered, lazy chunks), generic demo page (samples, manifest validation, loading/error/retry, error boundary, fixed page order)
- Shared components: ImageStage (pinch zoom, pan, tap), BeforeAfterSlider, controls, states, contact CTA
- Pipeline foundation: machine-wide GPU flock (single-allowed-GPU), content-addressed cache, runner with atomic publish and job log, AssetWriter, manifest schema v1 shared by Python (jsonschema) and TypeScript (Zod) with common fixtures
- Makefile task runner, doctor script, demo scaffolding, CI and (manual) Pages deploy workflows
- Count Anything: SAM 2.1 + DINOv2 pipeline, three samples, interactive similarity counting UI, unit + e2e tests
- Documentation set under `docs/`, five ADRs
