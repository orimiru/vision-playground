# Status

Last updated: 2026-12-29. States: `TODO` · `IN_PROGRESS` · `BLOCKED` · `READY` (built and
checked by the builder) · `VERIFIED` (independently re-checked by the lead session).
Nothing is marked done on the strength of "the code exists".

## Demos

Display order on the site is set by `order` in each demo's `metadata.ts` (most striking and complete first); rows here are in the order the demos were built.

| Demo | UI | Pipeline | Assets | Test | Mobile | License | Status |
|---|---|---|---|---|---|---|---|
| count-anything | VERIFIED | VERIFIED | READY (2 samples: tools first, then vegetable-stand; the weak push-pins sample was removed) | VERIFIED (unit + e2e ×4 profiles) | READY (emulated 390 px; real iPhone not tested) | READY (see audit open points) | READY |
| change-detection | VERIFIED | VERIFIED | READY (4 partly synthetic pairs — real CC0 photo + scripted edits; no real two-shot pair) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated) | READY (trademarks in photos, see audit) | READY |
| empty-room | VERIFIED | VERIFIED (Grounding DINO → SAM 2.1 → LaMa / SDXL inpainting with hallucination check; 5 labels and 1 candidate hand-curated, flagged in the data) | READY (living-room and bedroom good; office offers only 3 pieces — shelf and trunk were dropped because removal looked bad; some mixed selections show small artefacts) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; pinch zoom untested on a device) | READY (SDXL is Open RAIL++-M, see audit) | READY |
| video-manual | VERIFIED | **NOT PUBLISHED** since 2026-12-31 (`unlisted: true`; owner's decision until better footage exists). VERIFIED (runs; **quality is draft-level**: on our own check 3 right / 4 partly / 3 wrong of 10 steps, shown on the page) | READY (2 caption-free clips: laptop teardown, lab gel set-up; no audio, overlaid graphics cut or blurred) | VERIFIED (pytest 55, Vitest 28 re-run by lead; e2e 44 ×4 profiles) | READY (emulated; iPhone video/print untested) | VERIFIED (CC BY attribution shown; one Commons review pending) | IN_PROGRESS (shown as beta; not good enough to lead with) |
| measure-anything | VERIFIED | VERIFIED | VERIFIED (2 rendered planar scenes with ground truth, 2 TUM RGB-D frames) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; real iPhone not tested) | READY (office frame: incidental logo, see audit) | READY |
| paper-to-excel | VERIFIED | VERIFIED (CPU OCR) | READY (3 synthetic documents; no real photos or real handwriting) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated) | VERIFIED | READY — plus on-device "your own photo" mode (PP-OCRv5 mobile in the browser, classical steps ported to TypeScript): browser-measured cell match 97.9 / 100 / 97.4 % on the three synthetic samples; breaks on blur, hard shadows and sideways pages; **real photographs and a real phone not verified** |
| find-anything | VERIFIED | VERIFIED (SAM 2.1 + SigLIP 2) | READY (4 photos; no product shelf; `work-desk` should be replaced; precomputed words only — no free text) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated) | READY (see audit) | READY |
| product-studio | VERIFIED | VERIFIED (BiRefNet_HR, child process) | VERIFIED (4 CC0 photos; quality judged by eye only) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; real-phone frame rate and Safari PNG-only fallback untested) | READY | READY — plus on-device "your own photo" mode (U²-Netp in the browser): browser IoU vs the published cut-outs 0.991 / 0.987 / 0.961 / 0.502 (glass bottle dropped, as expected); **not verified on a real phone** |
| motion-coach | VERIFIED (sample analysis) / READY (live camera: canvas stream only) | VERIFIED (ViTPose+ keypoints for the sample clips; analysis runs in the browser) | VERIFIED (3 public-domain 720p clips, faces blurred, clothing wordmark removed; lite model + wasm self-hosted) | VERIFIED (unit 120 + e2e 60 ×4 profiles re-run by lead) | Model load confirmed by the owner on a real phone (2026-12-31, old version); the reworked page is **not yet checked on a device** | READY (see audit open points) | IN_PROGRESS (shown as beta) |
| image-to-3d | VERIFIED | VERIFIED (TRELLIS, child process) | VERIFIED (4 samples, ~1 MB GLB each) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; pinch/pan untested on a device) | READY | READY |
| pick-and-place | VERIFIED | VERIFIED (Isaac Sim 6.2: PhysX on CPU, RTX camera render; perception/IK/planning are our own classical code — **no learned model**) | VERIFIED (3 scenes, 20/20 objects in the right tray; simulated depth has no sensor noise) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; 3D frame rate on a real phone untested) | READY (NVIDIA terms accepted by the owner; not read in full, see audit) | READY |
| robot-rl | VERIFIED | VERIFIED (PPO on 4096 GPU-simulated arms in Isaac Sim; **learned policy**; one seed) | VERIFIED (1 sample; final policy 98/100 on the fixed test set, 992/1000 on a further stress set; a real failure case is shown) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; frame rate of the 16-arm view on a real phone untested) | READY (same NVIDIA-terms reading as pick-and-place) | READY |
| robot-il | VERIFIED | VERIFIED (Isaac Sim demonstrations by a scripted expert → image-based behaviour-cloning policy trained locally; **learned model**) | VERIFIED (1 sample; 50 unseen scenes per policy: 10 demos 16 %, 25 → 60 %, 50 → 92 %, 100 → 92 %, 200 → 98 %; one training seed each) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; on a phone the 3D view sits below the chart) | READY (same NVIDIA-terms reading as pick-and-place) | READY |
| anomaly-inspect | VERIFIED | VERIFIED (good-only memory bank on DINOv2 features; nothing tuned on the test set) | VERIFIED (4 VisA categories, all test images scored: image AUROC 0.980–0.993; at the default threshold 4–31 % of defects are missed, shown on the page) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated) | READY (CC BY 4.0 with attribution; see audit) | READY — plus on-device "your own photos" mode (DINOv2-S int8 in the browser, 2–8 good photos): browser scores within 0.2–6 % of the Python reference; image AUROC 0.956 with 4 good photos (0.929 under simulated hand-held capture) vs 0.987 precomputed; scores within about 10 % of the threshold are noise; **real photos and a real phone not verified** |
| room-3d | VERIFIED | VERIFIED (3D Gaussian splatting fitted to RGB-D keyframes; depth and camera poses come from the dataset's sensor, not from photos alone) | READY (1 whole office room + 2 desk-scale scenes; soft 640×480 source; `room` frays from above and has gaps (windows, ceiling, a removed person); `office` has a fringe of stray splats; held-out PSNR 17.6 / 19.9 / 21.7 dB) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | TODO (frame rate with ~150k splats on a real phone unknown) | READY (CC BY 4.0 with attribution; trademarks in scenes, see audit) | IN_PROGRESS (shown as beta) |
| load-rate | VERIFIED | VERIFIED (fill rate from simulated depth cameras by geometry; SAM 2.1 only picks cartons) | VERIFIED (4 simulated scenes with exact ground truth: error −0.1…+1.9 points; 60 further random scenes: mean 0.67, max 3.4 points; cartons loaded touching — with 2–4 cm gaps it reads ≈ 5 points high) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated) | VERIFIED (own renders) | READY |
| cad-agent | VERIFIED | VERIFIED (SolidCraft 0.77.0 CLI on CPU replays commands an AI agent wrote at development time; **no AI or model runs in the pipeline**) | VERIFIED (4 parts, 30 step builds + 36 variants; every build passes an independent closed-solid / volume check, STEP files also validated with OpenCascade; parts are plausible, not engineered) | VERIFIED (unit + e2e ×4 profiles) | READY (emulated; pinch/pan and 3D frame rate untested on a device) | READY (SolidCraft named in plain text only; see audit) | READY |

## Foundation

| Area | State | Notes |
|---|---|---|
| Frontend shell, pages, ja/en, logo, hero | VERIFIED | screenshots reviewed at 390 and 1440 px |
| Demo registry + generic demo page | VERIFIED | exercised by count-anything e2e (samples, reload, bad sample id, failed asset) |
| Manifest schema (Python + TS parity) | VERIFIED | shared fixtures pass on both sides |
| GPU lock / cache / runner | VERIFIED | pytest (lock exclusivity, crash release, cache invalidation, atomic publish) + real runs |
| `make` targets | READY | setup, dev, build, test, e2e, lint, typecheck, infer, status, gpu-status, assets-check, report used; `make check` passes over the whole repo with all ten demos (2026-12-29) |
| CI / deploy workflows | READY | written, never run (nothing has been pushed) |
| Real-device Safari | TODO | only Playwright WebKit emulation so far |
| Site-wide Content-Security-Policy | VERIFIED | build-time meta tag, self-only; e2e asserts no third-party requests |
| Git | BLOCKED | no repo-local identity set → no commits yet (owner decision) |

## Environment

| Item | State |
|---|---|
| project GPU usable from torch | yes, through the user-space override (driver upgraded without reboot) |
| Forbidden environments | none contacted; no cloud credentials read |

## Repository and owner decisions

`main` is pushed to `origin` (first push 2026-12-29, at the owner's instruction, with a
repo-only SSH key set through `core.sshCommand` in the local git config). The repository
is public and the site is live at <https://orimiru.github.io/vision-playground/> (deployed
by the owner on 2026-12-29 from `9ad0de9`; every page checked on the live URL in desktop
Chromium and phone-size WebKit — loads, no failed assets, no third-party requests). Each further push, and publishing Pages, needs an explicit instruction.
CI is green on every push so far.

Settled: this PC is the owner's personal equipment. Open: contact details for
`frontend/src/config/site.ts`, the code licence, the sample choices listed in
`docs/LICENSE_AUDIT.md`, and an optional reboot (the running NVIDIA kernel module is
older than the installed libraries; the project works through `.tools/nvidia/`, see
TROUBLESHOOTING; a reboot ends every session on the machine).

## Last test results (2026-12-29)

- `make check` (on `dev`, sixteen demos): passed — ruff and oxlint clean, `tsc -b` clean,
  pytest 329 passed / 1 skipped, Vitest 446 passed, assets-check ok, production build ok
- `make e2e` (plain run): 468 passed, 164 skipped (opt-in screenshot tests; Chromium-only
  camera tests on WebKit) — desktop/mobile Chromium and WebKit, Pages-like server with the CSP.
  Two tests each failed once in full parallel runs and passed on rerun (timing); both were made more tolerant.
- Not run: real Safari / real iPhone; GPU-marked pytest in CI

Shared files with one editor at a time: `frontend/package.json`, lockfiles,
`pyproject.toml`, `uv.lock`, `pipelines/common/orimiru_common/*`,
`frontend/src/{lib,components,pages}`.
