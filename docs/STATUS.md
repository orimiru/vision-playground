# Status

Last updated: 2026-12-29. States: `TODO` · `IN_PROGRESS` · `BLOCKED` · `READY` (built and
checked by the builder) · `VERIFIED` (independently re-checked by the lead session).
Nothing is marked done on the strength of "the code exists".

## Demos

| Demo | UI | Pipeline | Assets | Test | Mobile | License | Status |
|---|---|---|---|---|---|---|---|
| 01 count-anything | VERIFIED | VERIFIED | READY (2 strong samples: vegetable-stand, tools; push-pins is weak) | VERIFIED (unit + e2e ×4 profiles) | READY (emulated 390 px; real iPhone not tested) | READY (see audit open points) | READY |
| 02 change-detection | VERIFIED | VERIFIED | READY (4 partly synthetic pairs — real CC0 photo + scripted edits; no real two-shot pair) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated) | READY (trademarks in photos, see audit) | READY |
| 03 empty-room | VERIFIED | VERIFIED (Grounding DINO → SAM 2.1 → LaMa / SDXL inpainting with hallucination check; 5 labels and 1 candidate hand-curated, flagged in the data) | READY (living-room and bedroom good; office offers only 3 pieces — shelf and trunk were dropped because removal looked bad; some mixed selections show small artefacts) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; pinch zoom untested on a device) | READY (SDXL is Open RAIL++-M, see audit) | READY |
| 04 video-manual | VERIFIED | VERIFIED (runs; **text quality is draft-level** — roughly a third of steps wrong or vague) | READY (3 clips: coffee good, steak weak, chip mixed; no packing/assembly clip) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; iPhone video/print untested) | VERIFIED (CC BY attribution shown) | IN_PROGRESS (shown as beta) |
| 05 measure-anything | VERIFIED | VERIFIED | VERIFIED (2 rendered planar scenes with ground truth, 2 TUM RGB-D frames) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; real iPhone not tested) | READY (office frame: incidental logo, see audit) | READY |
| 06 paper-to-excel | VERIFIED | VERIFIED (CPU OCR) | READY (3 synthetic documents; no real photos or real handwriting) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated) | VERIFIED | READY |
| 07 find-anything | VERIFIED | VERIFIED (SAM 2.1 + SigLIP 2) | READY (4 photos; no product shelf; `work-desk` should be replaced; precomputed words only — no free text) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated) | READY (see audit) | READY |
| 08 product-studio | VERIFIED | VERIFIED (BiRefNet_HR, child process) | VERIFIED (4 CC0 photos; quality judged by eye only) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; real-phone frame rate and Safari PNG-only fallback untested) | READY | READY |
| 09 motion-coach | VERIFIED (sample video) / READY (live camera: fake device only) | n/a (on-device) | VERIFIED (2 public-domain clips, self-hosted model + wasm) | VERIFIED (unit + e2e re-run by lead) | **TODO — never run on a real phone; the flagship use case** | READY (see audit open points) | IN_PROGRESS (shown as beta) |
| 10 image-to-3d | VERIFIED | VERIFIED (TRELLIS, child process) | VERIFIED (4 samples, ~1 MB GLB each) | VERIFIED (unit + e2e ×4 profiles re-run by lead) | READY (emulated; pinch/pan untested on a device) | READY | READY |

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
| RTX 5080 usable from torch | yes, through the user-space override (driver upgraded without reboot) |
| Forbidden environments | none contacted; no cloud credentials read |
