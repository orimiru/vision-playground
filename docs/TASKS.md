# Tasks

Open work only. Completed items move to `CHANGELOG.md`. IDs are stable.

## P0 — blocks publishing

| ID | Task | Done when | Depends on |
|---|---|---|---|
| P0-03 | Optional: reboot to clear the NVIDIA driver/library mismatch (project works without it) | `nvidia-smi` works without the override | owner (other logins are affected) |

## P1 — main features

| ID | Task | Done when | Depends on |
|---|---|---|---|
| P1-02 | Better Count Anything samples (screws/tools flat-lay, product shelf without brands), ideally own photos | ≥ 3 samples where tapping one object selects its kind at the default threshold | photos |
| P1-06 | Real iPhone Safari pass over every demo | notes per demo in STATUS "Mobile" column | deployed preview or LAN dev server |
| P1-08 | Replace find-anything `work-desk` (private person's desk) and add a brand-free product shelf sample | own photos in place, pipeline re-run | photos |
| P1-09 | Empty Room: replace the `office` sample with a less cluttered room (only 3 removable pieces now); detect the bedroom sofa separately | "remove all" empties every sample | photos |
| P1-10 | Weak samples: empty-room `office`, find-anything `work-desk` (all shown last) and a third count-anything sample (push-pins was removed) | replaced with own footage/photos | photos |
| P1-07 | Contact channel in `frontend/src/config/site.ts` | owner-provided address/form set | owner |

## P2 — quality

| ID | Task | Done when | Depends on |
|---|---|---|---|
| P2-01 | Hand-counted ground truth and counting error for Count Anything | numbers in `docs/demos/count-anything.md` | P1-02 |
| P2-02 | Dependency licence report (npm + PyPI) | summary in LICENSE_AUDIT | — |
| P2-03 | Choose the repository's code licence | LICENSE file | owner |
| P2-04 | Open Graph image (card thumbnails are done) | link previews show a real result | — |
| P2-05 | Lighthouse/mobile performance pass; bundle-size budget in CI | numbers recorded | demos landed |
| P2-06 | Visual review at 430×932 and 768×1024 for the remaining demos (home, playground, count-anything, empty-room, find-anything, product-studio captured 2026-12-29; home, playground and empty-room looked at) | screenshots reviewed | — |
| P2-07 | Split the 584 kB main bundle and the 601 kB three.js chunk; drop the 9.4 MB "full" pose model if lite is enough | build has no chunk-size warning | — |
| P2-09 | Let a pipeline override or omit the published `durationSec` (pick-and-place needs two `make infer` passes today) | one pass; `make infer-all` from empty caches succeeds | — |
| P1-11 | room-3d: a better room (`room` from TUM `freiburg1_room` is in since 2026-12-30 but frays from above; owner's own phone walk-through with poses from pycolmap, or the MIT-licensed Eyeful Tower data if the owner allows the public S3 download); drop or fix the `office` fringe | a whole room, status ready | owner decision / capture |
| P1-12 | cad-agent: run on a real iPhone (pinch/pan, 3D frame rate); open the STEP/3MF once in a mainstream CAD program and a slicer; owner decisions (naming the AI model, CC0 for the CAD files, the SolidCraft credit) | checked on a device; decisions recorded | owner / device |
| P1-13 | video-manual: own footage (slow, close-up, one action per shot — packing a box, assembling a product) or a packing / machine-operation clip with a verifiable licence; second reviewer for the reference procedures | most steps right on the check; then remove `unlisted: true` from its metadata (the demo is held back from the site until then) and leave beta | owner footage |
| P1-14 | On-device modes on a real iPhone: does the runtime load (memory, worker, wasm SIMD), how long does a photo take, does the cache survive, camera capture and HEIC photos; paper-to-excel with real photographed forms (auto-rotation for sideways pages and a shadow-robust page detector are not there) | checked on a device; timings recorded | device |
| P2-10 | Robot demos: soft-object scene; more seeds and test scenes for robot-il/robot-rl (intervals overlap today); second task for each; a `robot` category instead of "geometry"; friendlier title for `Robot RL` | numbers and pages updated | — |
| P2-08 | `make report` should include child-process VRAM for empty-room (stored under `data.diffusionWorker`) | one number per demo | — |

## P3 — later

| ID | Task |
|---|---|
| P3-04 | Free-text search for Find Anything: in-browser text encoder (onnxruntime-web, Base-size SigLIP text tower with pruned vocabulary, JS tokenizer) with matching image embeddings |
| P3-05 | Shared SAM 2.1 adapter in `pipelines/common` and shared polygon/hit-test helpers in `src/lib` (currently duplicated by count-anything and find-anything) |
| P3-01 | Service worker for offline use at venues |
| P3-02 | Burst Super Resolution demo backing the hero animation with a real result |
| P3-03 | Remaining future demos in ROADMAP |
