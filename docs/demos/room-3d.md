# Room 3D

A hand-held walk around a scene (a few hundred photos with measured depth and tracked camera
positions) becomes a 3D Gaussian-splat model; the visitor follows the camera's route, looks
around, compares any source photo with the 3D from the same spot, or spins the whole model
from above. Fitting is precomputed on the local RTX 5080; the browser loads ~2.5 MB per scene
and renders it with its own WebGL2 splat renderer (plain three.js, no extra library).

**What this is — and is not.** It is a real multi-view reconstruction: every Gaussian is
constrained by many photos. It is *not* "photos only": the dataset supplies depth from an
RGB-D sensor and camera poses from a motion-capture system, and both are used. It is also not
a full room scan — only the region measured by enough photos is kept. The page says all three.

## Method choice and licence readings (read on 2026-12-29)

| Candidate | Licence found at the source | Decision |
|---|---|---|
| **TUM RGB-D benchmark** (TUM Computer Vision Group) — https://cvg.cit.tum.de/data/datasets/rgbd-dataset | "licensed under a Creative Commons 4.0 Attribution License (CC BY 4.0)" (dataset page; "unless stated otherwise"). Commercial use and redistribution of derivatives allowed with attribution and a statement of changes. | **Used** (already used by measure-anything). Attribution and changes are in every manifest and shown under "Data & models". |
| **gsplat 1.5.3** — https://github.com/nerfstudio-project/gsplat | Apache-2.0 (repo sidebar/README; PyPI `gsplat==1.5.3`). The README lists no non-commercial component. | **Used** for fitting (offline only; nothing of it is shipped). |
| Eyeful Tower (Meta) — https://github.com/facebookresearch/EyefulTower | README changelog, 2026-03-11: "relicensed all content under the MIT license"; LICENSE is MIT. Real rooms, calibrated multi-camera rig, metric poses, COLMAP exports. | **Not downloaded.** The only host is a public AWS S3 bucket (`fb-baas-…s3.amazonaws.com`, anonymous HTTPS). AGENTS.md hard constraint 2 forbids connecting to AWS S3; whether an anonymous public-dataset download counts is the owner's call. Best upgrade path — see "Open points". |
| Mip-NeRF 360 scenes (room, kitchen, …) — https://jonbarron.info/mipnerf360/ | No licence or terms stated for the data. | Rejected: unknown terms. |
| Tanks and Temples — https://www.tanksandtemples.org/license/ | Page states CC BY 4.0 *and* "for the sole purpose of performing non-commercial scientific research … Any other use, in particular any use for commercial purposes, is prohibited." | Rejected: contradictory, non-commercial clause. |
| DUSt3R / MASt3R | CC BY-NC-SA 4.0 (as stated in the task brief; not re-read) | Not used. No learned pose/depth model is needed here. |
| ScanNet, Replica, Matterport3D, ETH3D, ARKitScenes | research-only / non-commercial (as stated in the task brief and commonly documented; not re-read) | Not used. |
| Single-image depth relief from the CC0 room photos (fallback in the brief) | — | Not needed: a licence-clean multi-view path exists. |

No pretrained network is used anywhere in this demo. The "model" is the per-scene set of
Gaussians, optimised from the dataset's own photos and measurements.

Build-time tools (not shipped, not in the published data): `nvidia-cuda-nvcc`, `-crt`,
`-nvvm`, `-cccl` 13.0.x from PyPI (NVIDIA proprietary licence, used only to compile gsplat's
CUDA rasteriser once on this PC); `torch 2.14.1+cu130`; OpenCV; SciPy.

## Data

Sequences (640×480 colour at 30 Hz, structured-light depth registered to colour, camera pose
at 100 Hz from motion capture). Archives are verified against the SHA-256 in
`pipelines/room-3d/samples.json`.

| Sample | Sequence | Frames (usable¹) | Duration |
|---|---|---|---|
| `room` | `freiburg1_room` (sha256 `5ace47a1…`) | 1,362 (1,362) | 45.4 s |
| `desk` | `freiburg2_desk` (sha256 `1a0756d7…`) | 2,965 (2,201) | 98.8 s |
| `office` | `freiburg3_long_office_household` (sha256 `c7cd8e1a…`) | 2,585 (2,485) | 87.1 s |

`room` is a fast sweep around a whole office room, so no part of it is seen by many photos.
It uses its own settings (`train` in `samples.json`): 450 keyframes instead of 280, a voxel
belongs to the model when 0.8 % of the photos (3) measured it instead of 6 %, up to 400k
Gaussians, 30k steps. With the shared defaults most route positions looked at empty space;
a stricter rule (2 %, max. Gaussian size 8 cm) was also tried and was worse (held-out PSNR
14.6 dB, depth error 10.7 cm) — recorded under `tried` in `samples.json`.

**A recognisable person stands in this recording** (keyframes 247–281, face visible). CC BY
covers the dataset authors' copyright, not that person's likeness, so they are removed:
those keyframes are neither used for fitting nor published, and a vertical cylinder (0.45 m
radius) at the spot where they stood is cut out of the model region, so that no other photo
can put them into the model (checked: the fitted model has 12 Gaussians in that cylinder,
all at its rim; the review renders and screenshots show an empty gap there). Keyframes
59–70, 345–348 and 392–397 look at windows or the ceiling, where the sensor measured
nothing, and are dropped as well (they rendered as black). 393 keyframes remain: 344 fit the
model, 49 are held out.

¹ with a depth frame within 20 ms and a pose interpolated across a tracker gap of ≤ 50 ms.

`fetch_data.py` cuts each sequence into 280 equal windows and keeps the sharpest frame of
each (variance of the Laplacian). Every 8th keyframe (35) is held out: never shown to the
optimiser, used only for the quality numbers. 245 are used for fitting.

## Pipeline (`pipelines/room-3d/`)

1. **Load** (`worker.py`): lens distortion removed for the freiburg1/2 cameras with the
   dataset's calibration (depth remapped with nearest neighbour so depths are never blended
   across an edge); depth beyond 6 m discarded.
2. **Well-observed region** (`r3d_geometry.py`): depth is back-projected into 4 cm voxels; a
   voxel belongs to the model when at least `regionMinShare` of the photos measured it; the
   largest connected blob is kept. Per photo this gives three pixel classes: *inside* (colour,
   depth and "must be solid" are trained), *measured background* (trained to stay empty),
   *no measurement* (colour is trained only within 12 px of the region — depth sensors drop
   out on dark screens and at edges — otherwise ignored).
3. **Fit** (gsplat, GPU): Gaussians start at the voxel-averaged depth points (2 cm, seen ≥ 2
   times). 20,000 steps, one photo per step, MCMC densification with the count capped at
   200,000. Loss = 0.8·L1 + 0.2·(1 − SSIM) + 0.3·depth L1 + empty/solid terms + MCMC's
   opacity and scale regularisers. A per-photo exposure gain/offset absorbs the camera's
   auto-exposure. Every 100 steps, Gaussians outside the region (+1 voxel), larger than 12 cm
   (σ) or needle-shaped (longest axis > 6× the second and > 3 cm) are made transparent; MCMC
   then relocates them to where detail is missing. No spherical harmonics: one colour each.
4. **Evaluate** on the held-out photos, after the final clean-up (so the numbers describe
   what is published). Review renders go to `outputs/room-3d/<sample>/`.
5. **Export** (`pipeline.py`, CPU): drop opacity < 0.02, rotate to a y-up frame with the
   floor at y = 0, order by importance (opacity × area), pack to 17 bytes per Gaussian.

`make infer DEMO=room-3d` runs it (GPU lock via the runner; the worker runs in this folder's
own uv env and reports its peak VRAM through `Result.peak_vram_mb`). The fitted raw output is
cached in `data/intermediate/room-3d/<sample>/`, so export-only changes do not need the GPU.

## Measured (RTX 5080, 2026-12-29)

| Sample | Gaussians published | Fit (GPU) | Whole worker run | Peak VRAM | Held-out PSNR | SSIM | Depth error | Splat data | Sample folder |
|---|---|---|---|---|---|---|---|---|---|
| `room` | 237,151 | 297.5 s | — | 2,894 MB | 17.55 dB | 0.770 | 1.9 cm | 4.03 MB | 4.2 MB |
| `desk` | 155,286 | 228.6 s | 243.6 s | 2,078 MB | 19.85 dB | 0.796 | 1.6 cm | 2.64 MB | 2.86 MB |
| `office` | 152,625 | 195.2 s | 210.9 s | 2,078 MB | 21.72 dB | 0.839 | 1.2 cm | 2.59 MB | 2.78 MB |

Demo total on disk: 9.8 MB (`make assets-check`). Camera route: 17.8 m (`desk`), 22.0 m
(`office`). Reconstructed region (1st–99th percentile box): 2.4 × 2.4 × 1.3 m and
3.3 × 2.7 × 1.5 m.


- PSNR/SSIM/depth error are computed on the pixels inside the well-observed region of the 35
  held-out photos, without the per-photo exposure correction (which is why PSNR is modest:
  the sensor's auto-exposure differs from photo to photo, and the source video is soft).
- Depth error = median |rendered depth − sensor depth| per held-out photo, averaged. It says
  the model agrees with the sensor to about a centimetre; it is **not** an accuracy claim
  against a tape measure (the sensor itself has centimetre-level error at 1–3 m).
- VRAM is the worker's peak *reserved* by torch. `NEED_FREE_MB` is 6000.
- First use compiles gsplat's CUDA extension (≈ 40 s, CPU only): `uv run --project
  pipelines/room-3d python pipelines/room-3d/worker.py build`.

## Published format

Per sample (`frontend/public/demos/room-3d/<sample>/`), all little-endian, C order:

| Asset | dtype, shape | Meaning |
|---|---|---|
| `positions.u16` | uint16 [N,3] | centre = `boundsMin + v / 65535 · (boundsMax − boundsMin)` (metres) |
| `scales.u8` | uint8 [N,3] | σ = `exp(logScaleMin + v / 255 · (logScaleMax − logScaleMin))` metres, along the rotated axes |
| `rotations.u8` | uint8 [N,4] | quaternion (w, x, y, z) = `v / 127.5 − 1`, normalise |
| `colors.u8` | uint8 [N,4] | sRGB colour (blend without linearising) and opacity |
| `photo-00…11.webp` | 480×360 | 12 of the source photos, evenly spaced along the route |
| `depth.webp` | 480×360 | colour-coded sensor depth of the first strip photo |
| `thumb.webp` | 320×240 | rendering of the fitted model |

`manifest.data`: `splats` (count, bounds, log-scale range), `camera.fovYDeg` (capture
camera), `cameras[]` (three.js pose per keyframe: `p`, `q` = x, y, z, w; `heldOut`),
`photos[]` (asset key + camera index), `capture`, `extentM`, `quality`, `fitting`.

**Frame**: right-handed, y up, metres; y = 0 is the estimated floor, x/z centred on the median
Gaussian. It is the dataset's motion-capture frame (z up) rotated by (x, y, z) → (x, z, −y).
**Scale** is metric because the depth sensor and the motion capture are; nothing is estimated.

## Frontend (`frontend/src/demos/room-3d/`)

- `SplatViewer.tsx` — Gaussians in one RGBA32F data texture (3 texels each: centre, 6
  covariance terms) and one RGBA8 texture; one instanced quad per Gaussian; the vertex shader
  projects the 3D covariance to a screen-space ellipse (same 0.3 px low-pass as the
  optimiser); premultiplied back-to-front blending. Draw order: 16-bit counting sort on the
  CPU, redone only when the viewing direction changes. Renders on demand; the loop runs only
  during the tour or a glide and stops when the tab or the stage is hidden. Pixel ratio ≤ 2.
- **Follow the path** (default): the camera stays on the captured route (Catmull-Rom through
  the photo positions). Drag = look around (±50° / ±30°), pinch or +/− = step 0.3 m forward
  to 0.6 m back. These limits are deliberate: views near a photographed view are the ones
  that hold up.
- **Source photos**: tapping one glides to its camera pose; "Overlay the photo" then lays the
  real photo over the canvas (same field of view and 4:3 aspect, so they line up).
- **From above**: orbit the whole model (elevation 12–85°), with the route drawn in.
- "How it was made" strip: photos → depth + route map → model, with the numbers above.
- No new npm dependency. `splat-logic.ts` holds the pure logic (decode, sort, path, look,
  orbit, map) with Vitest tests.

## Quality assessment (from looking at the renders and screenshots)

Looked at: `outputs/room-3d/<sample>/heldout_photo-render-diff.jpg` (held-out photo | render |
difference), `novel_views.jpg` (8 route positions × 4 offsets: on the route, 0.5 m back,
±0.4 m sideways with ±20° yaw), `overview.jpg` (four views from 2.6 m above), and browser
screenshots `shot_<project>_*.png` at 390×844 and 1440×900 in Chromium and WebKit.

- **`room`** (first; added 2026-12-30): a real room — two rows of desks, windows, shelves, a
  cabinet, about 4.7 × 5.6 m of reconstructed area. On the route it reads as a soft photo
  (laptops, monitors, books, the plush bear, floor). It is the weakest of the three in
  numbers (17.6 dB) and from above: the L-shaped room is recognisable, but walls and
  shelves seen only once at a grazing angle fray into streaks, the windows and the ceiling
  are empty, and there is a gap where the person was removed. Stays `beta`.
- **`desk`** (second): on the route it reads as a soft photo — monitor, keyboard, phone, cans,
  the plant with separate leaves, floor markings. Stepping back/sideways keeps it together;
  the far edge of the region ends in a soft ragged border against black. From above it is a
  clean "miniature": desk, plant, chair with the bear. Weak spots: the chair/bear side is
  smeared from some angles, the floor has brush-stroke texture, a small detached fragment
  (a checkered object at the region's edge) floats beside the desk.
- **`office`** (third): the two desk rows, monitors, books, chairs and the bear hold up on the
  route and from the long sides. **Visible flaw:** along the top edge of the partition between
  the desks (bottles, a globe — thin and transparent things) there is a fringe of white frayed
  splats, obvious in the overview from the short sides; floor edges are ragged. This is why
  the demo is `beta` and `office` is not first. Strictly applying "drop scenes with obvious
  floaters" would remove it and leave one scene — left for the lead/owner to decide.
- Both: sharpness is limited by the 640×480 hand-held source; text on books is not readable.
- Three settings were tried for the clean-up thresholds; tightening them (σ ≤ 8 cm, needle
  ratio 4) removed the floor and chair legs and was reverted.

## Limits (also on the page)

- Uses sensor depth and tracked poses, not photos alone. From plain phone photos an SfM step
  (e.g. COLMAP, BSD) or a phone's own AR tracking would have to supply the poses.
- Off the captured route the splats fray and gaps open; hence the movement limits.
- Outside the well-observed region the model is empty (black). Not a complete room.
- 640×480 source video from 2011: small text is unreadable; glass, glossy and thin things break.
- The "reconstructed area" figure is the 1st–99th percentile box of the Gaussians, not a floor plan.
- Not verified on a real iPhone. Headless Chromium renders it on the CPU (slow); the frame
  rate on a phone GPU has not been measured.

## Business applications

Real estate (walk a property once, let clients look around before visiting), renovation and
interiors (site survey kept in 3D, rough dimensions checked later), facility and site records
(state of a line, shop or construction site on a given day), insurance and damage assessment
(damage with its surroundings, shared with people who cannot visit). The capture device in a
real project would be a phone or tablet with a depth sensor, or a plain camera plus SfM.

## Open points

- **Better data needs the owner's decision**: Eyeful Tower (MIT) would give far more
  attractive rooms; it is only hosted on public AWS S3. With it, the same pipeline applies
  (it ships COLMAP poses; depth supervision would be dropped or replaced by SfM points).
- **Incidental trademarks and objects in the scenes** (CC BY covers the dataset authors'
  rights only): `desk` shows two soft-drink cans with a
  well-known red logo, a plush bear and a globe; `office` shows a supermarket-branded bag, a
  catalogue cover, a university robotics banner/posters, book covers, a plush bear in a
  striped sports shirt. Same class of question as the existing `rgbd-office` note in
  `LICENSE_AUDIT.md` (it is the same sequence). The owner decides; blurring is not practical
  in a 3D model.
- **Own capture** would remove both questions: a 1–2 minute phone walk-through of the owner's
  own room, poses from COLMAP (`pycolmap`, BSD) — not implemented here.
