# Demo 05 — Measure Anything

Tap two points on a picture and get the real-world distance (also multi-point path length
and polygon area). Two measurement modes; a sample is one or the other and the UI adapts
from `manifest.data.mode`.

| | Mode A — `planar` | Mode B — `rgbd` |
|---|---|---|
| Idea | marker of known size on a plane → homography | measured depth + intrinsics → 3-D points |
| Samples | `planar-desk`, `planar-floor` (rendered, exact ground truth) | `rgbd-cabinet`, `rgbd-office` (TUM RGB-D frames) |
| Measures | points **on the reference plane** only | any two pixels that have a depth reading |
| Learned model | none (`dataKind: classical-cv`) | none — sensor depth, unit-converted (`classical-cv`) |
| Accuracy shown | yes, against ground truth | no — the dataset has no object dimensions |

No monocular depth estimation is used anywhere in this demo. `depthKind` in the manifest
is the literal `"sensor"`; the Zod schema rejects anything else, so an estimated-depth
sample cannot be loaded by accident.

Inference modes: `precomputed` (calibration, marker detection, depth preparation) +
`interactive` (all distance/area maths runs in the browser after each tap).

## Conventions (both modes)

- Image coordinates are **continuous**: origin at the top-left corner of the image,
  x right, y down, pixel (col, row) has its centre at (col + 0.5, row + 0.5). This is what
  `ImageStage` reports for a tap. OpenCV uses integer pixel centres, so every OpenCV
  quantity is shifted by 0.5 px before publishing (`homography_cv_to_continuous`,
  `intrinsics_cv_to_continuous`).
- Internally the browser holds everything in metres / m²; mm, cm, m are display units.
- Python and TypeScript implement the same functions
  (`pipelines/measure-anything/ma_geometry.py` ↔ `frontend/src/demos/measure-anything/geometry.ts`)
  and are tested with the same numbers (`tests/test_measure_anything.py` ↔ `geometry.test.ts`).

## Mode A — planar measurement with a known reference

1. **Calibration.** 12 chessboard photos (9×6 inner corners, 30 mm squares) →
   `cv2.findChessboardCorners` + `cornerSubPix` → `cv2.calibrateCamera` (k1, k2, p1, p2; k3
   fixed at 0).
2. **Undistortion.** `cv2.undistort(photo, K, dist, newCameraMatrix=K)`. The **published
   `image.webp` is the undistorted photo**, so the browser needs no distortion coefficients.
3. **Marker detection.** `cv2.aruco.ArucoDetector`, `DICT_4X4_50`, sub-pixel corner
   refinement, on the undistorted image. The reference is a printed sheet with four markers
   at known positions (desk: A4 landscape, 45 mm markers, 12 mm margin; floor: A3 landscape,
   90 mm markers, 20 mm margin).
4. **Homography.** Least-squares `cv2.findHomography` from the 16 detected corners to their
   known positions on the sheet (mm; origin top-left corner of the sheet, x along its top
   edge, y along its left edge). Published as `data.homography`, 3×3 **row-major**:
   `[X, Y, W]ᵀ = H·[x, y, 1]ᵀ`, plane point = (X/W, Y/W) mm, for continuous coordinates of
   the published 1280×960 image.
5. **Distances / areas.** Distance = Euclidean norm between plane points; path = sum of
   segments; area = shoelace formula `½·|Σ(xᵢ·yᵢ₊₁ − xᵢ₊₁·yᵢ)|` (the signed value is positive
   for counter-clockwise order in a y-up frame).
6. **Validity polygon** (`data.planePolygon`). A tap is accepted only inside it; outside it
   is rejected as "off the reference plane". It is the intersection of: the photographed
   area after undistortion; pixels where one published pixel covers ≤ 10 mm on the plane
   (largest singular value of the homography's Jacobian — far, grazing regions are too
   coarse); and, for a bounded plane (the desk), the desk outline eroded by 3 px. **The desk
   outline comes from the scene definition, it is not detected.**
7. **Top view** (`top.webp`). The published image warped by H to a uniform scale:
   `pixel = (plane_mm − originMm) · pxPerMm`. Display only.

### The Mode A samples are rendered, not photographed

No camera is available to this project, so `generate_synthetic.py` renders the inputs
(`ma_render.py`, numpy + OpenCV only, fixed seeds, no third-party textures):

| Parameter | Value |
|---|---|
| Sensor | 1600×1200, fx = fy = 1240 px, cx = 806, cy = 594 |
| Lens distortion | k1 = −0.13, k2 = 0.04, p1 = 0.0008, p2 = −0.0005 (Brown–Conrady) |
| Rendering | ray-cast per sub-pixel (3×3 supersampling), inverse distortion iterated to 1e-10 |
| Object patches | 3 px/mm, bilinear |
| Lighting | Gaussian lamp falloff + ambient, warm white balance, lens vignetting |
| Blur / noise | Gaussian σ = 0.8 px; noise variance = 2.0² + 0.03·I (8-bit units) |
| Desk scene | 1400×700 mm wood desk 720 mm above a carpet; camera at (50, −650, 770) mm looking at (0, −35, 0), roll −2° |
| Floor scene | 300 mm tiles with 5 mm grout; camera at (0, −1500, 1450) mm looking at (0, 300, 0), roll 1.5° |
| Known objects | card 85.6×54.0 mm, A4 210×297 mm, ruler 0–300 mm, box 320×230 mm; parcel 600×400 mm, tape 1000 mm, 3 tiles = 900 mm |

All objects are flat (drawn on the plane). The pipeline **detects** the chessboards and
the markers from the rendered PNGs; `scene.json` (ground truth) is used only for: the print
layout of the reference sheet, the list of known lengths and their exact image positions,
the error evaluation, and the desk outline. The UI labels these samples
"reference markers (synthetic scene)" and the manifest source is `origin: synthetic`.

### Measured error (run `uv run --no-sync python pipelines/measure-anything/evaluate.py`)

Calibration: RMS reprojection 0.083 px over 12 views; estimated fx, fy = 1239.5, 1239.5
(true 1240); cx, cy = 806.6, 594.1 (true 806, 594); k1, k2 = −0.132, 0.050 (true −0.13, 0.04).

Measured with the detected homography **at the exact image positions of the known
corners** (so tapping error is excluded):

| Scene | Reference | True | Measured | Error | Error with marker id 0 only |
|---|---|---|---|---|---|
| desk | card, long edge | 85.6 mm | 85.5 | −0.07 % | +0.90 % |
| desk | card, short edge | 54.0 mm | 54.0 | +0.08 % | +5.35 % |
| desk | A4, long edge | 297.0 mm | 297.1 | +0.02 % | −0.19 % |
| desk | A4, diagonal | 363.7 mm | 363.9 | +0.05 % | +1.50 % |
| desk | ruler 0–300 mm | 300.0 mm | 299.9 | −0.03 % | −0.56 % |
| desk | box, long edge | 320.0 mm | 319.1 | −0.29 % | −0.79 % |
| desk | A4 area | 62 370 mm² | 62 363 | −0.01 % | +1.35 % |
| desk | box area | 73 600 mm² | 73 349 | −0.34 % | −0.14 % |
| floor | parcel, long edge | 600.0 mm | 598.5 | −0.25 % | −12.02 % |
| floor | parcel, short edge | 400.0 mm | 399.9 | −0.03 % | −6.86 % |
| floor | tape strip | 1000.0 mm | 1000.2 | +0.02 % | −11.62 % |
| floor | A4, long edge | 297.0 mm | 298.3 | +0.45 % | −6.11 % |
| floor | 3 tiles | 900.0 mm | 899.2 | −0.09 % | −8.74 % |
| floor | parcel area | 240 000 mm² | 239 391 | −0.25 % | −15.76 % |

Reading: with the four-marker sheet every known length/area is within ±0.5 %. The last
column is an ablation (homography from a single 45 mm / 90 mm marker): errors reach several
percent on the desk and exceed 10 % on the oblique floor — a single small marker is not
enough away from the marker. These figures are for a **rendered** scene; a real camera adds
print/placement tolerance, focus blur, rolling shutter and less ideal calibration, so they
are a lower bound on real-world error, not a claim about it.

In the e2e run, tapping the two ends of the A4 diagonal at page positions computed from the
manifest gives the known length within 3 % at 390 px width (one CSS pixel ≈ 3.3 image px ≈
1 % of that length) — tapping precision dominates on a phone, hence the loupe, zoom and the
1-pixel nudge buttons.

## Mode B — RGB-D

1. **Depth** (`depth.u16`): measured sensor depth, uint16 little-endian **millimetres along
   the optical axis (z)**, row-major `[480, 640]`, same size as `image.webp`, **0 = no
   measurement**. Converted from the dataset's 16-bit PNG (5000 units per metre) by
   `round(raw / 5)`; the ≤ 0.5 mm rounding is far below sensor noise. Published at full
   resolution (614 kB per sample) so that a tap reads the pixel it lands on — no resampling.
2. **Intrinsics** (`data.intrinsics`, pixels of the published image, continuous convention):
   the dataset's "Freiburg 3 RGB" row — fx 535.4, fy 539.2, cx 320.1, cy 247.6 — with 0.5
   added to cx, cy → cx 320.6, cy 248.1. Resizing an image by (sx, sy) scales fx, cx by sx
   and fy, cy by sy in this convention (`scale_intrinsics`, tested; not needed for the
   published samples, which keep the original 640×480).
3. **Depth lookup for a tap** (`robust_depth` / `robustDepth`): the pixel under the tap must
   have a reading, and at least half of the 5×5 window around it (cells outside the image
   count as missing) must be valid; the depth used is the **median of the valid values in
   the window**. Otherwise the tap is rejected with a visible "cannot measure here — no
   depth" message. Missing pixels are never filled or interpolated.
4. **Back-projection** (camera frame: x right, y down, z forward, metres):
   `X = (x − cx)·Z/fx`, `Y = (y − cy)·Z/fy`, `Z = depth`. Distance = Euclidean norm.
5. **Area in 3-D** is shown only when it is sound: Newell's method gives the vector area
   `½·|Σ pᵢ × pᵢ₊₁|`; the vertices must lie within 5 % of √area of the plane through their
   centroid with that normal, otherwise the UI says the points are not on one plane and
   shows no area. Three points always qualify (triangle).
6. **Point cloud** (`points.f32` float32 xyz metres, `points.rgb` uint8): every 3rd pixel in
   both directions with a valid depth (≈ 29 k points). Shown with three.js (lazy chunk);
   selected points and segments are drawn in the photo and in the 3-D view from the same
   state.
7. **Depth preview** (`depth.webp`): turbo colour map from the 1st to the 99th percentile of
   valid depth (near = warm), near-black = no measurement. Lossy; display only.

### Dataset provenance

- **TUM RGB-D benchmark** — J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers,
  "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012.
  <https://cvg.cit.tum.de/data/datasets/rgbd-dataset>
- Licence, quoted from that page (checked 2026-12-28): "Unless stated otherwise, all data in
  the TUM RGB-D benchmark is licensed under a Creative Commons 4.0 Attribution License
  (CC BY 4.0)" — <https://creativecommons.org/licenses/by/4.0/>. Commercial use and
  redistribution allowed with attribution; changes must be indicated (re-encoded to WebP,
  depth converted to mm, point cloud subsampled — recorded in each manifest's
  `license.notes`).
- File format facts, from <https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats>:
  colour 640×480 8-bit PNG; depth 640×480 16-bit PNG, "scaled by a factor of 5000", 0 =
  "missing value/no data"; colour and depth "already pre-registered using the OpenNI
  driver"; Freiburg 3 colour and IR images "have already been undistorted" (distortion
  parameters all zero); depth already pre-scaled by the dataset's correction factor.
- Registration was also checked by eye: depth edges drawn over the colour frames line up
  with the keyboard, monitor, tape roll and cabinet edges
  (`outputs/measure-anything/debug_rgbd-*.jpg`).

| Sample | Sequence | RGB timestamp | Depth timestamp | Δt | Valid depth | Archive SHA-256 |
|---|---|---|---|---|---|---|
| `rgbd-cabinet` | `rgbd_dataset_freiburg3_cabinet` | 1341841297.474593 | 1341841297.474620 | 27 µs | 85.8 % | `2689527652c3…0ba1d4` |
| `rgbd-office` | `rgbd_dataset_freiburg3_long_office_household` | 1341848028.314908 | 1341848028.315859 | 0.95 ms | 81.4 % | `c7cd8e1afb87…9ba59e9c` |

`fetch_data.py` downloads each archive (0.5 GB and 1.5 GB), verifies the full SHA-256
recorded in `ma_tum.py`, extracts only `rgb.txt`, `depth.txt` and those frames into
`data/raw/measure-anything/tum/` (git-ignored) and deletes the archive.

### Plausibility (NOT accuracy)

The dataset records no object dimensions, so there is **no ground truth** for these frames
and the UI shows no error figure. As a sanity check, pixel pairs picked by eye give sizes in
the range one expects for such objects:

| Sample | What | Result |
|---|---|---|
| cabinet | height along the near vertical edge | 47.3 cm |
| cabinet | drawer-face width (top edge) | 37.6 cm |
| cabinet | side length (top edge) | 72.9 cm |
| office | keyboard length (points slightly inside the ends) | 42.6 cm |
| office | visible part of the desk's front edge | 73.5 cm |

A full-size keyboard is roughly 43–46 cm and an under-desk drawer cabinet is a few tens of
centimetres per side, so nothing is off by a factor (wrong depth scale or intrinsics would
show up as ×5, ×1000 or a strongly skewed shape). This says nothing about centimetre-level
accuracy.

## Published assets (`frontend/public/demos/measure-anything/`, total 2.35 MB = 2.22 MiB as reported by `make assets-check`)

| Sample | Files | Size |
|---|---|---|
| `planar-desk` | image.webp 1280×960, top.webp, thumb.webp, manifest | 85 kB (image 49 kB, top view 21 kB) |
| `planar-floor` | image.webp 1280×960, top.webp, thumb.webp, manifest | 68 kB (image 37 kB, top view 17 kB) |
| `rgbd-cabinet` | image.webp, depth.u16 (614 kB), depth.webp, points.f32 (352 kB), points.rgb (88 kB), thumb, manifest | 1.09 MB |
| `rgbd-office` | same set (points.f32 334 kB, points.rgb 83 kB) | 1.11 MB |

The depth map is fetched when an RGB-D sample opens; the point cloud and three.js only
when the 3-D tab is opened.

## Frontend

`frontend/src/demos/measure-anything/`: `geometry.ts` (pure maths), `measure.ts` (tap →
metric point or rejection, evaluation, undo-able state reducer, matching a measurement to a
known reference), `units.ts`, `types.ts` (Zod), `Demo.tsx`, `MeasureOverlay.tsx` (SVG in
image pixels), `Loupe.tsx`, `PointCloudView.tsx` (plain three.js + OrbitControls, renders on
demand, disposes geometry/material/renderer and forces context loss on unmount).

- Tools: 2 points (completes itself), path (cumulative length, "Finish"), area ("Finish").
- Undo removes the last point and re-opens the previous measurement when the current one is
  empty; history list with per-item delete; reset.
- Loupe: follows the finger while it is down (shown above it) or the mouse cursor, 3.2× the
  on-screen scale, with a live status (depth value / "no depth" / "off plane"); after a
  point is placed, a static loupe plus 1-pixel nudge buttons.
- Accuracy: when a measurement's points all lie within `imageWidth/40` px of a known
  reference's corners, true value and signed error are shown; the "Known sizes" list shows
  every reference measured at its exact corners (computed in the browser, not copied from
  the manifest).
- The 3-D and top views are display-only; points are placed on the photo.

## Reproduce

```
uv run --no-sync python pipelines/measure-anything/generate_synthetic.py   # Mode A inputs (~40 s)
uv run --no-sync python pipelines/measure-anything/fetch_data.py           # Mode B inputs (2 GB download)
make infer DEMO=measure-anything                                           # CPU only, ~10 s
uv run --no-sync python pipelines/measure-anything/evaluate.py             # numbers in this file
```

Debug renders: `outputs/measure-anything/debug_*.jpg` (detected markers, validity polygon,
references with error; depth edges over colour). Review screenshots:
`MA_SHOTS=1 make e2e ARGS="measure-anything -g screenshots"` → `outputs/measure-anything/shot_*.png`.

## Limitations

- Mode A measures only between points on the marker's plane; heights above it are wrong by
  construction and are not offered.
- Mode A accuracy degrades with distance from the reference sheet and with grazing view
  angles; one small marker is not enough (ablation above).
- Mode A errors are for rendered scenes; no real photograph has been evaluated.
- The desk outline in `planar-desk` is taken from the scene definition, not detected.
- Mode B depends on the sensor: holes on black/glossy surfaces and at object edges, noise
  growing with distance; the median over a 5×5 window can pick the neighbouring surface
  within ~2 px of a depth edge.
- Mode B has no ground truth; values are indicative.
- The 3-D view needs WebGL; without it a message is shown and 2-D measuring still works.

## Verified / not verified

Verified (2026-12-28): `make infer` (4 samples ok, second run cached), `make assets-check`,
pytest (15), Vitest (22), ruff, tsc, oxlint; Playwright spec on desktop-chromium,
mobile-chromium, mobile-webkit, desktop-webkit (WebGL was available in all four, so the
3-D canvas assertion ran everywhere); screenshots at 390×844 and 1440×900 inspected
(markers sit on the tapped corners; depth overlay; 3-D view with segments).

Not verified: a real iPhone/Safari (touch loupe, pinch-zoom together with tapping, WebGL
memory on device); real photographs for Mode A; centimetre-level accuracy of Mode B;
behaviour under WebGL context loss.
