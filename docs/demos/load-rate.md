# Demo 15 — Load Rate

"How full is it?" Depth cameras above a truck bed, roll cage or pallet measure the height of
the load over the floor; the fill rate is that volume divided by the usable space. Every
scene is simulated by this project, so the true fill rate is known exactly and is shown next
to the estimate.

| | |
|---|---|
| Samples | `truck-mid` (2 t flatbed 3.1 × 1.6 m, limit 1.6 m, 83 cartons), `cage-full` (roll cage 0.8 × 0.6 × 1.7 m, 20), `pallet-low` (1.1 × 1.1 m, limit 1.5 m, 14), `truck-low` (48) |
| Inference modes | `precomputed` (calibration, height map, SAM regions) + `interactive` (fill rate, free volume, picking — recomputed in the browser from the height map) |
| What is AI | **only** the regions of the colour image (SAM 2.1 Hiera-L) that let a visitor pick one carton |
| What is geometry | everything with a number: calibration, heights, volume, fill rate, carton sizes |
| Ground truth | the scene definition: summed box volume ÷ capacity |
| Not used | monocular depth estimation, real photos, Isaac Sim or any NVIDIA software, any third-party 3-D asset |

`generation.dataKind` is `model-output` because the manifest carries SAM regions; the fill
rate itself involves no learned model (`conventions.notes.whatIsAI` says so in every manifest).

## Scenes are simulated — how

No camera is available to this project. `generate_scenes.py` builds each scene from oriented
boxes only and "captures" it with our own code (numpy/OpenCV, fixed seeds):

- **Loader** (`lr_scenes.load_items`): cartons from a catalogue of seven sizes are stacked in
  rows. Every upper box lies fully inside the top of the one below, so no void is hidden under
  a visible surface: true box volume = volume under the true top surface (tested).
  Neighbouring stacks are **2–5 mm apart** (touching), 1.2 cm from the walls, yaw ±0.1°.
- **Ray caster** (`lr_render.py`): one slab test per box per ray; exact depth through pixel
  centres; colour image with an area light (jittered shadow rays), one ambient-occlusion ray
  per sub-sample, 3 × 3 supersampling, procedural textures (cardboard, crate, planks, steel,
  concrete), vignetting, blur, sensor noise.
- **Cameras**: three depth cameras, 640 × 480. **A** looks from the side (colour + depth);
  **B** and **C** are above opposite corners of the load space, inside its outline, 4.45 m
  (truck) / 3.25–3.3 m (cage, pallet) above the floor. fx = fy = 470 px (truck) or 640 px.
- **Depth sensor model** (`lr_render.sensor_depth`), so that numbers are not best-case:
  axial noise σ = 1.2 mm + 1.9 mm × (z[m] − 0.4)² (the Kinect v1 model of Nguyen, Izadi &
  Lovell, 3DIMPVT 2012) — 33 mm at 4.45 m; pixels whose 3 × 3 neighbourhood spans a depth step
  > 4 cm are lost with probability 0.5 and otherwise read a random depth between the two
  surfaces (flying pixels); 0.3 % random dropouts; 1 mm quantisation.
- **Installation data** the estimator may use: one noisy depth image per camera of the
  **empty** container, and the pixel positions of 4–8 reference points (floor corners and the
  points above them on gate/post tops) marked "once by the installer" — true projections with
  up to ±1 px of error, only those visible to that camera.

## Method (`lr_estimate.py`, `lr_geometry.py`; ground truth is never read)

1. **Calibration per camera.** PnP on the reference points → pose. Then the floor plane from
   the empty capture (RANSAC + least squares, points inside the inner 76 % of the footprint,
   flying pixels dropped) is moved to exactly z = 0. Then, with the floor fixed, the reference
   rays are intersected with the planes at their known heights and the pose is rotated about z
   and shifted in x, y (2-D Kabsch).
2. **Clean-up per measuring camera (B, C).** Drop flying pixels (isolated in depth by > 2 %);
   drop pixels that still show a fixed part of the empty container above the floor (same depth
   as the empty capture: walls, posts, bars); drop pixels whose surface normal is more than
   ~45° from vertical (box sides) — normals from an edge-preserving 5 × 5 average.
3. **Height map.** Floor cells of 2 cm (2.5 cm for the truck). Per cell and camera: mean
   height weighted by the horizontal area each pixel stands for, `z² / (fx·fy·|up·ray|)`, so a
   cell half covered by a box top comes out at half the height (sub-cell edges). Per cell the
   camera that covers more of it wins; a cell counts as seen at ≥ 30 % coverage.
4. **Unseen cells** (5–11 % in the published scenes): a lone hole takes its neighbours'
   median; otherwise walk away from each camera in the floor plane to the first seen cell and
   take the lowest of those heights; if every walk leaves the footprint the cell is floor.
5. **Fill rate.** Heights under 5 cm are floor. `volume = Σ min(h, limit)·cell²`,
   `volume fill = volume / (L·W·limit)`, `floor fill = share of cells with h > threshold`.
   The browser recomputes both from `height.u16` when the visitor moves the limit or the
   threshold (`fill.ts`, same numbers in `fill.test.ts` and `tests/test_load_rate.py`).
6. **Cartons** (`lr_segments.py`). SAM 2.1 runs on the colour image cropped to the load space.
   Per region: top height from camera A's depth points on it; the floor cells of the merged
   height map at that height that project into the region; minimum-area rectangle of their
   centres, grown by one cell. Largest regions first; a region covered by two or more smaller
   box-like regions is a group and is skipped; rectangles filled < 80 % or with a side
   < 15 cm are dropped. A region is paired with a true box only if that box has nothing on it
   and centre and top height agree within 6 cm — otherwise the UI shows no true size.
7. **Picture overlay** (`pixel-height.u16`). Each pixel of camera A is coloured by the
   measured height of the stack it shows: the lowest height-map value within 2 cells that is
   at least the pixel's own height − 8 cm. Display only.

Why camera A's depth is **not** in the fill rate: from the side at 5 m its noise (≈ 40 mm) is
too large to tell box tops from box sides, and including it lowered the estimate by 2–3 points
in tests.

## Measured

### Published scenes (volume fill, default limit)

| Scene | Truth | Estimate | Error | Floor fill truth / estimate | Cells seen | Cartons picked (with true size) | Carton size error mean / max |
|---|---|---|---|---|---|---|---|
| `truck-mid` | 59.9 % | 61.8 % | +1.9 pt | 76.7 / 76.0 % | 91.2 % | 18 (14) | 2.2 / 5.0 cm |
| `cage-full` | 88.7 % | 88.6 % | −0.1 pt | 96.7 / 88.7 % | 88.7 % | 4 (4) | 1.0 / 2.0 cm |
| `pallet-low` | 30.3 % | 31.1 % | +0.8 pt | 75.0 / 74.0 % | 94.6 % | 4 (4) | 3.0 / 6.0 cm |
| `truck-low` | 30.0 % | 30.1 % | +0.1 pt | 45.7 / 44.4 % | 94.8 % | 9 (9) | 3.2 / 7.5 cm |

Volume fill: mean |error| 0.7 pt, max 1.9 pt. Carton size error is the larger of the two side
errors, for the 31 picked cartons that have a true size; cells are 2–2.5 cm. 165 boxes are in
the four scenes; 35 are pickable (visible top, region accepted).

### 60 other random scenes (`evaluate.py`, seeds 1000–1019 × 3 containers)

Random target fill 10–95 %, both loading styles; realised true fill 9–74 %. These seeds were
not used to choose any parameter (parameters were set on seeds 0–7).

| Container | Scenes | Mean abs. error | Max | Bias | Floor fill: mean abs. / max |
|---|---|---|---|---|---|
| truck | 20 | 0.82 pt | 2.02 pt | +0.82 | 0.88 / 1.76 pt |
| cage | 20 | 0.48 pt | 1.44 pt | +0.41 | 2.32 / 3.83 pt |
| pallet | 20 | 0.70 pt | 3.36 pt | +0.64 | 2.14 / 3.37 pt |
| all | 60 | **0.67 pt** | **3.36 pt** | +0.63 | 1.78 / 3.83 pt |

The UI shows the "all" row (from `data.evaluation` in the manifest).

### What makes it worse (measured, not hidden)

- **Gaps between stacks.** With stacks 2–4 cm apart instead of touching
  (`evaluate.py 10 --gaps=0.02,0.04`, 30 scenes): mean error **+4.8 pt**, max +9.4 pt
  (truck +7.2 mean). A gap narrower than a cell between tall stacks cannot be seen from above
  and is counted as cargo. The published scenes use touching cartons; this is the main reason
  the headline error is small.
- **Floor fill in a walled container packed to the walls**: cells right inside the walls are
  mostly unseen and are counted as floor — `cage-full` reads 88.7 % against 96.7 % (−8 pt).
  The UI shows that difference in amber and the limits list names it.
- The 60 random scenes do not reach the 88.7 % of `cage-full` (maximum 74 %), so the
  statistics say less about nearly full containers.
- Dev-set experience: cameras outside the container outline looking through cage bars, or
  only one camera, gave errors of 5–20 pt. Camera placement matters more than any parameter.

## Published assets (`frontend/public/demos/load-rate/`, 0.85 MB as reported by `make assets-check`)

| Per sample | Format | Size |
|---|---|---|
| `image.webp` | 1280 × 960 colour image of camera A | 23–28 kB |
| `pixel-height.u16` | uint16 mm, [240, 320]; 65535 = no data | 154 kB |
| `height.u16`, `truth.u16` | uint16 mm, [ny, nx] (truck 64 × 124, cage 30 × 40, pallet 55 × 55) | 2.4–15.9 kB each |
| `seen.u8` | 0/1 per cell | 1.2–7.9 kB |
| `thumb.webp`, `manifest.json` | | 3 kB, 9–21 kB |

Conventions (also in `conventions.notes`): container frame = origin at a floor corner, x along
the length, y along the width, z up, metres, z = 0 the load floor; height-map cell (j, i)
covers x ∈ [i·cell, (i+1)·cell), y ∈ [j·cell, (j+1)·cell); `data.projection` is 3 × 4
row-major, container metres → continuous pixels of `image.webp`; segment polygons are flat
`[x0, y0, …]` in those pixels; `truth.boxes` rows are `[cx, cy, yaw, l, w, z0, z1]`.

## Frontend (`frontend/src/demos/load-rate/`)

`fill.ts` (pure: fill rates, projection, picking, colours), `types.ts` (Zod), `Demo.tsx`,
`HeightMapView.tsx` (canvas top view in an `ImageStage`: estimate / truth / difference, dots on
cells that were inferred), `Volume3D.tsx` (three.js, lazy chunk: one instanced column per cell,
limit frame, optional wireframes of the true boxes; renders on demand, disposes everything).

The "true value" on screen is computed in the browser from `truth.u16` with the same formula
as the estimate, so it follows the sliders. At the default limit it equals the exact box
volume ratio within 0.1 pt. If the limit is set below the cargo, both come out slightly high
at box edges (cell means are clipped, not the boxes).

## Reproduce

```
uv run --no-sync python pipelines/load-rate/generate_scenes.py    # ~12 min per truck scene (CPU ray casting); run scenes in parallel
uv run --no-sync python pipelines/load-rate/evaluate.py           # 60 random scenes -> data/raw/load-rate/evaluation.json (~10 min)
make infer DEMO=load-rate                                         # SAM 2.1 on the GPU the first time (masks cached), then CPU only
uv run --no-sync pytest -q tests/test_load_rate.py
LR_SHOTS=1 E2E_PORT=4184 make e2e ARGS="load-rate"                # also writes outputs/load-rate/shot_*.png
```

Debug renders: `outputs/load-rate/maps_<scene>.png` (true map, estimate, difference, seen
mask) and `segments_<scene>.jpg` (picked cartons with estimated and true size).

GPU: SAM 2.1 Hiera-L fp32, 3.6–7.6 s per scene, 3.8 GB peak (torch). The published manifests
come from a later CPU-only run that reused the cached masks, so their `generation.device` is
`cpu` and they carry no VRAM figure.

## Limitations

- Simulated scenes and a simulated sensor. Real depth cameras lose depth on dark, glossy and
  film-wrapped cargo, drift with temperature, and are never calibrated this well.
- Only what is visible from above is measured: gaps and hidden voids count as cargo (see the
  gap test above). Bags, bulk material and irregular cargo were not tested.
- Needs depth cameras, an empty capture and marked reference points per camera; two cameras
  above the load space were needed for these error figures.
- Carton picking depends on SAM separating cartons in the colour image. The textures here are
  plain; when the tape and crate lids were drawn with more contrast, SAM returned parts of
  box tops and sizes were 8–11 cm off, so their contrast was reduced. Printed, strapped or
  wrapped cartons will segment worse. Regions that merge two boxes are shown without a true
  size (4 of 35).
- "Free space as boxes" divides volumes; it is not a packing plan.
- The 3-D view needs WebGL; without it a message is shown and the other views work.

## Verified / not verified

Verified (2026-12-29): scene generation; `make infer` (4 ok; second run cached);
`make assets-check`; pytest 26; Vitest 16; ruff; tsc; oxlint; Playwright spec on
desktop-chromium, mobile-chromium, mobile-webkit, desktop-webkit (30 passed); screenshots at
390 × 844 and 1440 × 900 and the debug renders were looked at.

Not verified: a real iPhone; any real depth camera or real photo; behaviour under WebGL
context loss; scenes fuller than 74 % beyond the one published roll cage; loads with gaps
beyond the one ablation.
