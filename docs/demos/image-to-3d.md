# Image to 3D

One photo in, a textured 3D mesh out; the visitor rotates it in the browser.
Inference is precomputed; the browser only loads a ~1 MB GLB.

## Model choice and licence readings (read on 2026-12-28)

Chosen: **TRELLIS-image-large** (weights + code MIT), with every non-MIT/non-commercial
piece of its reference pipeline left out (see "What is *not* used").

| Candidate | Weights licence (model card) | Reading | Decision |
|---|---|---|---|
| `microsoft/TRELLIS-image-large` @ `25e0d31f` | MIT (card `license: mit`; repo README: "TRELLIS models and the majority of the code are licensed under the MIT License") | Commercial use and redistribution of outputs allowed. README lists two differently licensed submodules: **diffoctreerast** (derived from Inria's gaussian-splatting, non-commercial research licence) and **modified FlexiCubes** (Apache-2.0). | **Used.** Runs on this GPU (below). |
| `stabilityai/TripoSR` @ `5b521936` | MIT (card + repo README) | Clean, fast, lower quality. Needs `torchmcubes` (source build). | Fallback only; not needed, **not run**. |
| `microsoft/TRELLIS.2-4B` @ `af44b45f` | MIT | Repo README: "An NVIDIA GPU with at least 24GB of memory is necessary"; needs CUDA-toolkit builds of several extensions; its GLB export depends on **nvdiffrast** and **nvdiffrec** (NVIDIA source licences, non-commercial). | Rejected: VRAM (16 GB card), no CUDA compiler on this machine, non-commercial dependencies in the export path. **Not attempted.** |
| `tencent/Hunyuan3D-2`, `-2.1`, `-2mini` | Tencent Hunyuan 3D Community License | "THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA"; §: "You must not use, reproduce, modify, distribute, or display the … Works, Output or results … outside the Territory". | Rejected: a public website shows outputs worldwide. |
| `stabilityai/stable-fast-3d`, `stable-point-aware-3d` | Stability AI Community License (gated) | Commercial use only after registration and only below USD 1M annual revenue; revocable. | Rejected: not clearly free for a business-facing portfolio; gated download. |
| `TencentARC/InstantMesh` @ `b785b4ec` | Apache-2.0 | Its multi-view stage is `sudo-ai/zero123plus-v1.2`, whose README says: "the model weights are released under CC-BY-NC 4.0 … you cannot use the model (or its derivatives) in a commercial product pipeline, but you can still use the outputs". `requirements.txt` also pulls nvdiffrast. | Rejected: non-commercial weights and a non-commercial rasteriser inside the pipeline. |

Supporting models:

| Model | Revision | Licence | Role |
|---|---|---|---|
| `ZhengPeng7/BiRefNet` | `ee8863f3d5a45cee9a24359528309b5b8b8ced06` | MIT (card) | background removal (replaces TRELLIS' default `rembg`/U²-Net; BRIA RMBG is CC BY-NC and is not used) |
| `facebook/dinov2-with-registers-large` | `e4c89a4e05589de9b3e188688a303d0f3c04d0f3` | Apache-2.0 | image features conditioning TRELLIS |

Code: `microsoft/TRELLIS` @ `193e0502b5cb3eb5997ec457d5340e95d09b158e` (MIT) and its
submodule `MaxtirError/FlexiCubes` @ `815e075a2a400d06c48d94c347674344ed6ae5c5`
(Apache-2.0). They are fetched into `data/intermediate/image-to-3d/src/TRELLIS/`
(git-ignored) by `worker.py` at the pinned commits; nothing is vendored into the repo.
All revisions are in `pipelines/image-to-3d/models.json`.

### What is *not* used (and how it is avoided)

The upstream reference pipeline textures its GLB by rendering the Gaussians with
**diff-gaussian-rasterization** (Inria, non-commercial) and baking with **nvdiffrast**
(Nvidia Source Code License, non-commercial). Neither is installed. `worker.py`:

- registers `trellis` and `trellis.pipelines` as bare namespaces so their `__init__`
  (which import `rembg` and the renderers) never run; only `trellis.models`,
  `trellis.modules`, `trellis.pipelines.samplers`, `trellis.representations` are imported
- replaces `flash_attn` with four functions written on `torch` scaled-dot-product
  attention (padding + key mask for variable-length windows); no xformers/flash-attn
- stubs `kaolin.utils.testing.check_tensor` (FlexiCubes' only kaolin use), `plyfile`,
  `utils3d` (PLY export only)
- makes the texture **without any renderer**: every texel's 3D position gets the
  opacity/distance-weighted colour of the nearest 3D Gaussians the model predicted
  (`meshtools.colors_from_gaussians`); `"colorSource": "mesh"` uses the mesh decoder's
  own vertex colours instead (slightly smoother, slightly less detail — compared on the
  truck sample)

Consequence: this is **not** bit-for-bit the upstream TRELLIS output. Geometry and colours
come from the released weights; the conditioning features are computed with the Hugging
Face DINOv2 port (last block output + parameter-free layer norm, mirroring upstream's
`x_prenorm`), which was not numerically compared against the `torch.hub` model upstream
loads; the matting model and the texture bake differ from upstream by design.

## Build notes for this machine (project GPU, driver 580, no CUDA compiler)

- Isolated env `pipelines/image-to-3d/` (own `pyproject.toml`, `uv.lock`, `.venv`):
  torch 2.14.1+cu130, torchvision 0.29.1, `spconv-cu126==2.3.8`, transformers 5.27.1,
  fast-simplification 0.2.0, xatlas 0.0.11, scipy, opencv. (`trimesh` is installed only
  for the independent GLB check below; the pipeline does not import it. `easydict`,
  required by upstream, is LGPL-3.0 — an offline tool dependency, nothing of it ships.)
- **spconv**: there is no cu130 wheel. The prebuilt `spconv-cu126` wheel (Apache-2.0)
  runs on the project GPU next to torch cu130 — verified by the actual runs (sparse flow
  model + both sparse decoders), `SPCONV_ALGO=native`. No source builds were needed.
- No nvcc on this machine → anything requiring a CUDA extension build (nvdiffrast,
  diffoctreerast, kaolin, flash-attn, torchmcubes, TRELLIS.2's extensions) was avoided
  rather than fought.
- BiRefNet's checkpoint is stored in fp16; it is cast to fp32 for inference.
- The worker is started by `pipeline.py` via `uv run --frozen --project …` and inherits
  `CUDA_VISIBLE_DEVICES` (GPU UUID) and the driver-workaround `LD_LIBRARY_PATH` from
  `make infer`. It refuses to run on a device whose name does not match the local setting (`gpu.local`, see `gpu.py`).

## Pipeline (`pipelines/image-to-3d/`)

`pipeline.py` (root env) → `worker.py generate` (GPU) → `worker.py mesh` (CPU,
`meshtools.py`) → export. Pure geometry is in `postprocess.py` (numpy/scipy only).

1. **Matting** — BiRefNet at 1024², input resized to ≤ 1024 px.
2. **Conditioning image** — bbox of alpha > 0.8, ×1.2 margin, 518², premultiplied on black.
3. **TRELLIS** — sparse-structure flow (25 Euler steps, CFG 5.0 on t ∈ [0.5, 1], seed 42)
   → occupied voxels of a 64³ grid → structured-latent flow (25 steps, CFG 5.0) → mesh
   decoder (FlexiCubes, 256³-equivalent) and Gaussian decoder. Models are loaded one at a
   time and freed. Raw output is kept in `data/intermediate/image-to-3d/<sample>/raw.npz`
   and reused when only the CPU stage changes (key: input bytes, config, model revisions,
   upstream commit, `worker.py` hash).
4. **Clean-up** — connected components; components below 2 % of the largest one's area
   are removed (floaters and enclosed inner shells); winding flipped if the signed volume
   is negative (never needed so far). No smoothing is applied.
5. **Normalise** — z-up → y-up, bbox centre to the origin, longest bbox side = 1.
6. **Reduce** — quadric edge collapse (`fast-simplification`, MIT) to 26 000 faces.
7. **UV + texture** — xatlas (MIT) atlas at 1024², texels rasterised in UV space, coloured
   from the Gaussians, empty texels filled from the nearest baked texel, JPEG q86.
8. **GLB** — own minimal writer (`postprocess.write_glb`), read back and compared.
9. **Point cloud** — 40 000 area-uniform surface samples with texture colours.
10. **Input view** — the result is rendered (CPU splatting) from 36 azimuths × 5
    elevations and compared with the cut-out photo (silhouette + colour); the best view
    becomes the viewer's initial camera (`data.inputView`). TRELLIS places objects in its
    own canonical pose, so this differs per sample. It is an estimate.
11. **Review renders** — `outputs/image-to-3d/<sample>-turntable.jpg` (front/right/back/
    left/top/quarter, textured and clay; back-facing samples drawn dark red to expose
    holes), `-input-view.jpg`, `-texture.jpg`.

### Conventions (also in each manifest's `conventions.notes`)

- `model.glb`: glTF 2.0 binary, **no extensions** (no Draco/meshopt/KTX2 → no decoder
  files to host). One mesh: POSITION, NORMAL, TEXCOORD_0 (float32), uint16 or uint32 indices, one
  embedded JPEG base-colour texture (1024²), metallic 0 / roughness 0.85, double-sided.
- Right-handed, **y up**. Centred on the bbox centre; **longest bbox side = 1.0**. Not
  metric — a single photo carries no scale.
- UV origin top-left, v down (glTF).
- `points.i16`: `[40000, 3]` int16, `value / 32767 * 0.5` = position in the mesh frame;
  `colors.u8`: `[40000, 3]` sRGB.
- `data.inputView`: azimuth 0 = camera on +z, positive towards +x; elevation positive = above.
- `data.stats`: `raw` (as decoded), `cleaned` (floaters removed), `reduced` (after
  decimation, before UV seams duplicate vertices); `exportedVertices` = vertices in the GLB.

## Measured (final forced run, 2026-12-28, `make infer DEMO=image-to-3d FORCE=1`)

GPU worker process (model loading included; weights already on disk). VRAM is measured
inside the child: torch peak allocated / reserved, and device-wide used memory polled
every 50 ms (the device had 287 MB in use before the job). `make report` shows `-` for
VRAM because the runner process itself does not load torch.

| Sample | GPU stage | of which sampling (structure + latent) | Peak VRAM torch alloc / reserved / device | CPU stage | `make report` total |
|---|---|---|---|---|---|
| armchair | 38.1 s | 11.3 + 12.0 s | 6.8 / 9.9 / 10.3 GB | 28.3 s | 70.8 s |
| teapot | 23.5 s | 6.7 + 11.0 s | 6.9 / 10.4 / 10.8 GB | 21.3 s | 48.2 s |
| toy-truck | 28.0 s | 9.2 + 11.4 s | 6.5 / 8.4 / 8.7 GB | 28.6 s | 59.9 s |
| shoe | 30.7 s | 9.5 + 11.2 s | 6.5 / 8.7 / 9.0 GB | 21.2 s | 56.8 s |
| candelabrum (2026-12-29) | 20.6 s | 5.7 + 8.7 s | 6.6 / 8.8 / 9.2 GB | 15.8 s | 43.8 s |
| microscope (2026-12-29) | 20.6 s | 8.2 + 6.0 s | 6.2 / 8.2 / 8.6 GB | 15.0 s | 40.1 s |

Other agents were using the CPU during this run. An earlier run of the same code on a
quieter machine took 15.8–17.2 s per sample for the GPU stage (25.5 s for the very first,
cold one) and ~8 s for the CPU stage before the input-view search was added. Peak device
VRAM stayed ≤ 10.8 GB (< 14 GB target). A second `make infer` reports all four `cached`.

### Reduction numbers

| Sample | Raw faces / vertices | Floaters removed (components / faces) | Published faces / vertices (with UV seams) | GLB | Whole sample folder |
|---|---|---|---|---|---|
| armchair | 866 272 / 433 144 | 8 / 8 756 | 26 000 / 16 947 | 938 kB | 1.37 MB |
| teapot | 660 212 / 330 082 | 0 / 0 | 26 000 / 16 087 | 920 kB | 1.34 MB |
| toy-truck | 519 312 / 259 628 | 1 / 6 596 | 26 000 / 17 486 | 954 kB | 1.36 MB |
| shoe | 407 508 / 203 750 | 4 / 6 136 | 26 000 / 17 039 | 973 kB | 1.40 MB |
| candelabrum | 472 744 / 236 360 | 31 / 34 072 | 26 000 / 20 825 | 1 155 kB | 1.66 MB |
| microscope | 286 040 / 142 996 | 4 / 5 924 | 26 000 / 18 098 | 999 kB | 1.44 MB |

Demo total (six samples): **8.56 MB** (`make assets-check` reports 8.16 MiB). All raw and
reduced meshes are closed (0 boundary edges); decimation leaves 1–17 non-manifold edges per
mesh. The candelabrum's GLB is the largest (1.15 MB): its many thin branches need more UV
seams (20 825 vertices) and its texture compresses less (331 kB).
Per sample: `model.glb` ≈ 0.92–1.15 MB, `points.i16` 240 kB, `colors.u8` 120 kB,
`input.webp` 15–25 kB, `cutout.webp` 17–29 kB, `thumb.webp` 4–7 kB.

## Samples

All six input photos are Open Access images of the Cleveland Museum of Art, published by
the museum under **CC0 1.0** (`share_license_status: "CC0"` in its Open Access API, checked
per object on 2026-12-28; the two samples added on 2026-12-29 were checked the same way
that day). `pipelines/image-to-3d/samples.json` + `fetch_samples.py`.

Display order (first = default sample and card thumbnail; `sampleOrder` in
`frontend/src/demos/image-to-3d/metadata.ts`, same order in `pipeline.py`):
candelabrum, microscope, toy-truck, teapot, armchair, shoe. The demo opens on the
hardest-looking input on purpose; the everyday objects that match the business use cases
follow. There is no "hidden" state: every sample folder in `public/` is listed.

| id | Object | Museum record | Notes |
|---|---|---|---|
| `candelabrum` | Candelabrum with Parrot, c. 1740, Meissen Porcelain Factory, model by Johann Joachim Kändler (1706–1768) | https://clevelandart.org/art/1938.305.1 | **default sample**; thin branches, flowers, openwork base, mixed materials |
| `microscope` | Microscope, c. 1745–65, France, maker not recorded | https://clevelandart.org/art/1974.15 | instrument with thin rods and overhangs |
| `armchair` | Armchair, c. 1891–93, Louis Comfort Tiffany / Tiffany Glass & Decorating Co. | https://clevelandart.org/art/1990.91 | furniture |
| `teapot` | Teapot with Bamboo, 1914–46, Seifū Yohei IV (1872–1951) | https://clevelandart.org/art/2022.203 | household object |
| `toy-truck` | Wooden toy truck ("Boysen Toys (truck)"), Denmark, 1900s, maker not recorded | https://clevelandart.org/art/1939.696.1 | a plain wooden toy, no character, no logo |
| `shoe` | Miniature Shoe, c. 1895–1900, workmaster Mikhail Perkhin, St. Petersburg | https://clevelandart.org/art/1966.482 | a hardstone miniature, not a wearable shoe |

Considered and dropped before running: a c. 1900 pitcher designed by Richard Riemerschmid
(d. 1957 — the design may still be protected in life+70 countries although the museum
marks its image CC0), an armchair by Hans Vollmer (death date not recorded), a pair of
shoes (two objects in one photo), silver teapots (mirror-like surfaces). None of
the first four generated results was dropped.

"Harder-looking" candidates generated on 2026-12-29 (all CMA Open Access, CC0, seed 42, one
run each; review renders are in `outputs/image-to-3d/<id>-turntable.jpg`):

| id | Object (museum record) | Verdict from the turntable | Published |
|---|---|---|---|
| `candelabrum` | Candelabrum with Parrot (1938.305.1) | best: parrot, flowers, three cups and the openwork base hold up from every side | yes, first |
| `microscope` | Microscope (1974.15) | good: tube, pillar, stage, mirror cup and base are all separate and sound | yes |
| `mantel-clock` | Mantel Clock, c. 1780–90, Paris (2011.204) | front is good; from the side it is a thin slab, the dial numerals are smeared, the back shows an empty dark ring | no (kept out to stay at six samples; a reasonable seventh) |
| `incense-burner` | Incense Burner and Stand for an Altar Cross, 1150–75 (1926.555) | geometry good from all sides; hard for a lay visitor to recognise | no |
| `armor` | Field Armor in Maximilian Style, c. 1510–15 (2012.38) | shape over-smoothed into a mannequin (fluting lost, beak-like visor), texture dark | no |
| `helmet` | Close Helmet in Maximilian Style, c. 1520 (1916.1855) | geometry good, but the texture is black on half of the front and on the whole unseen side (mirror-like steel) | no |

The four unpublished candidates were removed from `samples.json` and `public/`; their raw
outputs remain in the git-ignored `data/intermediate/image-to-3d/`.

Generated geometry/texture/point clouds are published as CC0 1.0.

## Honest quality assessment (turntables and browser screenshots were looked at)

- **candelabrum** — the most complex input and a convincing result: the parrot, the
  porcelain flowers, the three candle cups and the pierced gilt base are all there, with no
  holes or floating pieces from any side. Differences from the photo: the thin stems are
  thicker and some leaves merge into lumps; flowers are simplified (petals blur); the gilt
  bronze reads as matte yellow-brown rather than metal; the back of the parrot and the far
  branches are invented and darker. 31 small floaters (7 % of the raw faces) were removed.
- **microscope** — tube, pillar with its rack, the leaf-shaped stage, mirror cup and the
  ebonised base are reconstructed as separate parts. The chased gilt ornament is reduced
  to a mottled texture and looks duller/browner than the polished original; the stage arm
  is thicker than in the photo.
- **armchair** — the visible side is faithful (frame, cushion, legs with casters). The
  back is a plain dark-green upholstered panel: plausible, invented. The inlay pattern on
  the frame is reduced to blotches. Legs are slightly thicker than in the photo.
- **teapot** — body, spout, lid and the thin wire handle are all reconstructed (the
  handle is thicker than the real wire and got a wrapped-cane look that the photo does
  not show). The painted bamboo is recognisably blue brushwork but **not the same
  drawing**; the unseen side carries invented motifs. Seen from the top, the lid area has
  a small region where the inside of the surface is visible.
- **toy-truck** — best of the four; shape matches from every side. The far side is
  noticeably darker than the photographed side, and the overall colour is a little more
  yellow/saturated than the photo.
- **shoe** — overall shape, heel and buckle are right. The gold filigree is simplified
  into blobs and the stone's speckle is lost; the inside of the shoe is plain.
- Polished metal remains the weak spot (see the unpublished helmet and armour above).
- All: colours carry the photo's lighting (baked highlights/shadows), fine patterns blur,
  dimensions are arbitrary. The input-view estimate is good for three samples and only
  approximate for the shoe (the photo looks down more steeply than the search grid
  allows), so its initial camera does not exactly match the photo.
- In the viewer's "Mesh" (wireframe) mode the 26 000 triangles are so dense at phone size
  that the object looks almost solid until zoomed in.

## Frontend (`frontend/src/demos/image-to-3d/`)

- `Viewer3D.tsx` (lazy chunk): plain three.js `GLTFLoader.parseAsync` + `OrbitControls`;
  no drei, no CDN assets, no decoders. View modes: colour / shape only (clay) / mesh
  (wireframe) / normals / points (point files fetched on first use). Light-direction
  slider, auto-rotate, +/− zoom, reset (back to the estimated input view), fullscreen
  (shared button; hidden where unsupported).
- Robustness: WebGL creation failure → message; `webglcontextlost` → message with a
  reload button; devicePixelRatio ≤ 2; renders on demand, the animation loop only runs
  while auto-rotating and stops when the tab is hidden or the stage is off-screen; plain
  mouse wheel scrolls the page (Ctrl/⌘ + wheel or pinch zooms); the stage is capped at
  62 dvh so a phone always has page to scroll by; geometry, materials, texture (and its
  ImageBitmap), render target, controls and renderer are released on unmount / sample
  switch (the component is re-mounted per sample).
- `data-vertices` / `data-faces` on the viewer are what three.js loaded;
  `data-painted` is the fraction of a 48² off-screen probe render that was drawn on.
- Pure logic + tests: `viewer-logic.ts` / `viewer-logic.test.ts`; `types.ts` (Zod).

## Verified vs. not verified

Verified (2026-12-28/29):
- `make infer DEMO=image-to-3d FORCE=1` (4/4 ok) and a second run (4/4 `cached`);
  `make assets-check`; `make report`.
- `pytest tests/test_image_to_3d.py` — 20 passed (clean-up, normalisation, sampling,
  UV raster, renderer conventions, view search, GLB writer/reader, published GLBs against
  their manifests). `tests/test_image_to_3d_glb_isolated.py` — 4 passed **in the worker
  env** (trimesh loads every published GLB with matching counts, UVs, texture, positive
  volume); skipped in the root env where trimesh is absent. ruff clean.
- `tsc -b`, Vitest (14 tests), oxlint clean for the demo.
- Playwright `E2E_PORT=4189 make e2e ARGS="image-to-3d"`: all four projects (Chromium and
  WebKit, 390×844 and 1440×900) pass; headless WebKit had WebGL, so the canvas assertions
  ran there too. Screenshots in `outputs/image-to-3d/shot_*.png` were read.

Re-verified after adding `candelabrum` and `microscope` (2026-12-29): only the new sample
ids were run (`make infer DEMO=image-to-3d SAMPLE=<id>`); the files of the four earlier
samples are byte-identical (sha256 compared before/after). Their `.cache-key` is now stale
because `samples.json`/`pipeline.py` changed, so a full `make infer DEMO=image-to-3d` will
redo their CPU stage from the kept raw output; that stage was re-run on a copy of the
armchair work folder and reproduced `model.glb` and the point cloud bit-for-bit, so only
`manifest.json` (timestamp, config hash, duration) and `.cache-key` would change.
pytest 22 passed, isolated GLB test 6 passed, ruff clean for this demo, `tsc -b`, Vitest 14,
`E2E_PORT=4186 make e2e ARGS="image-to-3d"` 20 passed / 4 skipped (the opt-in screenshot
test) on all four projects, `make assets-check` ok; 390×844 (WebKit) and 1440×900
(Chromium) screenshots were read.

Not verified:
- A real iPhone/Android device (touch gestures, memory, fullscreen behaviour). Pinch and
  two-finger pan were not exercised by the e2e tests (OrbitControls defaults).
- The context-lost path was not triggered in a test.
- Numerical equivalence of the Hugging Face DINOv2 features with upstream's `torch.hub`
  model, and any comparison against upstream TRELLIS' own GLB export.
- TripoSR, TRELLIS.2 and the other rejected models were not run; the quality ranking
  between them is from their papers/cards, not from experiments here.
- Only seed 42 was generated (also for the 2026-12-29 candidates; the choice among
  candidates is a choice of input photos, not of seeds); no cherry-picking across seeds, but also no variance study.

## Reproduce

    uv run python pipelines/image-to-3d/fetch_samples.py
    (cd pipelines/image-to-3d && env -u VIRTUAL_ENV uv sync)      # once
    make infer DEMO=image-to-3d          # FORCE=1 to regenerate; rm data/intermediate/image-to-3d/*/generate.key to redo the GPU stage
    make assets-check && make report
