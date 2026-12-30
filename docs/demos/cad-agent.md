# AI-built CAD Parts (`cad-agent`)

Four everyday mechanical parts, each modelled from a written request by an AI coding agent
that issued SolidCraft CAD commands. The page replays the recorded build step by step, shows
nine precomputed parameter variants per part with measured size / volume / weight, and offers
the real STEP and 3MF files.

## What "the AI" is here — and what the page may claim

- The modelling commands in `pipelines/cad-agent/parts/*.json` were written **at development
  time** by an AI coding agent (Claude, in Claude Code) from the request stored in the same
  file. That is the only AI involvement.
- No script calls any AI or inference API. `pipeline.py` only replays the stored commands in
  SolidCraft, a deterministic CAD kernel, on the CPU. Nothing runs on the public site except
  the viewer.
- Mode badges: `precomputed` + `interactive`. The request card says, in both languages, that
  the commands were written during development and that the visitor is replaying a recording;
  the first limitation repeats it. A Vitest test pins those sentences.
- `generation.dataKind` is `model-output`: the published thing (the command list) is the
  output of an AI model; the geometry is what a CAD kernel computes from it. `manifest.models`
  lists both the agent and SolidCraft so the provenance panel shows it.
- Geometry was never edited outside SolidCraft. The pipeline adds exactly one command of its
  own after the agent's: `material.assign` (so that SolidCraft's measure reports the weight).

## SolidCraft: install, version, licence readings (read on 2026-12-30)

| | |
|---|---|
| Project | <https://github.com/tangency-labs/solidcraft> — open-source parametric 3D CAD in Rust |
| Version | 0.77.0 (release published 2026-12-29) |
| File | `solidcraft-cli-0.77.0-linux-x86_64.tar.gz`, 191 416 951 bytes |
| SHA-256 | `a08192e8cc7cf81939b4c66b193b2ed805a3ddeda1e28fc08987d38a5ba4c0f8` — equal to the line in the release's `SHA256SUMS.txt` |
| Installed to | `.tools/solidcraft/0.77.0/` (git-ignored) by `pipelines/cad-agent/fetch_solidcraft.py`; pin in `pipelines/cad-agent/solidcraft.json` |
| Ran as-is | Yes (glibc 2.35 Linux); the binary links only `libc`, `libm`, `libgcc_s`. No build from source, no Rust toolchain. |
| GPU | Not used. Only `run`, `eval`, `exec` are called (no `snapshot` / `render`), with `SOLIDCRAFT_GPU=cpu` set for every call. |

Files read in full: `LICENSE-BRAND`, `NOTICE`, `DISCLAIMER.md`, `LICENSE-MIT` (tag v0.77.0).

**Code** — `NOTICE`: "Licensed under the MIT License or the Apache License, Version 2.0, at
your option". The geometry kernel (solidcore) is Apache-2.0. Nothing of SolidCraft is
redistributed by this site: the binary stays in `.tools/`, and the published files are our own
designs' exports. Neither licence puts terms on files made with the program.

**Brand** — `LICENSE-BRAND` (SPDX `LicenseRef-SolidCraft-Brand`) covers "The SolidCraft name,
logo, app icon and brand kit" and "The interface icon artwork". Key sentences:

- Allowed without asking (2c): "Show SolidCraft, with its name, logo and icons, in reviews,
  tutorials, articles, videos and teaching, **and use the name to refer to SolidCraft**."
- Needs written permission (3a): "Using the interface icon artwork in another program,
  product, service or library."
- Needs written permission (3d): "Using the SolidCraft name, logo or app icon to name,
  promote or endorse anything else."
- "The MIT and Apache licences grant no right to use the SolidCraft name, logo or app icon as
  a mark".

What this demo does with that: the name appears only as plain text that says which program
was used ("made with SolidCraft 0.77.0 (open source)"), next to a sentence that the site is
not affiliated with or endorsed by its makers. The demo is not named after it, no logo, icon
or screenshot of its interface is used, and every picture is drawn by our own code (three.js
in the browser, a small software renderer for thumbnails).

**Disclaimer** — `DISCLAIMER.md`: "Results produced with the files, such as geometry, meshes,
analyses and simulations, can be wrong. A qualified person must check them before anyone
relies on them for a design, manufacturing or safety decision." and "Do not use the name of
Tangency Labs or of a contributor to suggest such an endorsement without written permission."
Both are reflected in the limitations and the credit line; Tangency Labs is not named on the site.

## How the parts were authored (the honest record)

Each part file holds the request (ja + en), the exact command sequence grouped into replay
steps, the corrections that were needed, and the listed parameter values. While writing a
part, every run of its script went through `authoring/try.py`, which appends to
`authoring/attempts.jsonl`; the "runs" and "refused" numbers on the page are counted from
that file by the pipeline, not typed in.

| Part | Steps | Commands | Script runs | Refused by the CAD | Corrections |
|---|---|---|---|---|---|
| `enclosure` | 10 | 37 | 6 (built up in three stages, then three revisions) | 0 | 2 — both were results that *ran* but were wrong |
| `hose-adapter` | 7 | 16 | 2 | 1 | 1 |
| `bracket` | 6 | 22 | 2 (two stages) | 0 | 0 |
| `parts-tray` | 7 | 24 | 1 | 0 | 0 |

The corrections, as shown on the page:

1. `enclosure`: the lid's countersunk holes defaulted to "through all" and drilled on through
   the case's screw posts. The command succeeded; the case's volume falling from 37 119.9 to
   36 302.4 mm³ gave it away. Fixed with `depth: "wall"`.
2. `enclosure`: the slot width was a plain number, hence not a driven dimension, so the slots
   widened and merged when the height changed. Only the review renders of the H = 24 / 44
   variants showed it (the default build was fine). Fixed with a `slot_w` parameter.
3. `hose-adapter`: SolidCraft refused the tip chamfer ("the largest distance that fits is
   0.825 mm") because a corner of the barb's triangular profile stuck out of the stem's end.
   The profile was redrawn as a four-point wedge.

Not counted as runs of a part: reading SolidCraft's built-in agent guide
(`solidcraft-cli skill solidcraft-modeling` and its `reference.md`), one run of that guide's
own worked example to confirm the binary works, command look-ups (`solidcraft-cli commands`),
and rebuilds of finished scripts for review renders and parameter tests (`authoring/look.py`).

## Pipeline (`pipelines/cad-agent/`)

```
parts/<id>.json          request, steps (commands), parameters, corrections      (authored by the AI agent)
authoring/attempts.jsonl the attempt log                                         (written by try.py)
solidcraft.json          pinned version, URL, SHA-256
fetch_solidcraft.py      download + verify into .tools/
cadlogic.py              pure: step prefixes, variant grid, attempt counts, the acceptance check
meshtools.py             pure: STL parse, weld, volume, watertightness, GLB writer/reader, software renderer
pipeline.py              orchestration (NEEDS_GPU = False)
```

Per part: build the full script and save the design → for k = 1…n rebuild from the first k
steps and export (step replay) → for each of the 3 × 3 parameter combinations rebuild the saved
design with `run --in design.sc --param …` and export → export STEP and 3MF of the default →
thumbnail and review sheets.

Every build is exported twice: a display mesh (chord tolerance 0.12 % of the part's diagonal,
flat faces meshed from their boundary) that becomes the GLB, and a check mesh (chord 0.003 mm)
that is only measured and then deleted.

### Acceptance check (a failing build raises and nothing is published)

Computed from the triangles with numpy/scipy, without SolidCraft:

- closed solid: 0 boundary edges, 0 non-manifold edges, 0 inconsistently oriented edges
- number of connected pieces = number of bodies SolidCraft reports
- |kernel volume − mesh volume| / larger ≤ 5 × 10⁻⁴ on the check mesh
- bounding box within 0.01 mm of SolidCraft's
- SolidCraft's mass = its volume × the stated density (to 10⁻⁶)
- the display mesh is itself a closed solid
- STEP: read back by SolidCraft as a foreign file → same body count, volume equal to 10⁻⁶
- 3MF: parsed from the zip/XML → closed, same piece count, volume within 0.3 %, same bounding box

### Conventions (also in each manifest's `conventions.notes`)

Millimetres, mm³, grams. GLB: y up, right-handed (CAD z → y, CAD y → −z), one mesh, float32
positions + uint16/uint32 indices, no normals/materials/extensions. STEP and 3MF: CAD frame,
z up. `data.frame` is the box around every step and variant of a part (GLB frame) so the camera
can stay still. `data.view`: azimuth 0 = from −y, positive towards +x.

## Measured (run of 2026-12-30, `make infer DEMO=cad-agent`, CPU only, 12–43 s per part)

Default design of each part; "mesh volume" is the independent computation on the check mesh.

| Part | Size (mm) | Faces | Kernel volume (mm³) | Mesh volume (mm³) | Gap | Worst gap over all steps + variants | Material → mass |
|---|---|---|---|---|---|---|---|
| `enclosure` (case + lid, lid drawn 14 mm above) | 90 × 60 × 48.4 | 128 | 50 592.47 | 50 589.129 | 6.6 × 10⁻⁵ | 9.5 × 10⁻⁵ | ABS 1.06 → 53.63 g |
| `hose-adapter` | 19.63 × 17 × 35 | 27 | 3 396.20 | 3 396.152 | 1.4 × 10⁻⁵ | 2.5 × 10⁻⁴ | brass 8.5 → 28.87 g |
| `bracket` | 40 × 110 × 90 | 33 | 45 265.20 | 45 265.514 | 7.0 × 10⁻⁶ | 1.2 × 10⁻⁵ | aluminium 2.7 → 122.22 g |
| `parts-tray` | 160 × 100 × 30 | 129 | 86 586.69 | 86 597.466 | 1.2 × 10⁻⁴ | 1.6 × 10⁻⁴ | PLA 1.24 → 107.37 g |

Hand checks done while authoring: bracket after the first two steps 47 910.0 mm³ = L-profile
975 mm² × 40 + rib 1 782 mm² × 5 (exact); enclosure lid 13 472.5 mm³ against 13 472.7 computed
by hand (plate − corner loss + rim − four countersunk holes); vents + cable port remove
1 072.9 mm³ against 1 073 by hand.

**STEP files checked with a second CAD kernel.** One-off, not part of the pipeline:
`authoring/occ_check.py` reads the four published STEP files with OpenCascade (cadquery-ocp
7.x from PyPI, run with `uv run --no-project --with cadquery-ocp`). Result on 2026-12-30: all
four `valid=True`, every shell closed, 2 / 1 / 1 / 1 solids, bounding boxes identical, volume
gaps 1.5 × 10⁻⁷, 9.9 × 10⁻⁶, 1.9 × 10⁻⁸, 9.2 × 10⁻⁹.

### Published size

| Part | Steps + variants (GLB) | STEP | 3MF | Folder |
|---|---|---|---|---|
| `enclosure` | 18 files, 996 KB | 317 KB | 538 KB | 1.88 MB |
| `hose-adapter` | 15 files, 744 KB | 416 KB | 227 KB | 1.41 MB |
| `bracket` | 14 files, 121 KB | 150 KB | 85 KB | 0.38 MB |
| `parts-tray` | 15 files, 707 KB | 196 KB | 883 KB | 1.81 MB |
| **Total** | | | | **5.48 MB** (`make assets-check`: 5.23 MiB) |

The final display meshes have 5 768 / 5 450 / 856 / 5 128 triangles.

## Samples

| id | Request in one line | Parameters (3 values each, all 9 combinations rebuilt) |
|---|---|---|
| `enclosure` | case for a sensor board with screw posts, cooling slots, cable opening and a drop-in lid | length 70 / 90 / 120 mm (slot count follows it: 3 / 6 / 9), height 24 / 32 / 44 mm |
| `hose-adapter` | G1/4 threaded fitting with a 17 mm hexagon and a barbed hose stem | hose inner diameter 8 / 10 / 12 mm, barbs 2 / 3 / 4 |
| `bracket` | 5 mm aluminium shelf bracket with rib, countersunk holes and slotted holes | arm length 80 / 110 / 150 mm, width 30 / 40 / 60 mm |
| `parts-tray` | tray divided into equal compartments with scooped bottoms and a label recess | columns 2 / 3 / 4, rows 1 / 2 / 3 |

No brand names or protected shapes: generic box, fitting, angle bracket and tray, dimensioned
by us. The G1/4 thread and M3/M4 clearances are public standards (SolidCraft's own tables).

## Honest quality assessment (review sheets and browser screenshots were looked at)

`outputs/cad-agent/<part>_steps.jpg` and `_variants.jpg` show every step and every variant
from four directions (two from above, one steeper, one from below); all 30 step builds and 36
variants were looked at. Browser screenshots at 390 × 844 and 1440 × 900 (Chromium and WebKit) are in the same folder.

- All four parts read immediately as what they are. The enclosure (two bodies, ten steps) and
  the fitting (a real modelled thread) are the striking ones; the bracket and tray are plain.
- The parts are *plausible*, not engineered: wall thicknesses, rib size, post diameters and
  the 0.2 mm lid clearance are sensible defaults chosen by the agent, not calculated.
- Known design shortcuts: the enclosure's posts are not tied to the walls with ribs; the lid's
  screw holes are sized for M3 while the posts have a plain 2.5 mm pilot hole; the tray's label
  recess does not move or resize with the parameters; the bracket's wall-hole spacing (40 mm
  vertically) is fixed; the fitting's hexagon has no chamfer and the thread has no undercut at
  the shoulder. None of this is hidden, but none is spelled out on the page beyond the general
  limitations.
- Display: curved faces are visibly faceted when zoomed in (the display meshes are deliberately
  coarse); edge lines are computed from a 42° crease angle, so a few short stray lines can
  appear on small fillets.

## Frontend (`frontend/src/demos/cad-agent/`)

`Demo.tsx` (request card, replay, variants, measurements, attempt record, downloads),
`CadViewer.tsx` (three.js: GLTFLoader + OrbitControls, creased normals and EdgesGeometry
computed on the device, one camera framed on `data.frame`, loaded models cached, render on
demand, everything disposed on unmount), `logic.ts` (pure, tested), `types.ts` (Zod schema of
`manifest.data`). No new npm dependency. The viewer is a second, separate three.js viewer:
it shares ideas but no code with `image-to-3d` (a demo never imports another demo, and that
demo's files were not to be touched); moving the common part to `src/lib` is possible later.

The replay advances one step every 1.5 s, stops on the last step, and stops when the tab is
hidden or the 3D stage leaves the viewport. On phones the request is folded to three lines.

## Verified vs. not verified

Verified (2026-12-30): binary hash; the binary runs unmodified; every published build passes
the acceptance check; STEP files validated with OpenCascade; all step and variant renders
looked at; Vitest (20), pytest (27 + the published-asset checks inside them), Playwright spec
(9 tests × mobile-chromium, mobile-webkit, desktop-chromium, desktop-webkit); screenshots at
both sizes looked at.

Not verified: a real iPhone (emulated WebKit only; pinch and two-finger pan untested on a
device); opening the STEP/3MF files in a mainstream CAD program or a slicer by hand
(OpenCascade and our own readers only); printing or machining any part; strength, fits,
tolerances, manufacturability; behaviour of the designs at parameter values other than the
nine listed per part.

## Reproduce

```
uv run --no-sync python pipelines/cad-agent/fetch_solidcraft.py     # download + verify the CLI
make infer DEMO=cad-agent FORCE=1                                   # about 2 minutes, CPU
make test-demo DEMO=cad-agent
cd frontend && E2E_PORT=4187 npx playwright test e2e/cad-agent.spec.ts
# optional second-kernel check of the STEP files
uv run --no-project --python 3.12 --with cadquery-ocp python pipelines/cad-agent/authoring/occ_check.py
```

To author a new part: write `parts/<id>.json`, run it with
`python pipelines/cad-agent/authoring/try.py <id> parts/<id>.json "<note>"` on every attempt
(this is what keeps the count honest), look at it with `authoring/look.py`, then add the id to
`SAMPLE_ORDER` in `pipeline.py` and `sampleOrder` in `metadata.ts`.
