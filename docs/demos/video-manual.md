# Video to Manual

A work video is split into steps; each step gets a keyframe, a title and a one-sentence
instruction (Japanese and English). The browser syncs the video with the step list, lets a
person correct the text and exports the manual. The generated text is a **draft**: about a
third of the steps below are wrong or vague (see "Quality").

## Pipeline (`pipelines/video-manual/`)

| File | Role |
|---|---|
| `pipeline.py` | orchestration, export |
| `media.py` | ffmpeg transcoding, frame reading (CPU) |
| `segment.py` | pure logic: time ↔ frame, change signal, boundaries, keyframes, validation |
| `adapter.py` | DINOv2 features (in-process); starts the VLM worker |
| `worker.py` | Qwen3-VL in a child process (isolated uv project: `pyproject.toml`, `uv.lock`) |
| `visualize.py` | review sheet → `outputs/video-manual/<sample>-sheet.jpg` |
| `fetch_samples.py`, `samples.json` | sources, licences, SHA-1 check |

1. **Transcode** (ffmpeg from the `imageio-ffmpeg` PyPI package; not installed system-wide):
   trim → constant frame rate → 640 px wide → near-lossless "master" (work dir). The
   published `video.mp4` (H.264 High, yuv420p, `+faststart`, no audio, keyframe every second)
   is encoded from the master, CRF raised from 25 until ≤ 2.4 MB. Frame counts are asserted
   equal, so frame indices/times are identical in analysis and playback.
2. **Sample** every `round(fps / 2)`-th frame (≈ 2 per second).
3. **Features** — DINOv2 ViT-B/14, fp16, 224 px high; `[CLS ; mean patch token]`, L2-normalised.
4. **Change signal** — `change[k] = 1 − cos(mean(feat[k−w:k]), mean(feat[k:k+w]))`, w = 1.5 s.
5. **Boundaries** — local maxima above `median + 2·MAD` (floor 0.03), strongest first,
   ≥ 3 s apart and from the ends, at most 10 steps. A step longer than 20 s is split at the
   strongest point of its middle half (`forced: true`, dashed in the chart).
6. **Keyframe** — within the step minus 15 % margins, drop frames whose similarity to the
   step mean is > 3 robust σ below the median, take the highest Laplacian variance.
7. **Text** — Qwen3-VL-8B-Instruct (child process). One call for the manual title (12 frames
   spread over the video), one call per step (5 evenly spaced frames + the keyframe, 512 px
   wide, plus the titles already written). Reply is JSON `{title_en, instruction_en,
   title_ja, instruction_ja}`; greedy decoding. A reply that is not valid JSON with all four
   fields fails the sample — nothing is patched by hand.
8. **Export** — `video.mp4`, `keyframe-NN.webp` (480 px), `thumb.webp`, `steps.json`,
   `signal.json`. `data_kind = model-output`. Also a motion-energy series (mean absolute
   grey difference between samples) for the chart; it is not used for segmentation.

Conventions (also in each manifest's `conventions.notes`): all times are seconds from the
start of `video.mp4`; constant fps; frame n is shown during `[n/fps, (n+1)/fps)`; steps are
half-open, contiguous and cover the video; `keyframeTime = (n + 0.5)/fps`; a boundary lies
midway between the two feature samples it separates (±0.25 s resolution).

### How the Japanese text is produced

By the **same local VLM in the same reply** as the English (prompted to write natural
Japanese with the same meaning). No translation model, no external API, no manual edits.
The raw replies are kept in `data/intermediate/video-manual/<sample>/vlm-result.json`.
The sample *titles* in the sample selector (`samples.json`) are written by hand; the "task
name" shown inside the demo is model output.

## Models

| Model | Revision | Licence (weights, model card) | Precision | Peak VRAM | Time |
|---|---|---|---|---|---|
| `facebook/dinov2-base` | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | Apache-2.0 | fp16 | 359 MiB (torch, runner) | < 2 s / sample |
| `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | Apache-2.0 | language model 4-bit NF4 (bitsandbytes 0.51), vision encoder BF16 | 6 286 MiB allocated / 6 404 MiB reserved (torch, measured in the worker) | load ≈ 5 s, generation 11–18 s / sample |

`make report` shows only the parent process (359 MiB): the VLM runs in a child process, so
its peak is measured there (`torch.cuda.max_memory_allocated`) and stored in
`manifest.data.vlm`. Whole sample: 37–62 s including transcoding (the 62 s run includes the
1080p source decode).

Why 8B in 4 bits: `Qwen3-VL-4B-Instruct` in BF16 (root environment, no extra packages) was
tried first. Its Japanese had broken loan words ("シンフォニーボウル", "サーピングポット",
"ラaser") and it repeated the same title for four steps of the steak video. 8B/NF4 is
clearly better but not clean (below). 8B in BF16 (17.5 GB) does not fit 16 GB.

The worker environment lives in `data/intermediate/video-manual/.venv-vlm` (set through
`UV_PROJECT_ENVIRONMENT`; kept out of `pipelines/` so the cache's code hash does not walk a
virtualenv). The worker runs with `HF_HUB_OFFLINE=1` and `USE_HUB_KERNELS=NO` — without
the latter, transformers 5.27 tries to download pre-compiled kernels from the Hub when the
`kernels` package is present.

## Samples

All from Wikimedia Commons; licence metadata read from the API for the exact file and the
download verified against the recorded SHA-1.

| id | Source file (Commons) | Author | Licence | Commons review | SHA-1 | Used |
|---|---|---|---|---|---|---|
| `syphon-coffee` | [How to brew Coffee using the laws of physics - with the Hario Syphon Technica.webm](https://commons.wikimedia.org/wiki/File:How_to_brew_Coffee_using_the_laws_of_physics_-_with_the_Hario_Syphon_Technica.webm) | Coffee Circle | CC BY 3.0 | YouTubeReviewBot | `a648ea67d879483f3b2a26569fde870ddefd57ea` | whole, 67.0 s, 25 fps |
| `slicing-steak` | [Knife Skills- Slicing Steak For Stir Fry.webm](https://commons.wikimedia.org/wiki/File:Knife_Skills-_Slicing_Steak_For_Stir_Fry.webm) | Serious Eats | CC BY 3.0 | human reviewer (2024-12-08) | `da336dbe6a1daea20e610c125b228ad8ffa804cf` | whole, 59.5 s, 30 fps |
| `chip-polishing` | [How-to expose flip chip CPU dies.webm](https://commons.wikimedia.org/wiki/File:How-to_expose_flip_chip_CPU_dies.webm) | Fritzchens Fritz | CC0 1.0 | Flickr review by trusted user | `01c8ffbeed4e369fbe4d24bd1832634a907ea5c4` | 0:02.5–1:14.5, 72.0 s, 30 fps |

Changes made: resized to 640 px, re-encoded, audio removed, (third clip) trimmed.
Attribution is shown under the video, in "Data & models", and in both exports.

Not used, and why: a laptop battery replacement video (CC BY claimed, but still in
"License review needed" on Commons → unverified); a microscope assembly time-lapse from a
PLOS ONE supplement (CC BY 4.0, but a recognisable person fills the frame); pineapple
peeling, a screw being driven (no step structure). **There is no packing sample and no
plain assembly sample** — Commons search was throttled most of the time and nothing
suitable with a verified licence turned up. The first video's title names a product brand
(needed for attribution); no logo is prominent in the frames.

## Quality — what is right and what is wrong (review sheets read on 2026-12-29)

`syphon-coffee` (8 steps) — the best sample. The video is edited, one shot per action,
and has small on-screen captions which the VLM reads.
- Boundaries match the shots, except that step 1 merges three short shots (syphon, grinder,
  kettle; all < 3 s) and step 7→8 is a forced split of a long take.
- Text: 6 of 8 steps are right. Step 1 ("Place the siphon coffee maker on the wooden
  surface") misses the grinding shown in the same step; step 5 ("Observe the coffee…") is
  a guess. "450 ml" is read from the caption.
- Japanese: grammatical, but サイフォン is written 「シフォン」 everywhere, and
  「加熱源を点灯します」「混ぜ物」 are unnatural.

`slicing-steak` (8 steps) — weak. One scene, same objects throughout; the change signal
is nearly flat (threshold 0.10 vs. 0.28–0.33 on the others) and the boundaries are just
the camera cuts.
- The real procedure (trim the membrane → cut with the grain into wide strips → slice
  thinly against the grain) is not recovered. Step 3 is roughly right ("separate a strand
  of meat from the main piece" = trimming). Steps 2, 4, 7, 8 are wrong ("thin slices",
  "diced", "chop finely"); 5 and 6 are vague. Step 8 is the closing beauty shot.
- Japanese mirrors the English errors; 「肉の糸」「小さな切れ目で切ります」 are unnatural.

`chip-polishing` (7 steps) — mixed; an unusual task with captions.
- Right: 4 (epoxy), 5 (remove transparency and tape — read from the caption), 7 (sanding).
- Partly right: 1 (thermometer is there, but the step also contains pulling the chip off
  the hot plate), 6 (the chip is being sanded on glass, described as "lift carefully").
- Wrong: 2 (finger-sanding described via the caption only), 3 (the sheet is being *placed*
  on the glass, the text says peeled off). The task title ("Cleaning and polishing a small
  metal sample") misses that it is a CPU die.

Overall: usable as a first draft on an edited, captioned video; on a continuous
single-scene video both the segmentation and the text are unreliable. No reference
procedures were written and no accuracy number is claimed.

## Browser (`frontend/src/demos/video-manual/`)

- `<video playsInline muted preload="metadata" controls>`, no autoplay; seeking through
  `currentTime` (deferred until `loadedmetadata` if needed). On phones the video stays
  pinned under the header while the step list scrolls.
- Current step from the playback position (`requestAnimationFrame` while playing).
  Step list, timeline bar, time-per-step bars, keyframe gallery and the change-signal chart
  all seek the video.
- Editing: per language, local state only. A step whose text differs from the model output
  is marked "Edited by a person" (list, Markdown, print); per-step restore and global reset.
- **Markdown export**: one self-contained file; keyframes are embedded as `data:` URIs via
  reference-style images, definitions at the end of the file so the text stays readable.
  Chosen over relative links because a single file can be shared without a zip. Trade-off:
  some viewers (e.g. GitHub) do not render `data:` images. User text is escaped
  (`escapeMarkdown`) so edits cannot inject headings, links or HTML.
- **PDF**: `window.print()` with `print.css`; the manual is rendered into a portal under
  `<body>` that is hidden on screen and the only thing visible in print.
- Export language = UI language. `steps.json` / `signal.json` are validated with Zod
  (contiguity, coverage, keyframe inside step).

## Published assets (`frontend/public/demos/video-manual/`, 6.1 MB total)

| Sample | video.mp4 | keyframes + thumb | JSON | Total |
|---|---|---|---|---|
| `syphon-coffee` | 1.56 MB (CRF 25) | 40 kB | 5 kB | 1.61 MB |
| `slicing-steak` | 2.35 MB (CRF 29) | 108 kB | 5 kB | 2.46 MB |
| `chip-polishing` | 2.29 MB (CRF 29) | 46 kB | 5 kB | 2.34 MB |

## Verified (2026-12-29)

- `make infer DEMO=video-manual` → 3 × ok on the project GPU; second run → 3 × `cached`.
- `make assets-check` passes; `make report` lists the three runs.
- `uv run pytest tests/test_video_manual.py` — 31 passed; ruff clean.
- `tsc -b`, Vitest (22 tests), oxlint clean.
- `E2E_PORT=4185 make e2e ARGS="video-manual"` — 36 passed in Chromium and WebKit,
  390×844 and 1440×900 (step tap → `currentTime`, playback → highlighted step, edit →
  Markdown download content, reset, print layout under print media emulation, sample
  switch, failed and malformed asset).
- Screenshots read: `outputs/video-manual/shot-*.png`; review sheets `*-sheet.jpg`.

## Not verified / limitations

- **Real iPhone Safari** was not tested (emulated WebKit only): inline playback, seeking
  before first play, the pinned video, the Markdown download and the print dialog need a
  check on a device.
- The real print dialog / saved PDF was not inspected, only the print-media rendering.
- No audio is used; no hand/object tracking; no cautions or tool lists are generated.
- Segmentation follows appearance: edited videos are split at cuts, continuous takes coarsely.
- 4-bit quantisation was not compared against 8-bit or full precision.
- H.264 comes from the GPL static ffmpeg build in `imageio-ffmpeg` (used as a tool; its
  output is not affected by the GPL).

## Reproduce

```bash
uv run python pipelines/video-manual/fetch_samples.py
UV_PROJECT_ENVIRONMENT=$PWD/data/intermediate/video-manual/.venv-vlm uv sync --project pipelines/video-manual
HF_HOME=$PWD/models/huggingface uv run python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-VL-8B-Instruct', revision='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b')"
make infer DEMO=video-manual          # FORCE=1 to regenerate
SHOTS=1 E2E_PORT=4185 make e2e ARGS="video-manual -g screenshots"
```

The VLM worker runs offline, so its weights (17 GB) must be downloaded first as shown;
DINOv2 is fetched by the pipeline on first use.
