# Video to Manual

A work video **without captions and without sound** is watched by a vision-language model,
which notes what the hands do every few seconds, groups those notes into steps and writes
each step: title, instruction, tools/parts, check point (English, then Japanese). The
browser syncs the video with the steps, shows the model's raw notes, lets a person correct
the text and exports the manual.

**Status: `beta`.** On our own check, 3 of the 10 published steps are right, 4 partly
right and 3 wrong (see "Quality"). The page says so. It is a first draft for a person to
correct, not a finished instruction.

## Is it transcribing subtitles? No — and now it cannot

The first version (2026-12-29) used no audio either, but two of its three clips had
captions burned in, and the model read them. Version 2 (2026-12-31) removes the doubt:

- The published clips have **no captions**. Where the source overlaid graphics (spec labels,
  inset photos in the laptop video), those time ranges were cut or the region is blurred
  beyond legibility **in the master the model sees and in the published video alike**
  (`masks` / `clips` in `samples.json`, recorded in each manifest under `data.inputs`).
- The audio track is dropped before any analysis (`-an`).
- Prompts tell the model not to read out printed text; what remains readable is print on
  the objects themselves (a battery's regulatory label, a bottle label), which does not
  describe the procedure.
- The page shows the model's per-window notes ("What the AI saw"), so a visitor can see
  the text being derived from what is on screen — including where it misreads it.

## Pipeline (`pipelines/video-manual/`, version 2)

| File | Role |
|---|---|
| `pipeline.py` | orchestration, export, review attachment |
| `manual.py` | prompts, reply parsing, windows, plan repair (standard library only; tested) |
| `segment.py` | pure logic: time ↔ frame, change signal, cuts, frame choice, keyframes, validation |
| `media.py` | ffmpeg: clip joining, masking, transcoding, frame reading (CPU) |
| `adapter.py` | DINOv2 features (in-process); cached client for the VLM worker |
| `worker.py` | the VLM in a child process (isolated uv project: `pyproject.toml`, `uv.lock`) — a dumb `ask(images, prompt)` server |
| `visualize.py` | review sheets → `outputs/video-manual/<sample>-sheet.jpg`, `-evidence.jpg` |
| `fetch_samples.py`, `samples.json` | sources, licences, SHA-1 check, clips and masks |
| `reference/` | reviewer-written reference procedures and verdicts (evaluation only) |

1. **Master** (ffmpeg from the `imageio-ffmpeg` PyPI package): masks → keep the listed
   source ranges and join them → constant frame rate → 1280 px wide, near-lossless. The
   published `video.mp4` (640 px, H.264 High, yuv420p, `+faststart`, no audio, a keyframe
   every second) is encoded from this master, CRF raised from 25 until ≤ 2.4 MB. Frame
   counts are asserted equal, so indices and times are identical in analysis and playback.
2. **Sample** 2 frames per second; **DINOv2** ViT-B/14 feature per frame; change signal
   `1 − cos(mean(feat[k−w:k]), mean(feat[k:k+w]))`, w = 1.5 s.
3. **Windows**: split at hard cuts (change > 0.2), then every shot into ≈ 4 s windows.
4. **Scene** (1 call, 8 frames): the work object, tools and parts that appear — names for stage 7.
5. **Observe** (1 call per window, 5 frames, 1024 px): JSON `{working, action, objects,
   change}`. Windows are independent — an earlier version passed the previous note along
   and the model started copying it.
6. **Task** (1 call) and **plan** (1 text-only call over the whole note log): the model
   returns steps as window ranges. Only each step's *first* window is trusted
   (`repair_plan`), so overlaps and gaps cannot break the output; steps whose windows are
   all idle are folded into the step before (`merge_idle_steps`). Each boundary then moves
   to the strongest picture change within 1.5 s.
7. **Write** (1 call per step): up to 8 frames chosen by farthest-point sampling on the
   DINOv2 features (first and last frame of the step always included, so the state before
   and after is shown), plus the outline, the item list and the step's notes ("they may be
   wrong; trust the images") → `{title, instruction, tools, check}`.
8. **Japanese** (text only): the whole English manual in one call, so terms stay
   consistent; the reply must mirror the English structure (same steps, tools, checks) or
   the pipeline falls back to step-by-step translation. The notes are translated in chunks
   of 8 with the manual's tool glossary.
9. **Export** — `video.mp4`, `keyframe-NN.webp`, `thumb.webp`, `steps.json`, `notes.json`,
   `signal.json`. `data_kind = model-output`; the review fields are marked as manual annotation
   in `conventions.notes.review`.

Greedy decoding everywhere. Every prompt and reply is kept in
`data/intermediate/video-manual/<sample>/vlm-transcript.json`; replies are cached by
(model, prompt, image bytes), so a rerun that changes nothing the model sees republishes
without loading the model. **No text is patched by hand** — a malformed reply fails the
sample. The sample *titles* in the selector are written by hand; the "task name" inside
the demo is model output.

## Models

| Model | Revision | Licence | Precision | Peak VRAM | Time |
|---|---|---|---|---|---|
| `facebook/dinov2-base` | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | Apache-2.0 | fp16 | 359 MiB (torch, runner) | < 2 s / sample |
| `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | Apache-2.0 (model card metadata `license: apache-2.0` and the `LICENSE` file in the repository, read 2026-12-31) | language model 8-bit (bitsandbytes), vision encoder BF16, reasoning mode off | 13 309 MiB allocated / 13 604 MiB reserved (laptop sample, measured in the worker) | load ≈ 15 s; generation 180 s (27 calls) and 263 s (33 calls) per sample on a single consumer GPU (16 GB) |

The peak is close to the 14 GB target; it comes from the 8-frame calls at 1024 px.
`make report` shows only the parent process (359 MiB) — the VLM's own measurement is in
`manifest.data.vlm`.

What was tried, on the observation stage of the same clips (reading the notes side by side):

| Variant | Result |
|---|---|
| Qwen3-VL-8B, 4-bit, 512 px frames (version 1 setting) | calls a pry pick "peeling stickers"; never notices buffer being poured |
| Qwen3-VL-8B, 4-bit, 1024 px | slightly better names; same misreadings |
| Qwen3-VL-8B, 8-bit, 1024 px | notices the pouring; still invents actions; 2.4× slower |
| Qwen3.5-9B, 4-bit (NF4) | degraded: broken phrases ("to the pipette, with the pipette"), copies its context — the architecture does not survive NF4 |
| **Qwen3.5-9B, 8-bit, 1024 px** | best of the five: names the electrophoresis tank, the memory shield and the tip box correctly; still misreads fast or small actions |

Models larger than this do not fit 16 GB in a supported precision (the 27B/35B Qwen
models need > 16 GB even in 4 bits). No external API was used at any point.

The worker environment lives in `data/intermediate/video-manual/.venv-vlm`
(`UV_PROJECT_ENVIRONMENT`), runs with `HF_HUB_OFFLINE=1` and `USE_HUB_KERNELS=NO`
(transformers then uses its reference PyTorch implementation of the model's linear-attention
blocks — correct but slower).

## Samples

Both via Wikimedia Commons; the download is verified against the SHA-1 Commons records.

| id | Source file (Commons) | Author / licensor | Licence | How the licence was verified | SHA-1 | Used |
|---|---|---|---|---|---|---|
| `laptop-service` | [How to open HP ProBook 440 G11 - disassembly and upgrade options.webm](https://commons.wikimedia.org/wiki/File:How_to_open_HP_ProBook_440_G11_-_disassembly_and_upgrade_options.webm) | LaptopMedia | CC BY 3.0 | Commons: `{{YouTube CC-BY|LaptopMedia}}`, **Commons licence review still pending** ("License review needed (video)"). Therefore checked at the source on 2026-12-31: the YouTube page of video `EGUYmjnz-CQ` (channel LaptopMedia) shows the metadata row "License — Creative Commons Attribution license (reuse allowed)". | `7b4ea19b8e06eb0312568bc137b0a95da7d195ef` | source 0:09–0:42.5, 1:00–1:13.3, 1:18.7–1:20.2, 1:24–1:37, 1:39.5–1:44.5 joined (66.3 s, 30 fps); three regions blurred where spec graphics were overlaid |
| `gel-loading` | [Agarose Gel Electrophoresis - Assembling the Rig and Loading-Running the Gel.webm](https://commons.wikimedia.org/wiki/File:Agarose_Gel_Electrophoresis_-_Assembling_the_Rig_and_Loading-Running_the_Gel.webm) | The Community College Consortium for Bioscience Credentials (video by Courtney Harrington, Forsyth Tech) | CC BY 3.0 | Commons permission field: "This work by The Community College Consortium for Bioscience Credentials is licensed under a Creative Commons Attribution 3.0 Unported License"; Commons `{{LicenseReview}}` passed (reviewer Revent, 2015-04-01). Source page of video `9QzKuWmdsrs` re-checked 2026-12-31: "License — Creative Commons Attribution license (reuse allowed)". | `66c2c5dc4ffe22dce2bbe472b9957420ccbe354e` | source 0:12.6–0:41.5, 1:15–1:38, 2:11.5–2:30, 4:31.5–4:50 joined (88.9 s, 15 fps); no masks needed (the name caption at 0:06–0:12 and the part with a face are outside the ranges) |

Changes made (stated in each manifest's `source.description`, under the video via the
credit line, in "Data & models" and in both exports): excerpts joined, graphics blurred
(laptop), resized, re-encoded, audio removed.

People and brands: hands and forearms only (gloved); no face in either clip. The laptop's
maker is named in the source title (needed for attribution) and a small logo is visible
on the battery label; the lab clip shows a tissue-box brand in the background of a few
shots. Neither is prominent.

Not used, and why:

| Candidate | Reason |
|---|---|
| the three version-1 clips (syphon coffee, slicing steak, CPU die) | captions burned in (two of them) or no step structure; cooking is not the audience's kind of task |
| Foldscope paper-microscope assembly (PLOS ONE supplement, CC BY 4.0, hands only) | tried end to end with section title cards masked: the parts are small, similar and unnamed, and every generated step came out vague ("press the small strip into the base") — nothing a visitor could check |
| other LaptopMedia teardown videos (57 on Commons, CC BY 3.0) | same format; one is enough |
| CDC "Assemble a Manufacturer-filled Syringe" (public domain) | a presenter's face throughout, bullet-point captions |
| "Collections in Motion: Folding Miyake …" (CC BY 3.0), "Replacing a wire string on an Irish harp" (CC BY 3.0), "Folding a Brompton" (CC BY 4.0) | a face, or not a workplace task |
| Internet Archive "how to replace/repair …" items | licence set by an uploader who is not the author → not verifiable |
| Open Source Ecology build videos, most Commons how-tos | CC BY-SA (share-alike was outside the accepted licences) |

There is still **no packing sample and no machine-operation sample**: Commons full-text
search was rate-limited or "too busy" for most queries on 2026-12-31, and nothing suitable
with a verifiable licence turned up in the categories that could be listed.

## Quality — reference procedures and verdicts (2026-12-31)

For each sample the reviewer (the coding agent that built this) wrote a reference
procedure from contact sheets of the published clip (`reference/<sample>.json`), then
judged every generated step against it and against the frames the model was shown
(`outputs/video-manual/<sample>-evidence.jpg`): `right` / `partly` / `wrong`
(`reference/<sample>.review.json`, rules in `reference/README.md`). One reviewer, no
second opinion. The verdicts are bound to the text by `textHash`.

`laptop-service` — 5 steps: **2 right, 2 partly, 1 wrong** (text `585814a758089707`)

| # | Generated (title — instruction) | Reference | Verdict |
|---|---|---|---|
| 1 | Inspect laptop exterior — place the laptop on a flat surface and inspect the bottom cover for damage or missing screws | undo the bottom-cover screws (done in a fraction of a second in this time-lapse) | wrong — invents an inspection, misses the screws |
| 2 | Remove bottom cover — use the blue plastic pry tool, start at the edge and work around the perimeter | slide a plastic pick round the edge to release the clips; lift the cover off | right |
| 3 | Remove the battery — press down on the battery connector to secure it, then lift the battery out | unplug the battery connector; undo the battery screws; lift the battery out | partly — connector is unplugged, not pressed; screws missing |
| 4 | Remove Battery Shield — insert the pry tool under the edge of the metal shield and pry it up (check: RAM slots revealed) | pry up the metal shield over the memory with a plastic spudger | right — the name "battery shield" is off |
| 5 | Replace RAM module — remove the memory module and insert a new one | spread the clips and pull the memory module out | partly — no new module is inserted in the clip |

`gel-loading` — 5 steps: **1 right, 2 partly, 2 wrong** (text `91784d89fc301b80`)

| # | Generated | Reference | Verdict |
|---|---|---|---|
| 1 | Position the electrophoresis tank — move the clear container with electrodes to the center of the bench | take the gel tray out of the casting stand | wrong |
| 2 | Load gel casting tray — place the glass plate into the casting tray, move the tray to the tank, pour the liquid from the graduated cylinder into the tank | carry the gel tray to the tank and lower it in; pour buffer until the gel is covered | partly — tray and pouring right, "glass plate into the tray" invented |
| 3 | Dispense sample into gel — remove the plastic cover; pipette liquid from a test tube into the apparatus | set the pipette volume on the dial; fit a tip | wrong |
| 4 | Load samples into the electrophoresis wells — pipette liquid from the tubes in the rack into the wells of the gel | draw up the sample; dispense into a well | right |
| 5 | Load reagents into tube rack — open the green box and dispense liquid into the tubes | open the tip box for the next tip | partly — the box is opened, nothing is dispensed |

**Total: 3 right, 4 partly, 3 wrong of 10.** The reference procedures have 7 and 8 steps;
the model produced 5 and 5, so it also merges steps.

What goes wrong, by cause: quick actions between sampled frames (screws, a connector
being unplugged); hands that gesture while a lecturer talks, read as actions; transparent
labware; plausible continuations that are not in the video ("insert a new one"); parts
named by guess ("battery shield").

Compared with version 1: its own review (no reference written) counted about 14 of 23
steps as right, but on captioned, edited clips where the captions supplied part of the
answer — the numbers are not comparable. On caption-free footage the old pipeline's
model produced worse notes than the current one (table under "Models").

Japanese (read by the reviewer): grammatical and readable; polite instruction style is
consistent; the earlier broken katakana (「シフォン」, 「フ lap」) no longer occurs.
Remaining flaws: 「ノート PC」 with a space, 「装入」 for "load" where 「注入」 would be
usual, titles mixing 「〜を取り外す」 and 「〜の配置」 styles, and the Japanese repeats every
factual error of the English. A glossary of common tool words in the translation prompt
fixed 「プライヤー工具」 (for "pry tool") → 「ヘラ」, 「転送」 → 「移す」, 「ベッド」 (for
"bench") → 「作業台」.

## Browser (`frontend/src/demos/video-manual/`)

- `<video playsInline muted preload="metadata" controls>`, no autoplay; seeking through
  `currentTime` (deferred until `loadedmetadata` if needed). On phones the video stays
  pinned under the header while the step list scrolls.
- Evidence card: "No audio and no subtitles are used…", the reviewer's counts ("Our
  check: of 5 steps, 2 right, 2 partly right, 1 wrong"), and the draft warning.
- Step card: title, instruction, check point, tool/part chips, and — for steps judged
  partly right or wrong — a badge with our verdict until a person edits the step.
- Editing: title, instruction and check point, per language, local state only; "Edited by
  a person" mark, per-step restore, global reset.
- "What the AI saw": the model's note for every window, tap to seek; the current window
  is highlighted during playback.
- Timeline, time-per-step bars, keyframe gallery and the change chart all seek the video.
- **Markdown export**: one self-contained file, keyframes embedded as `data:` URIs through
  reference-style images; tools, check point and the quality statement included; user text
  escaped. **PDF**: `window.print()` with `print.css`.
- `steps.json`, `notes.json`, `signal.json` validated with Zod (contiguity, coverage,
  review counts adding up).

## Published assets (`frontend/public/demos/video-manual/`, 4.6 MB)

| Sample | video.mp4 | keyframes + thumb | JSON | Total |
|---|---|---|---|---|
| `laptop-service` | 2.32 MB (CRF 31) | 73 kB | 17 kB | 2.4 MB |
| `gel-loading` | 2.26 MB (CRF 32, 15 fps) | 109 kB | 18 kB | 2.4 MB |

## Verified (2026-12-31)

- `make infer DEMO=video-manual` → 2 × ok on the project GPU (through the GPU lock).
- `uv run pytest tests/test_video_manual.py tests/test_video_manual_manual.py`; ruff clean.
- `tsc -b`, Vitest (28 tests in the demo), oxlint.
- `E2E_PORT=4185 make e2e ARGS="video-manual"` — Chromium and WebKit, 390×844 and 1440×900.
- `make assets-check`.
- Screenshots read: `outputs/video-manual/shot-*.png`; review sheets `*-sheet.jpg`,
  `*-evidence.jpg`; model logs `*-log.txt`.

Exact counts are in `docs/STATUS.md`.

## Not verified / limitations

- **Real iPhone Safari** was not tested (emulated WebKit only).
- The real print dialog / saved PDF was not inspected, only the print-media rendering.
- One reviewer wrote the references and the verdicts; a domain expert may judge differently.
- Two samples only, and neither is packing or machine operation.
- The model sees ~1 frame per second: quick actions are invisible to it by construction.
- Peak VRAM 13.3 GB leaves little headroom on 16 GB; longer steps or more frames per call
  would need a lower frame resolution.
- H.264 comes from the GPL static ffmpeg build in `imageio-ffmpeg` (used as a tool; its
  output is not affected by the GPL).

## Reproduce

```bash
uv run python pipelines/video-manual/fetch_samples.py
UV_PROJECT_ENVIRONMENT=$PWD/data/intermediate/video-manual/.venv-vlm uv sync --project pipelines/video-manual
HF_HOME=$PWD/models/huggingface uv run python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3.5-9B', revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a')"
make infer DEMO=video-manual          # FORCE=1 to regenerate; replies are cached per work dir
SHOTS=1 E2E_PORT=4185 make e2e ARGS="video-manual -g screenshots"
```

The VLM worker runs offline, so its weights (19 GB) must be downloaded first as shown;
DINOv2 is fetched by the pipeline on first use. After `FORCE=1` with a changed prompt or
model the text changes, the `textHash` no longer matches `reference/*.review.json`, and
the page shows "not checked yet" until the steps are reviewed again.
