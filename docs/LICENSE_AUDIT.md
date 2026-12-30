# Licence audit

What is published, under which terms, and what was actually verified. "Verified" means
the licence statement was read at the source named in the registry on the date given.

## Summary

| Item | Kind | Licence | Commercial use | Redistribution of what we publish | Verified |
|---|---|---|---|---|---|
| SAM 2.1 Hiera-L | model (outputs published) | Apache-2.0 | allowed | masks/polygons derived from it: allowed | 2026-12-28, HF model card metadata |
| DINOv2 ViT-B/14 | model (outputs published) | Apache-2.0 | allowed | feature vectors derived from it: allowed | 2026-12-28, HF model card metadata |
| count-anything images (2) | photos | Public Domain Mark / CC0 | allowed | allowed | 2026-12-28, via Openverse licence metadata + landing page URL recorded |
| MediaPipe Pose Landmarker lite/full + tasks-vision wasm | model + runtime **shipped to visitors** | Apache-2.0 | allowed | allowed with licence text (`wasm/LICENSE.txt` shipped) | 2026-12-28, model card PDF + npm package |
| CDC exercise clips (2) | video | Public domain (US federal work) | allowed | allowed | 2026-12-28, Commons API metadata of the exact files |
| TUM RGB-D frames (2) | dataset frames | CC BY 4.0 | allowed with attribution | allowed with attribution + changes indicated (in manifests) | 2026-12-28, official dataset page |
| Synthetic planar scenes, fictional documents | self-made | own work / CC0 | allowed | allowed | n/a |
| PP-OCRv5 det/rec, PP-DocLayout_plus-L | models (outputs published) | Apache-2.0 | allowed | OCR text derived from them: allowed | 2026-12-28, HF model cards |
| Noto Sans JP, Zen Kurenaido | fonts used to render samples (not shipped) | SIL OFL 1.1 | allowed | rendered images unrestricted | 2026-12-28, google/fonts |
| change-detection source photos (4) | photos, then script-edited | CC0 | allowed | allowed | 2026-12-28, Commons API per exact file |
| TRELLIS-image-large, DINOv2-reg-L, BiRefNet | models (outputs published) | MIT / Apache-2.0 / MIT | allowed | generated meshes: allowed (published as CC0) | 2026-12-29, HF model cards |
| Cleveland Museum of Art images (4) | photos | CC0 1.0 | allowed | allowed | 2026-12-29, museum Open Access API |
| Qwen3.5-9B | model (generated text published; weights not redistributed) | Apache-2.0 | allowed | allowed | 2026-12-31, model card + LICENSE |
| video-manual clips (2) | videos: excerpts joined, graphics blurred (1), re-encoded, audio removed | CC BY 3.0 ×2 | allowed with attribution | allowed with attribution + changes noted (credit line, Data & models, both exports) | 2026-12-31: Commons API per exact file + source video pages; the laptop clip's Commons licence review is still pending |
| BiRefNet_HR | model (mattes published) | MIT | allowed | allowed | 2026-12-29, HF model card |
| product-studio photos (4) | photos | CC0 1.0 | allowed | allowed | 2026-12-29, StockSnap photo pages |
| SigLIP 2 So400m | model (embeddings published) | Apache-2.0 | allowed | allowed | 2026-12-29, HF model card metadata |
| find-anything photos (4) | photos | PD ×2, CC0 ×1, CC BY 2.0 ×1 | allowed (attribution for the CC BY one) | allowed | 2026-12-28, Commons file pages |
| Grounding DINO base, LaMa big-lama | models (outputs published) | Apache-2.0 | allowed | allowed | 2026-12-29, HF model card; LICENSE files of advimman/lama and Sanster/IOPaint |
| SDXL 1.0 inpainting 0.1 | model (inpainted pixels published) | CreativeML Open RAIL++-M | allowed within Attachment A use restrictions | outputs: licensor claims no rights; weights not redistributed | 2026-12-29, licence text read in full (developer's reading, not legal advice) |
| empty-room photos (3) | photos, partly AI-inpainted | CC0 1.0 | allowed | allowed (inpainted regions labelled as AI-generated) | 2026-12-28, Commons API per exact file |
| franka_description meshes → `robot.glb` | 3D meshes shipped to visitors (reduced) | Apache-2.0 | allowed | allowed with licence, NOTICE and change statement (shipped in every scene folder) | 2026-12-29, repo LICENSE, NOTICE and `.dae` headers at the pinned commit |
| NVIDIA Isaac Sim 6.2.0.0 | simulator (recordings and renders of our own scene published) | NVIDIA Software License Agreement + product terms | allowed | no NVIDIA asset and no performance data about the software is published | 2026-12-29, licensing pages read by keyword search, **not in full**; no clause on output ownership was found |
| rsl_rl 6.1.0 (`rsl-rl-lib`) | PPO library used offline for training (robot-rl) | BSD-3-Clause | allowed | not redistributed | 2026-12-29, PyPI metadata |
| Isaac Lab "lift" task design (reward terms, PPO settings) | re-implemented from the published task definition for robot-rl; no code copied, Isaac Lab not installed | BSD-3-Clause (source) | allowed | n/a | 2026-12-29, SPDX headers on the docs site only |
| robot-il policy and recordings | own code and weights (no pretrained backbone, no third-party dataset); RTX-rendered camera frames of own primitives + the Apache-licensed robot | own work / CC0 | allowed | allowed (same reading of the NVIDIA terms as pick-and-place) | 2026-12-29 |
| VisA dataset photos (4 categories, 120 photos published, downsized) | dataset images | CC BY 4.0 | allowed with attribution | allowed with attribution + changes indicated (manifests, page) | 2026-12-29, publisher's GitHub README + NOTICE + LICENSE-DATASET, AWS Open Data registry page |
| TUM RGB-D sequences (3) → room-3d splats, 36 photo thumbnails, depth previews | dataset frames + derived 3D | CC BY 4.0 | allowed with attribution | allowed with attribution + changes indicated (in manifests) | 2026-12-29, official dataset page |
| gsplat 1.5.3 | library used offline (fitted Gaussians published) | Apache-2.0 | allowed | not redistributed | 2026-12-29, repo page |
| load-rate scenes (4) | self-made renders and simulated depth | own work / CC0 1.0 | allowed | allowed | n/a |
| nvidia-cuda-nvcc / -crt / -nvvm / -cccl 13.0.x | build tools used offline to compile gsplat | NVIDIA proprietary | n/a | not redistributed | 2026-12-29, PyPI |

Remaining demos: added as they land.

## Open points for the owner

- **Public Domain Mark** (USDA photo) is a statement that a work is free of known
  copyright, not a licence grant; US federal government works are public domain in the
  US. Low risk, but own photos remove the question.
- **Trademarks in photos**: shelf/product photos with visible brands were avoided on
  purpose. Keep avoiding them for a commercial portfolio.
- **Identifiable person in the Motion Coach clips** (a CDC presenter). Public-domain footage, with a no-endorsement note in the manifests; the owner may prefer to film their own clip.
- **`rgbd-office` sample** (TUM frame) shows a wall poster with a company logo, book spines and a plush toy in the background. Dataset licence is CC BY 4.0, but incidental trademarks are the owner's call; `rgbd-cabinet` has none.
- **MediaPipe `NOTICE`** (third-party notices, 1.4 MB) is not shipped alongside the wasm; decide whether to add it.
- **tasks-vision usage metrics**: the runtime tries to POST usage logs to Google. Blocked twice: a fetch guard in the demo and the site-wide Content-Security-Policy (`connect-src 'self'`). Keep both when upgrading the package.
- **Trademarks / third-party artwork inside CC0 photos** (CC0 covers the photographer's rights only): `tools` (two tool-brand logos; used by change-detection and count-anything), change-detection `desk` (phone and camera brand marks), `room` (wall posters, a framed photo). Probably incidental; options are to blur them in the pipelines or use own photos.
- **Commons licence metadata is uploader-asserted**; several CC0 photos arrived via stock-photo sites.
- **image-to-3d**: offline tools include `easydict` (LGPL-3.0, not shipped). The `shoe` sample is a hardstone miniature (museum object), not a wearable shoe — a plain CC0 shoe photo would suit the e-commerce story better. The toy truck is a found CC0 museum object catalogued under a maker's name; no logo or character is visible.
- **video-manual**: `laptop-service` — licence confirmed on the source video page only (Commons review pending): re-check before a wider launch; the maker and model of the laptop are named in the source title (kept only in the attribution) and a small logo is on the battery label. `gel-loading` — a tissue-box brand is in the background of a few shots.
- **product-studio**: the fetch script submits StockSnap's own download form (low volume, but scraping-like and fragile). The sneaker silhouette resembles a well-known style even without a logo. BiRefNet loads with `trust_remote_code` at a pinned revision.
- **find-anything `work-desk`**: licence is fine (PD-self) but the photo shows a private individual's home desk and the Commons title names them. Recommended: replace with the owner's own desk photo before publishing (TASKS P1-08). Small product logos are visible in the other samples.
- **empty-room**: SDXL's Open RAIL++-M licence carries use restrictions that follow the model; labelled empty-room estimates were judged to be outside them, but this is not legal advice. The `office` photo shows printed crate labels and a wall sign; the `bedroom` CC0 status rests on the Commons record (the Flickr page was not opened).
- **pick-and-place / Isaac Sim**: the owner accepted NVIDIA's terms on 2026-12-29. The agreements were not read in full by the tooling. Published: joint recordings, RTX-rendered camera images of our own scene (Apache-licensed robot + own primitives), simulated time and our own code's timings. Kept internal: Isaac runtime and memory (benchmark clause). The owner should confirm this reading.
- **robot-rl / robot-il**: both publish counts of training steps and "time inside the simulation" (robot-rl: ≈ 819 simulated hours), never wall-clock time, speed or memory. This was judged to describe the experiment, not the performance of NVIDIA software; the owner should confirm that reading of the benchmark clause.
- **image-to-3d, added 2026-12-29**: `candelabrum` (Candelabrum with Parrot, c. 1740, Meissen; CMA 1938.305.1) and `microscope` (c. 1745–65, France; CMA 1974.15) — both CC0 per the museum's Open Access API; 18th-century objects, no logo, person or character. Four other CMA CC0 candidates were generated for comparison and not published.
- **anomaly-inspect**: the VisA bytes came from a third-party Hugging Face copy, not the publisher's S3 bucket (not contacted, rule 2). The licence file and split file match the publisher's; image bytes were not compared. The circuit-board photos show part markings (FC-75 / HW-168, chip numbers) — incidental.
- **room-3d**: `room` — a recognisable person in the recording was removed (frames dropped, their spot cut out of the model; details in `docs/demos/room-3d.md`); still visible: a laptop maker's logo, book covers, posters, a game controller, a plush bear. `desk` shows two soft-drink cans with a well-known red logo; `office` shows a supermarket-branded bag, a catalogue cover, a university banner, book covers and a plush bear in a striped shirt. These cannot practically be blurred in a 3D model — own captures would remove the question. A much better licence-clean room dataset (Meta Eyeful Tower, MIT) is hosted only on a public AWS S3 bucket; it was not downloaded because rule 2 forbids AWS — owner's call.
- **cad-agent, added 2026-12-30**: built with SolidCraft 0.77.0 (code MIT OR Apache-2.0; `LICENSE-BRAND`, `NOTICE`, `DISCLAIMER.md` read in full). The Brand Licence allows using "the name to refer to SolidCraft" (2c) and requires written permission for "Using the SolidCraft name, logo or app icon to name, promote or endorse anything else" (3d) and for using its interface icon artwork elsewhere (3a). The site therefore names it only in a plain-text credit with a not-affiliated / not-endorsed sentence; no logo, icon or UI screenshot; the demo is not named after it. Nothing of SolidCraft is redistributed. Its disclaimer (geometry can be wrong; a qualified person must check before relying on it) is reflected in the limitations. The part designs are our own (CC0 1.0), no brand shapes. Offline-only: cadquery-ocp (Apache-2.0; OpenCascade LGPL-2.1 with exception) was used once for a cross-check, not shipped and not a dependency. Open points for the owner: the provenance panel names the AI model that wrote the commands; CC0 vs CC BY for the downloadable CAD files.
- **motion-coach, reworked 2026-12-31**: the sample clips are now excerpts of U.S. Army instructional videos on Wikimedia Commons (`PD-USGov-Military-Army`: work of the U.S. federal government, public domain in the United States). The public-domain status rests on the Commons template (YouTube source, volunteer upload). Faces are blurred in every frame, the service wordmark on the clothing is painted out (an alteration, disclosed on the page and in the manifests), and the manifests carry the DoD non-endorsement note. Offline models ViTPose+ Huge and RT-DETR R50vd are Apache-2.0; only their output (keypoints) is published. Open point for the owner: whether military training footage is acceptable sample material at all — own footage would remove the question.
- **On-device runtime and product-studio own-photo mode, added 2026-12-31**: onnxruntime-web 1.31.1 is MIT (npm metadata + microsoft/onnxruntime LICENSE at tag v1.31.1); its wasm is served from our own origin, licence texts in `frontend/public/ondevice/ort/`; no telemetry URL found in the bundle and e2e sees no cross-origin request. U²-Netp weights are Apache-2.0 (model card + xuebinqin/U-2-Net LICENSE) and are redistributed with licence and notice. Not separately verified: the terms of DUTS-TR, the dataset the upstream README says the model was trained on.
- **paper-to-excel own-photo mode, added 2026-12-31**: PP-OCRv5 mobile det/rec ONNX weights and the character dictionary are Apache-2.0 (model cards `license: apache-2.0`; PaddleOCR LICENSE "Copyright (c) 2016 PaddlePaddle Authors"); redistributed with LICENSE.txt + NOTICE.txt. `japanize_map.json` (1,593 entries) is derived from OpenCC 1.4.2 dictionaries (Apache-2.0: README, LICENSE, PyPI metadata), attribution in NOTICE.txt. Not found on the model cards: what data the models were trained on. Visitor photos are processed in the browser and never stored or uploaded.
- **anomaly-inspect own-photos mode, added 2026-12-31**: `facebook/dinov2-small` is Apache-2.0 (model card `license: apache-2.0`; facebookresearch/dinov2 README: "DINOv2 code and model weights are released under the Apache License 2.0."). We redistribute our own ONNX conversion, int8-quantised, with the upstream LICENSE and a NOTICE stating the changes. The XRay-DINO and Cell-DINO weights in the same upstream repo are non-commercial and are not used.
- **Repository code licence**: not chosen yet.
- **Third-party npm/PyPI packages**: permissive licences expected (MIT/Apache/BSD); a
  full dependency licence report has not been generated yet (TASKS).

## Process

1. Before using a model: read the licence of the *weights* (not just the code repo);
   record name, revision, URL, licence, commercial-use and redistribution terms in
   `MODEL_REGISTRY.md`.
2. Before using data: record source URL, author, licence in `DATA_REGISTRY.md` and in the
   sample's manifest (`source`).
3. Unknown or unverifiable → do not publish; find an alternative and keep working.
