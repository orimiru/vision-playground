# Model registry

Every model used to produce published assets or shipped to the browser. Revisions are
pinned in each pipeline's `MODELS` list and copied into every manifest. Weights are
downloaded to `models/` (git-ignored) and are **not redistributed** unless the row says so.

| Demo | Model | Role | Source / revision | Paper | Licence | Commercial use | Weights redistributed? | VRAM (peak) | Time / sample | Published assets |
|---|---|---|---|---|---|---|---|---|---|---|
| count-anything | SAM 2.1 Hiera-L | object proposals | [facebook/sam2.1-hiera-large](https://huggingface.co/facebook/sam2.1-hiera-large) @ `665f8e2a` | [arXiv:2408.00714](https://arxiv.org/abs/2408.00714) | Apache-2.0 | yes | no (outputs only) | ≈ 3.8 GB (both models, sequential) | 4–8 s | 0.68 MB / 3 samples |
| count-anything | DINOv2 ViT-B/14 | region features | [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base) @ `f9e44c81` | [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) | Apache-2.0 | yes | no (outputs only) | 〃 | 〃 | 〃 |
| motion-coach | MediaPipe Pose Landmarker lite (BlazePose GHUM 3D), float16/1 — the full variant was removed 2026-12-31 | on-device pose estimation | `storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{lite,full}/float16/1/` — sha256 `59929e1d…` (lite), `5134a3aa…` (full) | [model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf) | Apache-2.0 | yes | **yes** — self-hosted in `public/demos/motion-coach/models/` | n/a (visitor's device) | 6–12 fps in headless Chromium (not a phone measurement) | 30.4 MB incl. wasm runtime |
| motion-coach | `@mediapipe/tasks-vision` 1.5.0 wasm runtime | runs the model in the browser | npm | — | Apache-2.0 | yes | **yes** — copied unmodified with `LICENSE.txt` | n/a | — | 〃 |
| motion-coach | ViTPose+ Huge | 2-D body keypoints for the sample clips, offline | `usyd-community/vitpose-plus-huge` @ `9f36d7ae` | arXiv:2212.04246 | Apache-2.0 (model card + upstream LICENSE, read 2026-12-31) | yes | no (outputs only) | 1.9 GB | 17–48 s incl. load | 3 clips, 1.8 MB |
| motion-coach | RT-DETR R50vd (COCO + Objects365) | person box for the keypoint model, offline | `PekingU/rtdetr_r50vd_coco_o365` @ `457857ce` | arXiv:2304.08069 | Apache-2.0 (HF metadata + upstream LICENSE, read 2026-12-31) | yes | no | 〃 | 〃 | 〃 |
| paper-to-excel | PP-OCRv5_server_det | text detection | [PaddlePaddle/PP-OCRv5_server_det](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det) @ `ca867c89` | PaddleOCR 3.0 report | Apache-2.0 | yes | no (outputs only) | 0 (CPU) | 23–38 s / sample on CPU | 0.52 MB / 3 samples |
| paper-to-excel | PP-OCRv5_server_rec | text recognition | [PaddlePaddle/PP-OCRv5_server_rec](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec) @ `b26c3587` | 〃 | Apache-2.0 | yes | no | 〃 | 〃 | 〃 |
| paper-to-excel | PP-DocLayout_plus-L | table region | [PaddlePaddle/PP-DocLayout_plus-L](https://huggingface.co/PaddlePaddle/PP-DocLayout_plus-L) @ `aa52b852` | 〃 | Apache-2.0 | yes | no | 〃 | 〃 | 〃 |
| paper-to-excel | PP-OCRv5 mobile det + rec (ONNX, 4.8 + 16.5 MB) + character dictionary | on-device "your own photo" text detection and recognition, in the visitor's browser | `PaddlePaddle/PP-OCRv5_mobile_det_onnx` @ `e6f4fa85`, `PaddlePaddle/PP-OCRv5_mobile_rec_onnx` @ `ed152b8b` (sha256 `a4319856…`, `da72dc72…`) | — | Apache-2.0 (model cards + PaddleOCR LICENSE, read 2026-12-31) | yes | **yes** — shipped with LICENSE.txt + NOTICE.txt | n/a (browser) | 5–6.5 s per page in a desktop browser; phone not measured | 21.5 MB |
| change-detection | DINOv2 ViT-B/14 (fp16) | feature-difference map | facebook/dinov2-base @ `f9e44c81` | arXiv:2304.07193 | Apache-2.0 | yes | no (maps only) | ≈ 0.5 GB | 2–4 s | 1.07 MB / 4 samples |
| change-detection | OpenCV SIFT + USAC_MAGSAC | registration (classical) | opencv-python-headless 5.1 | — | Apache-2.0 | yes | n/a | 0 | 〃 | 〃 |
| image-to-3d | TRELLIS-image-large | image → 3D (structured latents) | [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) @ `25e0d31f`; code microsoft/TRELLIS @ `193e0502` | [arXiv:2412.01506](https://arxiv.org/abs/2412.01506) | MIT | yes | no (GLB outputs only) | 8.7–10.8 GB device peak (child process) | 48–71 s | 5.5 MB / 4 samples |
| image-to-3d | DINOv2 ViT-L/14 with registers | image conditioning | facebook/dinov2-with-registers-large @ `e4c89a4e` | arXiv:2309.16588 | Apache-2.0 | yes | no | 〃 | 〃 | 〃 |
| image-to-3d | BiRefNet | background removal | ZhengPeng7/BiRefNet @ `ee8863f3` | arXiv:2401.03407 | MIT (training-data terms not audited) | yes | no | 〃 | 〃 | 〃 |
| video-manual | Qwen3.5-9B (LM 8-bit, vision BF16, reasoning off; child process) | watches frames, groups them into steps, writes the manual (en + ja) | `Qwen/Qwen3.5-9B` @ `c2022362` | — | Apache-2.0 (model card + LICENSE, read 2026-12-31) | yes | no (outputs only) | 13.3 GB allocated / 13.6 GB reserved | 180–263 s generation per sample | 2 clips, 4.6 MB |
| video-manual | DINOv2 ViT-B/14 (fp16) | frame features for step segmentation | facebook/dinov2-base @ `f9e44c81` | arXiv:2304.07193 | Apache-2.0 | yes | no | 0.36 GB | < 2 s | 〃 |
| product-studio | BiRefNet_HR (2048 px, fp16) | product matte | [ZhengPeng7/BiRefNet_HR](https://huggingface.co/ZhengPeng7/BiRefNet_HR) @ `076862d2` | arXiv:2401.03407 | MIT | yes | no (mattes only) | 5.1 GB (child process) | 6–7 s | 0.6 MB / 4 samples |
| product-studio | U²-Netp (ONNX, 4.6 MB) | on-device "your own photo" cut-out, in the visitor's browser (onnxruntime-web 1.31.1, WebAssembly, 1 thread) | `BritishWerewolf/U-2-Netp` @ `7112208d`, `onnx/model.onnx` (= rembg `u2netp.onnx`), sha256 `309c8469…`; original xuebinqin/U-2-Net | arXiv:2005.09007 | Apache-2.0 (model card + upstream LICENSE, read 2026-12-31) | yes | **yes** — shipped with LICENSE.txt + NOTICE.txt | n/a (browser) | ≈ 1 s in a headless desktop browser; phone not measured | 4.6 MB |
| find-anything | SAM 2.1 Hiera-L (fp32) | region proposals | facebook/sam2.1-hiera-large @ `665f8e2a` | arXiv:2408.00714 | Apache-2.0 | yes | no | 3.8 GB (both, sequential) | 7–10 s | 1.65 MB / 4 samples |
| find-anything | SigLIP 2 So400m/16-384 (fp16) | image + text embeddings (ja/en) | [google/siglip2-so400m-patch16-384](https://huggingface.co/google/siglip2-so400m-patch16-384) @ `dd658faa` | [arXiv:2502.14786](https://arxiv.org/abs/2502.14786) | Apache-2.0 | yes | no (embeddings only) | 〃 | 〃 | 〃 |
| empty-room | Grounding DINO base | furniture detection from text prompts | [IDEA-Research/grounding-dino-base](https://huggingface.co/IDEA-Research/grounding-dino-base) @ `12bdfa31` | [arXiv:2303.05499](https://arxiv.org/abs/2303.05499) | Apache-2.0 | yes | no (outputs only) | 3.3 GB (runner: detector + SAM) | 82–254 s (8–28 SDXL jobs) | 1.19 MB / 3 samples |
| empty-room | SAM 2.1 Hiera-L | box → mask | facebook/sam2.1-hiera-large @ `665f8e2a` | arXiv:2408.00714 | Apache-2.0 | yes | no | 〃 | 〃 | 〃 |
| empty-room | LaMa big-lama (TorchScript export) | inpainting of small regions; cleanup of invented objects | [advimman/lama](https://github.com/advimman/lama); file from the Sanster/models release `add_big_lama`, sha256 `344c77bb…` checked on load | [arXiv:2109.07161](https://arxiv.org/abs/2109.07161) | Apache-2.0 | yes | no | 〃 | 〃 | 〃 |
| empty-room | SDXL 1.0 inpainting 0.1 (child process, diffusers 0.43.0) | inpainting of large regions | [diffusers/stable-diffusion-xl-1.0-inpainting-0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) @ `115134f3` | [arXiv:2307.01952](https://arxiv.org/abs/2307.01952) | CreativeML Open RAIL++-M | yes, within the licence's use restrictions (Attachment A) | no | 9.3 GB allocated / 10.5 GB reserved (worker) | ≈ 5.6 s per job | 〃 |
| pick-and-place | none — NVIDIA Isaac Sim 6.2.0.0 (PhysX on CPU + RTX renderer) | simulator, not a learned model | pip `isaacsim[all,extscache]==6.2.0.0`, pypi.nvidia.com | — | NVIDIA Software License Agreement + Product Specific Terms for NVIDIA AI Products (accepted by the owner 2026-12-29) | yes (per the Omniverse licensing page) | no (software not redistributed; no NVIDIA asset used) | not published (licence: no performance data about the software) | not published | 7.3 MB / 3 scenes |
| robot-rl | Lift-cube policy, MLP 35→256→128→64→8 (50,896 params), trained here with PPO | learned control policy (observations → joint targets) | own training, seed 1; rsl_rl 6.1.0 (`rsl-rl-lib`) | PPO [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) | weights: own (not published); rsl_rl BSD-3-Clause | yes | no (recordings only) | not published | not published | 1.9 MB / 1 sample |
| robot-rl | none — NVIDIA Isaac Sim 6.2.0.0 (PhysX on the GPU, 4096 environments, no rendering) | simulator | as pick-and-place | — | NVIDIA Software License Agreement + product terms (accepted by the owner 2026-12-29) | yes | no | not published | not published | 〃 |
| robot-il | Visuomotor behaviour-cloning policy (residual CNN + spatial soft-argmax + MLP, action chunks of 12), 2.0 M params | learned policy: camera image + hand state → hand targets | own code `pipelines/robot-il/policy.py`, trained locally 2026-12-29 from scratch (no pretrained weights) | ideas: [ACT](https://arxiv.org/abs/2304.13705), [DART](https://arxiv.org/abs/1703.09327) | own work (CC0) | yes | no (weights kept local) | not published | not published | 2.37 MB / 1 sample |
| robot-il | none — NVIDIA Isaac Sim 6.2.0.0 (PhysX on CPU + RTX camera) | simulator | as pick-and-place | — | NVIDIA Software License Agreement + product terms (accepted by the owner 2026-12-29) | yes | no | not published | not published | 〃 |
| anomaly-inspect | DINOv2 ViT-B/14 (fp16, frozen) | patch features for a good-only memory bank | facebook/dinov2-base @ `f9e44c81` | arXiv:2304.07193 (method: PatchCore arXiv:2106.08265, AnomalyDINO arXiv:2405.14529 — own implementation) | Apache-2.0 | yes | no (scores and uint8 distance maps only) | 2.9–5.0 GB | 21–60 s / category | 3.56 MB / 4 samples |
| room-3d | gsplat 1.5.3 (3D Gaussian splatting, MCMC densification) — per-scene optimisation, no pretrained weights | fits 3D Gaussians to photos + measured depth | [nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat), PyPI `gsplat==1.5.3` | [arXiv:2409.06765](https://arxiv.org/abs/2409.06765) (gsplat), [arXiv:2308.04079](https://arxiv.org/abs/2308.04079) (3DGS) | Apache-2.0 | yes | n/a (no weights; library not shipped) | 2.1 GB reserved (worker) | 211–244 s | 5.5 MB / 2 samples |
| load-rate | SAM 2.1 Hiera-L (fp32) | regions of the colour image → pickable cartons (sizes and fill rate are geometry) | facebook/sam2.1-hiera-large @ `665f8e2a` | arXiv:2408.00714 | Apache-2.0 | yes | no (outputs only) | 3.8 GB | 3.6–7.6 s | 0.85 MB / 4 samples |
| cad-agent | Claude (in Claude Code) | wrote the CAD command lists from written requests, at development time only; not called by any script | commercial AI service; model `claude-fable-5-2` | — | service terms (output = the command lists in `pipelines/cad-agent/parts/`) | n/a (not redistributed, not run) | no | 0 (no GPU) | — | 5.5 MB / 4 parts |
| cad-agent | SolidCraft 0.77.0 (CAD kernel, not an ML model) | executes the commands, rebuilds variants, measures, exports STEP/3MF/STL | [tangency-labs/solidcraft](https://github.com/tangency-labs/solidcraft) v0.77.0, `solidcraft-cli-0.77.0-linux-x86_64.tar.gz` sha256 `a08192e8…a4c0f8` | — | MIT OR Apache-2.0 (name/logo/icons: SolidCraft Brand Licence, not used) | yes | no (binary stays in `.tools/`) | 0 (CPU) | 12–43 s per part | 〃 |
| measure-anything | — (no learned model; OpenCV ArUco, calibration, homography) | classical geometry | opencv-python-headless 5.1 | — | Apache-2.0 | yes | n/a | 0 (CPU) | seconds | 2.2 MB / 4 samples |

Download: automatic on first `make infer` via `transformers` (`HF_HOME=models/huggingface`).

Paper to Excel runs in its own uv environment (`pipelines/paper-to-excel/`, paddlepaddle 3.3.1 CPU, paddleocr 3.8.0); weights in `models/paddlex/pinned/`.

Rows for the remaining demos are added when their pipelines land — see `docs/demos/<id>.md`.

## Rejected / to avoid

| Model | Reason |
|---|---|
| DINOv3 | custom licence with use restrictions and gated access — DINOv2 (Apache-2.0) used instead |
| SuperPoint (original Magic Leap weights) | non-commercial licence |
| EfficientLoFTR | upstream repo now carries a registration-required licence despite the HF card saying Apache-2.0 |
| LightGlue + DISK/ALIKED | licences fine, but the HF checkpoint needs kornia + an older transformers — would need its own environment; not evaluated |
| nvdiffrast / kaolin / diffoctreerast (TRELLIS's renderers) | NVIDIA non-commercial source licences — not installed; texture is baked from the predicted Gaussians' colours instead |
| Hunyuan3D-2 family | community licence excludes EU/UK/South Korea, including outputs |
| Stable Fast 3D / SPAR3D | Stability Community licence (registration, revenue cap) |
| InstantMesh | depends on Zero123++ weights (CC BY-NC) and nvdiffrast |
| TRELLIS.2-4B | MIT but needs ≥ 24 GB VRAM |
| BRIA RMBG | non-commercial |
| Qwen3-VL-4B (BF16) | tried for video-manual: broken katakana and repeated titles — 8B in 4-bit used instead |
| ViTMatte (composition-1k) | compared for product-studio: no visible gain, 9 GB+, and trained on a restrictively licensed dataset — not used |
| SigLIP 2 giant-opt, mSigLIP base | evaluated for find-anything: no better for Japanese than So400m |
| PP-StructureV3 table recognition | evaluated for paper-to-excel; wrong colspans on totals rows — ruled-line grid used instead (licence was fine) |
