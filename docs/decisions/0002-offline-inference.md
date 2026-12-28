# 0002 — Offline inference, interactive replay, honest labelling

- **Status:** accepted (2026-12-28)
- **Context:** Demos must feel live without any server-side model.
- **Options:** (a) pure precomputed media; (b) precompute model outputs (masks, features, depth…) and do the cheap, interactive part in the browser; (c) run everything in-browser with small models.
- **Decision:** (b) by default, (c) only where a small model is genuinely good enough (pose estimation), never (a) alone if interaction is possible.
- **Why:** the expensive step (segmentation, embeddings, OCR, 3D generation) is input-specific but interaction-independent; similarity, thresholds, geometry and rendering are cheap and make the demo feel real.
- **Rule that comes with it:** every demo shows `Precomputed AI Results` / `Interactive Analysis` / `On-device AI` badges with a one-line explanation, and every manifest carries `generation.dataKind` (`model-output`, `classical-cv`, `manual-annotation`, `ground-truth`, `placeholder`). `make assets-check` warns on placeholder data.
- **Trade-offs:** fixed samples only; asset size must be engineered per demo.
- **Revisit when:** WebGPU makes a mid-size model practical on phones for some demo.
