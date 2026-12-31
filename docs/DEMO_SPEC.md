# Demo page specification

Every demo page has the same order, implemented once in `DemoLayout`:

1. Title
2. One-sentence description (understandable in ~3 seconds by a non-engineer)
3. Inference-mode badges with one-line explanations
4. Interactive demo (sample selector on top)
5. How to use
6. How it works (3–4 plain-language steps)
7. Business applications
8. Technical details (collapsed) + data & model provenance from the manifest (collapsed)
9. Limitations (open)
10. Contact call-to-action

The ten demos, their ids and priorities:

| # | id | Title | Priority | Mode |
|---|---|---|---|---|
| 01 | `count-anything` | Count Anything | P1 | precomputed + interactive |
| 02 | `change-detection` | Spot the Difference | P1 | precomputed + interactive |
| 03 | `empty-room` | Empty Room AI | P2 | precomputed + interactive |
| 04 | `video-manual` | Video to Manual | P1 | precomputed + interactive |
| 05 | `measure-anything` | Measure Anything | P1 | precomputed + interactive |
| 06 | `paper-to-excel` | Paper to Excel | P1 | precomputed + interactive |
| 07 | `find-anything` | Find Anything | P2 | precomputed + interactive (+ on-device text encoder if feasible) |
| 08 | `product-studio` | Product Studio | P2 | precomputed + interactive |
| 09 | `motion-coach` | Motion Coach | P1 | precomputed + interactive (+ on-device live camera) |
| 10 | `image-to-3d` | Image to 3D | P2 | precomputed + interactive |
| — | `cad-agent` | AI-built CAD Parts | P2 | precomputed + interactive |

Per-demo design notes, measured numbers and known limits: `docs/demos/<id>.md`.
Definition of Done: the checklist at the end of `ADDING_A_DEMO.md`.
