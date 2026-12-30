# Design system

Direction: minimal, near-black, generous spacing, typography first, the demo imagery is
the hero. No decorative gradients, no emoji, no template look.

## Tokens (`frontend/src/styles/index.css`, Tailwind v4 `@theme`)

| Token | Value | Use |
|---|---|---|
| `ink` | `#08090b` | page background |
| `surface` / `raised` | `#0f1114` / `#16191d` | cards / controls |
| `line` / `line-strong` | `#23272d` / `#343a42` | borders |
| `text` / `muted` / `faint` | `#f4f4f2` / `#9aa1ab` / `#6b727c` | text hierarchy |
| `accent` / `accent-soft` | `#22d3ee` / `#7dd3fc` | selection, links, highlights |
| `positive` / `warn` / `danger` | `#4ade80` / `#fbbf24` / `#f87171` | status only |

Use the Tailwind classes generated from these (`bg-surface`, `text-muted`,
`border-line`…). Do not introduce new hex colours in components; canvas drawing may use
the accent/white/danger values directly.

Type: system sans stack (Inter if installed, Hiragino/Noto for Japanese), mono for
numbers and eyebrows. No web-font download. Radius: 14 px cards, 10 px controls.

## Component classes

`.page` (centred container with safe-area padding) · `.card` · `.btn`, `.btn-primary`
(min-height 44 px) · `.eyebrow` · `.stage` (dark frame for demo imagery).

## Shared components (`frontend/src/components`)

| Component | Purpose |
|---|---|
| `DemoLayout` (+ `HowItWorks`, `BusinessUseCases`) | fixed page order for every demo |
| `DemoCard`, `InferenceModeBadge`, `TechnologyBadge` | Playground grid, honest mode labels |
| `SampleSelector` | thumbnail radio group, horizontally scrollable |
| `ImageStage` | image-space stage: pinch zoom, pan, tap → image pixels |
| `BeforeAfterSlider` | wipe comparison driven by a range input |
| `ParameterSlider`, `Segmented`, `ResetButton`, `FullscreenButton`, `DownloadButton`, `Stat` | controls |
| `LoadingState`, `ErrorState`, `ErrorBoundary` | async and failure states |
| `ContactSection` | lead CTA; shows no channel unless configured |
| `HeroWeave`, `Logo` | brand |

Hook: `useDemoText(id)` → translator scoped to `demos.<id>.ui.*`.

## Interaction rules

- Design at 390 px first; tap targets ≥ 44 px; nothing hover-only.
- One-finger vertical drag on a stage scrolls the page unless zoomed.
- Respect `prefers-reduced-motion` (global CSS; the `HeroWeave` rings stay still).
- Technical detail is collapsible; limitations are open by default.

## Logo

A ring bound where its ends meet. Source:
`frontend/src/assets/logo-mark.png` (transparent; drawn as a CSS mask so it takes the text
colour) — `components/Logo.tsx`. Icons: `frontend/public/favicon.svg`, `favicon.ico`,
`apple-touch-icon.png` (the mark on a warm-white tile); link preview: `frontend/public/og.png`.
The hero figure (`HeroWeave`) shows thin displaced rings settling into the mark; it is
decorative and carries no caption.
