# 0001 — Fully static site on GitHub Pages

- **Status:** accepted (2026-12-28)
- **Context:** The site must stay online at zero cost with the developer's PC off, and be shown on phones at events. Only one personal GPU exists; no cloud or inference API may be used.
- **Options:** (a) static site, results precomputed; (b) home PC as an inference server behind a tunnel; (c) hosted GPU/API.
- **Decision:** (a). React SPA built by Vite, served from GitHub Pages. Deep links are handled by shipping `404.html` as a copy of `index.html` and `BrowserRouter` with `basename = BASE_URL`.
- **Why:** (b) fails whenever the PC is off and exposes a home network; (c) is forbidden and costs money. Static files are also the fastest thing on a phone.
- **Trade-offs:** visitors cannot run heavy models on their own images; deep links answer with HTTP 404 status before the SPA takes over (fine for people, weak for search engines); GitHub Pages limits (≈1 GB site, 100 GB/month soft bandwidth) cap asset size.
- **Revisit when:** the project becomes a commercial service (GitHub Pages is not meant for running a business/SaaS — move to a proper static host; nothing in the build depends on Pages), or SEO for demo pages matters (then prerender routes).
