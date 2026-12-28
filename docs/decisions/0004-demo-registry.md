# 0004 — Folder-based demo registry

- **Status:** accepted (2026-12-28)
- **Context:** Ten demos now, more later, built by different agents in parallel. Adding one must not edit shared files.
- **Options:** (a) a central list importing each demo; (b) `import.meta.glob` discovery by folder convention; (c) runtime JSON registry.
- **Decision:** (b). `src/demos/<id>/metadata.ts` (eager), `Demo.tsx` (lazy chunk), `locales/*.json` (eager, merged under `demos.<id>`). The folder name is the id and is checked against the metadata.
- **Why:** zero merge conflicts between parallel demo work; per-demo code splitting for free; type-checked metadata.
- **Trade-offs:** demo locale strings for all demos are in the main bundle (a few KB each) so cards can show titles; conventions are implicit — documented in `ADDING_A_DEMO.md` and scaffolded by `make new-demo`.
- **Revisit when:** locale text grows enough to hurt first load (then split card strings from page strings).
