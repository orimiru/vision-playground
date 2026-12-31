# Deployment (GitHub Pages)

**Live at <https://orimiru.github.io/vision-playground/>** (first deployed 2026-12-29 by
the owner). **Deployment is automatic since 2026-12-31 (owner's decision): a push to `main`
runs CI, and when CI passes the site is published.** A push to `main` is therefore a
publication and still needs the owner's explicit instruction (`AGENTS.md`, rule 8). To
redeploy by hand: Actions → "Deploy to GitHub Pages" → Run workflow.

## How it will work

`.github/workflows/deploy.yml` builds the frontend with the Pages subpath and publishes
`frontend/dist` through the official Pages actions. The build writes one `<route>.html`
per page (`frontend/vite.config.ts`), so deep links such as `/playground/count-anything`
answer 200; `404.html` remains the fallback for unknown paths. It starts when the CI workflow
finishes successfully for a push to `main` (`workflow_run`), or by hand. `.github/workflows/ci.yml` runs lint, typecheck and
unit tests. CI never runs model inference: all AI assets are committed under
`frontend/public/demos/`.

Base path: project sites are served from `/<repo>/`, so the build uses
`ORIMIRU_BASE=/vision-playground/` (`make build-pages`). For a custom domain or a
`<user>.github.io` repo set it to `/`.

## Before the first publish (owner's checklist)

1. Confirm the GitHub account/organisation `orimiru` is the owner's personal one and the
   SSH key used for it is personal.
2. Set a repo-local git identity (personal name + personal or GitHub no-reply e-mail).
3. Fill `frontend/src/config/site.ts` contact fields (or leave empty — the UI hides them).
4. `make check && make e2e` green; `make assets-check` has no `placeholder` warnings.
5. Review `docs/LICENSE_AUDIT.md` — every published asset has a verified licence.
6. Test on a real iPhone (Safari): camera demo, pinch zoom, downloads.
7. `git push -u origin main`; in the repo settings set Pages → Source: GitHub Actions; run
   the Deploy workflow.

## Limits to respect (GitHub docs, checked 2026-12)

- Published site ≤ 1 GB; source repo recommended ≤ 1 GB; files > 100 MB are rejected,
  > 50 MB warn. Soft bandwidth limit 100 GB/month; 10 builds/hour.
- Pages is for project/portfolio sites — not for running an online business, e-commerce
  or SaaS. A portfolio with a contact link is within that; if this becomes a commercial
  service, move hosting (the build output is host-agnostic).
- Pages sites are public even when built from a private repo on paid plans; on the free
  plan Pages requires a public repository.

`make assets-check` prints per-demo and total asset size against these budgets.

## Local preview of the Pages build

```bash
make build-pages && cd frontend && npx vite preview --base /vision-playground/
```
