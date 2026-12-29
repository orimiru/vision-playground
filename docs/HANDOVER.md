# Handover

**Last updated:** 2026-12-29 (end of the first build session)
**Phase:** 6 (integration) — all ten demos are in the tree; pushed to `origin/main` (2026-12-29); Pages is not published.

## State in one paragraph

Ten demos build, pass their unit and e2e tests, and were looked at by the lead session.
Eight are shown as ready, two as beta (`video-manual`: draft-quality text; `motion-coach`:
never run on a real phone). No demo has been tested on a real iPhone. Per-demo detail:
`docs/STATUS.md`; limits and measured quality: `docs/demos/<id>.md`.

## Running right now

Nothing. No background agents, GPU lock free.

## Owner decisions

Settled 2026-12-29: this PC is the owner's personal equipment (a second OS account on it
is used by other people; it cannot read this home directory). A repo-local git identity
is set, and `main` was pushed to `orimiru/vision-playground` on 2026-12-29 at the owner's
instruction, with a repo-only SSH key (`core.sshCommand` in the local git config; the
existing SSH config is untouched). **Each further push, and publishing Pages, still needs
an explicit instruction.** The CI workflow has not been confirmed green yet.

Open:

1. **Reboot — optional for this project.** The running NVIDIA kernel module (580.178.04)
   is older than the installed user-space libraries (580.196.07); system `nvidia-smi`
   fails, and the project works through `.tools/nvidia/580.178.04/` (TROUBLESHOOTING).
   A reboot starts kernel 6.8.0-163, for which the 580.196.07 module is already built
   (`dkms status`), and ends every running session of every account on the machine.
2. Contact details for `frontend/src/config/site.ts`; repository code licence.
3. Sample choices listed under "Open points for the owner" in `docs/LICENSE_AUDIT.md`
   (incidental logos, a private person's desk in find-anything, an identifiable presenter).

## Next concrete steps

1. Real iPhone Safari pass over every demo (TASKS P1-06), motion-coach first.
2. Replace weak or doubtful samples with the owner's own photos (P1-02, P1-08, P1-09, P1-10).
3. Before publishing: `docs/DEPLOYMENT.md` checklist; CI and deploy workflows have never run.

## Commands

```bash
make doctor && make gpu-status
make status && make assets-check && make report
make check
make e2e                      # or: E2E_PORT=41xx make e2e ARGS="<spec>"
SHOTS=1 SHOT_PAGES="./,./playground/<id>" make e2e ARGS="shots --project=mobile-webkit"
```

## Files to be careful with

- `frontend/package.json`, lockfiles, `pyproject.toml`, `uv.lock` — one editor at a time
- `pipelines/common/orimiru_common/*` and `frontend/src/{lib,components,pages}` — shared by all demos
- `.tools/` — local toolchain and workarounds; git-ignored, rebuilt by `make setup` + the two scripts in TROUBLESHOOTING

## Last test results (lead session, 2026-12-29, all demos present)

- `make check`: passed — ruff and oxlint clean, `tsc -b` clean, pytest 220 passed /
  1 skipped, Vitest 356 passed, assets-check ok (49.8 MB published), production build ok
- `make e2e`: 324 passed, 156 skipped (opt-in screenshot tests; Chromium-only camera
  tests on WebKit) — desktop/mobile Chromium and WebKit, Pages-like server with the CSP
- Not run: real Safari / real iPhone; GitHub Actions workflows; GPU-marked pytest in CI
