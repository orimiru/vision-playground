# Contributing

This is a personal project, developed mostly with coding agents. The rules for humans
and agents are the same and live in [AGENTS.md](AGENTS.md).

Short version:

1. `make setup && make doctor`
2. Work on one demo folder at a time; shared code changes are separate, small commits.
3. `make check` (and `make e2e` for UI changes) before committing.
4. Conventional commit prefixes: `feat:`, `fix:`, `test:`, `docs:`, `chore:`.
5. Never commit raw data, model weights, credentials, or assets without a recorded
   licence. Never push or publish without the owner's instruction.

Adding a demo: [docs/ADDING_A_DEMO.md](docs/ADDING_A_DEMO.md).
