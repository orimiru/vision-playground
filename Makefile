# Orimiru task runner. `make help` lists targets. Node lives in .tools/ (project-local),
# Python in .venv/ (uv) — nothing is installed globally.
SHELL := /bin/bash
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
export PATH := $(ROOT)/.tools/node/bin:$(PATH)
PY := uv run --no-sync python -m orimiru_common.cli
FE := npm --prefix frontend
# GitHub Pages project sites are served from /<repo>/ ; override for a custom domain.
PAGES_BASE ?= /vision-playground/

.DEFAULT_GOAL := help
.PHONY: help setup doctor dev build build-pages preview test test-py test-fe e2e lint typecheck check status gpu-status assets-check report infer infer-all export test-demo new-demo

help: ## list targets
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

setup: ## install project-local Node, npm deps, Python env, Playwright browsers
	bash scripts/setup-node.sh
	$(FE) ci
	uv sync
	cd frontend && npx playwright install chromium webkit
	bash scripts/setup-webkit-libs.sh

doctor: ## check toolchain, GPU and forbidden-environment hygiene
	bash scripts/doctor.sh

dev: ## start the frontend dev server (http://127.0.0.1:5173)
	$(FE) run dev

build: ## production build (base "/")
	$(FE) run build

build-pages: ## production build for GitHub Pages subpath
	ORIMIRU_BASE=$(PAGES_BASE) $(FE) run build

preview: ## serve the production build (http://127.0.0.1:4173)
	$(FE) run preview

test: test-py test-fe ## unit tests (Python + frontend)

test-py:
	uv run --no-sync pytest -q

test-fe:
	$(FE) run test

e2e: ## Playwright e2e (Chromium + WebKit, desktop + mobile). ARGS="--project=mobile-webkit -g name"
	cd frontend && PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1 npx playwright test $(ARGS)

lint: ## ruff + oxlint
	uv run --no-sync ruff check pipelines tests scripts
	$(FE) run lint

typecheck: ## TypeScript strict typecheck
	$(FE) run typecheck

check: lint typecheck test assets-check build ## everything CI runs

status: ## what exists on disk per demo
	@$(PY) status

gpu-status: ## GPU lock holder and VRAM
	@$(PY) gpu-status

assets-check: ## validate manifests, files and size budgets
	@$(PY) assets-check

report: ## inference time / peak VRAM per sample from the job log
	@$(PY) report

infer: ## run one demo's pipeline: make infer DEMO=count-anything [SAMPLE=id] [FORCE=1]
	@test -n "$(DEMO)" || (echo "usage: make infer DEMO=<demo-id> [SAMPLE=<id>] [FORCE=1]"; exit 2)
	$(PY) infer --demo $(DEMO) $(if $(SAMPLE),--sample $(SAMPLE)) $(if $(FORCE),--force)

infer-all: ## run every pipeline; cached samples are skipped (FORCE=1 to regenerate)
	$(PY) infer $(if $(FORCE),--force)

export: infer ## alias: export happens at the end of infer (cached inference is reused)

test-demo: ## tests for one demo: make test-demo DEMO=count-anything
	@test -n "$(DEMO)" || (echo "usage: make test-demo DEMO=<demo-id>"; exit 2)
	cd frontend && npx vitest run src/demos/$(DEMO)
	@if ls tests/test_$(subst -,_,$(DEMO))*.py >/dev/null 2>&1; then uv run --no-sync pytest -q tests/test_$(subst -,_,$(DEMO))*.py; fi

new-demo: ## scaffold a demo: make new-demo NAME=my-demo
	@test -n "$(NAME)" || (echo "usage: make new-demo NAME=<demo-id>"; exit 2)
	uv run --no-sync python scripts/new_demo.py $(NAME)
