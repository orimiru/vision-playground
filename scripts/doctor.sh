#!/usr/bin/env bash
# Environment report. Read-only: changes nothing, contacts nothing.
cd "$(dirname "$0")/.."
ok()   { printf '  \033[32mok\033[0m    %s\n' "$*"; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$*"; }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; FAILED=1; }
FAILED=0
echo "toolchain"
[[ -x .tools/node/bin/node ]] && ok "node $(.tools/node/bin/node --version) (.tools/)" || bad "node missing — run: make setup"
command -v uv >/dev/null && ok "$(uv --version)" || bad "uv missing — https://docs.astral.sh/uv/"
[[ -d .venv ]] && ok "python env .venv ($(.venv/bin/python --version 2>&1))" || bad ".venv missing — run: make setup"
[[ -d frontend/node_modules ]] && ok "frontend/node_modules" || bad "npm deps missing — run: make setup"
echo "gpu (only the one named in gpu.local may be used)"
ALLOWED="${ORIMIRU_ALLOWED_GPU:-$(cat gpu.local 2>/dev/null || true)}"
if SMI=$(nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader 2>&1); then
  while IFS= read -r line; do
    [[ -n "$ALLOWED" && "$line" == *"$ALLOWED"* ]] && ok "$line" || warn "ignored (not the project GPU): $line"
  done <<<"$SMI"
  [[ -n "$ALLOWED" ]] || bad "the project GPU is not configured (gpu.local, see docs/DEVELOPMENT.md)"
  [[ -z "$ALLOWED" || "$SMI" == *"$ALLOWED"* ]] || bad "the project GPU was not detected"
else
  bad "nvidia-smi: $(head -1 <<<"$SMI") — if 'Driver/library version mismatch': reboot (driver was upgraded without one)"
fi
if [[ -d .venv ]]; then
  .venv/bin/python - <<'PY' 2>/dev/null && ok "torch sees CUDA" || warn "torch cannot use CUDA right now (GPU pipelines are BLOCKED; CPU pipelines still run)"
import sys, torch
sys.exit(0 if torch.cuda.is_available() else 1)
PY
fi
echo "git (local config only; never push without explicit instruction)"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  ok "remote: $(git remote get-url origin 2>/dev/null || echo none)"
  NAME=$(git config --local user.name); EMAIL=$(git config --local user.email)
  [[ -n "$NAME" && -n "$EMAIL" ]] && ok "local identity: $NAME <$EMAIL>" || warn "no repo-local git identity — set with: git config --local user.name/.email (personal, not employer)"
else
  bad "not a git repository"
fi
echo "hygiene"
if git ls-files 2>/dev/null | grep -qE '(^|/)(\.env|.*\.pem|.*\.key)$'; then bad "secret-like files are tracked"; else ok "no secret-like files tracked"; fi
if git grep -nIiE 'amazonaws\.com|sagemaker|\.azure\.com|googleapis\.com/(compute|storage)' -- ':!docs' ':!scripts/doctor.sh' ':!*.md' ':!frontend/package-lock.json' ':!uv.lock' >/dev/null 2>&1; then
  bad "reference to a forbidden cloud endpoint found in tracked code"; else ok "no forbidden cloud endpoints referenced in code"; fi
df -h . | awk 'NR==2{print "  info  disk free: "$4}'
exit $FAILED
