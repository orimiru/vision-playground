from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PIPELINES_DIR = REPO_ROOT / "pipelines"
PUBLIC_DEMOS_DIR = REPO_ROOT / "frontend" / "public" / "demos"
SCHEMAS_DIR = REPO_ROOT / "schemas"
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_INTERMEDIATE = REPO_ROOT / "data" / "intermediate"
MODELS_DIR = REPO_ROOT / "models"
LOGS_DIR = REPO_ROOT / "logs"


def state_dir() -> Path:
    """Machine-wide state (GPU lock). One GPU per machine, so not per checkout."""
    base = os.environ.get("ORIMIRU_STATE_DIR") or os.path.join(
        os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "orimiru"
    )
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def use_local_model_cache() -> None:
    """Keep model weights inside the repo's ignored models/ directory, not the global HF cache."""
    MODELS_DIR.mkdir(exist_ok=True)
    os.environ.setdefault("HF_HOME", str(MODELS_DIR / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
