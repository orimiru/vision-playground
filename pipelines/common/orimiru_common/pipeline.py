"""The contract every pipelines/<demo-id>/pipeline.py implements, and the runner around it.

A pipeline module exposes:

    VERSION: str                  bump when output format/semantics change
    NEEDS_GPU: bool
    NEED_FREE_MB: int             (optional) VRAM required before starting
    MODELS: list[dict]            name, role, revision, license, url (may be empty)
    SAMPLE_ORDER: list[str]       (optional) display order
    def list_samples() -> list[Sample]
    def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result

The runner owns GPU locking, caching, timing, VRAM measurement, the manifest and the
job log, so pipelines only do preprocessing → inference → postprocessing → export.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

from . import cache, gpu
from .export import SCHEMA_VERSION, AssetWriter, update_samples_index, write_manifest
from .paths import LOGS_DIR, PIPELINES_DIR, PUBLIC_DEMOS_DIR, use_local_model_cache


@dataclass
class Sample:
    id: str
    title: dict[str, str]  # {"ja": ..., "en": ...}
    source: dict  # origin, description, license, url?, author?, licenseUrl?
    inputs: list[Path] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    asset_license: str = "CC BY 4.0"


@dataclass
class Result:
    data_kind: str  # model-output | classical-cv | manual-annotation | ground-truth | sensor-measurement | source-media | placeholder
    inference_mode: str = "precomputed"
    data: dict | None = None
    image_size: tuple[int, int] | None = None  # (width, height)
    notes: dict[str, str] = field(default_factory=dict)
    license_notes: str | None = None
    # For pipelines whose model runs in a child process (own uv env): report what the child measured.
    peak_vram_mb: float | None = None


@dataclass
class RunContext:
    device: str
    gpu_name: str | None
    work_dir: Path  # scratch for this sample (data/intermediate/<demo>/<sample>)


def load_pipeline(demo_id: str) -> ModuleType:
    path = PIPELINES_DIR / demo_id / "pipeline.py"
    if not path.is_file():
        raise FileNotFoundError(f"no pipeline at {path}")
    # Pipelines import sibling modules by bare name (adapter, postprocess, ...). Forget the
    # previous pipeline's siblings first so generic names never collide within one process.
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if f and Path(f).is_relative_to(PIPELINES_DIR) and "orimiru_common" not in Path(f).parts:
            del sys.modules[name]
    sys.path[:] = [p for p in sys.path if not (p and Path(p).parent == PIPELINES_DIR)]
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f"orimiru_pipeline_{demo_id.replace('-', '_')}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def available_demos() -> list[str]:
    return sorted(p.parent.name for p in PIPELINES_DIR.glob("*/pipeline.py"))


def _log(demo_id: str, record: dict) -> None:
    LOGS_DIR.mkdir(exist_ok=True)
    with open(LOGS_DIR / f"inference-{demo_id}.jsonl", "a") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _run_one(demo_id: str, mod: ModuleType, sample: Sample, key: str, ctx: RunContext) -> dict:
    final_dir = PUBLIC_DEMOS_DIR / demo_id / sample.id
    tmp_dir = final_dir.with_name(f".{sample.id}.tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    out = AssetWriter(tmp_dir)
    gpu.reset_peak_vram()
    t0 = time.perf_counter()
    result: Result = mod.run(sample, out, ctx)
    duration = round(time.perf_counter() - t0, 2)
    peak = result.peak_vram_mb if result.peak_vram_mb is not None else (gpu.peak_vram_mb() if mod.NEEDS_GPU else None)

    conventions: dict = {"imageOrigin": "top-left"}
    if result.image_size:
        conventions["imageWidth"], conventions["imageHeight"] = result.image_size
    if result.notes:
        conventions["notes"] = result.notes
    generation = {
        "pipeline": demo_id,
        "pipelineVersion": mod.VERSION,
        "generatedAt": datetime.now(UTC).isoformat(timespec="seconds"),
        "configHash": key[:16],
        "dataKind": result.data_kind,
        "device": ctx.device,  # "cuda" / "cpu" — the hardware model is deliberately not published
        "durationSec": duration,
    }
    if peak is not None:
        generation["peakVramMb"] = peak
    manifest = {
        "schemaVersion": SCHEMA_VERSION,
        "demoId": demo_id,
        "sampleId": sample.id,
        "title": sample.title,
        "inferenceMode": result.inference_mode,
        "source": sample.source,
        "models": mod.MODELS,
        "generation": generation,
        "conventions": conventions,
        "assets": out.finalize(),
        "license": {
            "assets": sample.asset_license,
            **({"notes": result.license_notes} if result.license_notes else {}),
        },
    }
    if result.data is not None:
        manifest["data"] = result.data
    write_manifest(tmp_dir, manifest)
    cache.mark(tmp_dir, key)
    # Swap in only after everything validated, so a failed run never leaves half a sample.
    shutil.rmtree(final_dir, ignore_errors=True)
    tmp_dir.rename(final_dir)
    return {
        "durationSec": duration,
        "peakVramMb": peak,
        "outputs": sorted(a["path"] for a in manifest["assets"].values()),
    }


def run_demo(demo_id: str, *, sample_id: str | None = None, force: bool = False) -> list[dict]:
    """Run (or skip, when cached) every sample of a demo. Returns one record per sample."""
    use_local_model_cache()
    mod = load_pipeline(demo_id)
    samples = [s for s in mod.list_samples() if sample_id in (None, s.id)]
    if sample_id and not samples:
        raise SystemExit(f"{demo_id}: unknown sample '{sample_id}'")
    code = cache.code_digest(PIPELINES_DIR / demo_id)
    todo, records = [], []
    for s in samples:
        missing = [p for p in s.inputs if not p.is_file()]
        if missing:
            records.append({"sample": s.id, "status": "blocked", "error": f"missing input: {missing[0]}"})
            continue
        key = cache.compute_key(
            pipeline=demo_id, version=mod.VERSION, code=code, inputs=s.inputs, config=s.config, models=mod.MODELS
        )
        if not force and cache.is_fresh(PUBLIC_DEMOS_DIR / demo_id / s.id, key):
            records.append({"sample": s.id, "status": "cached"})
        else:
            todo.append((s, key))

    def execute(ctx_gpu: gpu.GpuInfo | None) -> None:
        for s, key in todo:
            work = PIPELINES_DIR.parent / "data" / "intermediate" / demo_id / s.id
            work.mkdir(parents=True, exist_ok=True)
            ctx = RunContext(
                device="cuda" if ctx_gpu else "cpu", gpu_name=ctx_gpu.name if ctx_gpu else None, work_dir=work
            )
            base = {
                "demo": demo_id,
                "sample": s.id,
                "models": mod.MODELS,
                "inputs": [str(p) for p in s.inputs],
                "config": s.config,
                "startedAt": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            print(f"[{demo_id}/{s.id}] running…", flush=True)
            try:
                info = _run_one(demo_id, mod, s, key, ctx)
                rec = {"sample": s.id, "status": "ok", **info}
                _log(demo_id, base | {"ok": True} | info)
            except Exception as e:  # one bad sample must not stop the rest
                traceback.print_exc()
                rec = {"sample": s.id, "status": "failed", "error": f"{type(e).__name__}: {e}"}
                _log(demo_id, base | {"ok": False, "error": rec["error"]})
            records.append(rec)

    if todo:
        if mod.NEEDS_GPU:
            with gpu.gpu_job(f"infer {demo_id}", need_free_mb=getattr(mod, "NEED_FREE_MB", 4000)) as g:
                execute(g)
        else:
            execute(None)
    if (PUBLIC_DEMOS_DIR / demo_id).is_dir():
        update_samples_index(demo_id, getattr(mod, "SAMPLE_ORDER", [s.id for s in mod.list_samples()]))
    for r in records:
        print(f"[{demo_id}/{r['sample']}] {r['status']}" + (f" — {r['error']}" if r.get("error") else ""))
    return records
