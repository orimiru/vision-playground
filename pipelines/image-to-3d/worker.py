"""Image to 3D worker. Runs in this folder's own uv environment (see pyproject.toml):

    worker.py generate --image in.jpg --out-dir work/     GPU: matting → TRELLIS → raw mesh
    worker.py mesh     --work-dir work/ --config cfg.json CPU: clean-up → reduction → UV →
                                                          texture → GLB → points → renders

`generate` must only be started by pipeline.py under `make infer` (machine-wide GPU lock);
it inherits CUDA_VISIBLE_DEVICES and LD_LIBRARY_PATH from the runner.

Models (public Hugging Face downloads at the revisions pinned in models.json, cached in
models/huggingface/): BiRefNet (matting), DINOv2-L/14 with registers (image features),
TRELLIS-image-large (sparse-structure flow, structured-latent flow, mesh + Gaussian decoders).
TRELLIS code is imported from an upstream checkout pinned in models.json — only its MIT
parts: none of its renderers, nvdiffrast, diffoctreerast, the Gaussian rasteriser, kaolin,
xformers or flash-attn are installed or imported (see docs/demos/image-to-3d.md).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SPECS = json.loads((HERE / "models.json").read_text())
MODELS = {m["key"]: m for m in SPECS["models"]}
UPSTREAM = SPECS["upstream"]
SRC_DIR = REPO_ROOT / "data" / "intermediate" / "image-to-3d" / "src" / "TRELLIS"

os.environ.setdefault("HF_HOME", str(REPO_ROOT / "models" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ["ATTN_BACKEND"] = "sdpa"  # dense attention: torch's own scaled_dot_product_attention
os.environ["SPARSE_ATTN_BACKEND"] = "flash_attn"  # satisfied by the SDPA shim below
os.environ["SPARSE_BACKEND"] = "spconv"
os.environ.setdefault("SPCONV_ALGO", "native")


# ---------------------------------------------------------------------------- upstream code
def ensure_upstream() -> Path:
    """Shallow-fetch the pinned TRELLIS commit (no submodules) if it is not there yet."""
    if not (SRC_DIR / "trellis").is_dir():
        SRC_DIR.mkdir(parents=True, exist_ok=True)
        for cmd in (
            ["git", "init", "-q"],
            ["git", "remote", "add", "origin", UPSTREAM["url"]],
            ["git", "fetch", "-q", "--depth", "1", "origin", UPSTREAM["commit"]],
            ["git", "checkout", "-q", "FETCH_HEAD"],
            # FlexiCubes (Apache-2.0), the only submodule the mesh decoder needs
            ["git", "submodule", "update", "-q", "--init", "--depth", "1", "trellis/representations/mesh/flexicubes"],
        ):
            subprocess.run(cmd, cwd=SRC_DIR, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=SRC_DIR, capture_output=True, text=True).stdout.strip()
    if head != UPSTREAM["commit"]:
        raise RuntimeError(f"TRELLIS checkout is at {head}, expected {UPSTREAM['commit']}")
    return SRC_DIR


def _install_shims(src: Path) -> None:
    """Make the MIT model code importable without the optional/non-commercial extras.

    - `trellis` is registered as a bare namespace so trellis/__init__.py (which pulls in the
      pipelines → rembg and the renderers → nvdiffrast) never runs.
    - `flash_attn` is replaced by the same four functions written with torch SDPA.
    - `plyfile` / `utils3d` are only used by upstream for PLY export; empty stand-ins.
    - `kaolin` is only used by FlexiCubes for an argument check; a pass-through stand-in.
    """
    import torch
    import torch.nn.functional as F

    pkg = types.ModuleType("trellis")
    pkg.__path__ = [str(src / "trellis")]
    sys.modules["trellis"] = pkg
    pipes = types.ModuleType("trellis.pipelines")  # same for trellis/pipelines/__init__.py
    pipes.__path__ = [str(src / "trellis" / "pipelines")]
    sys.modules["trellis.pipelines"] = pipes

    def _padded(x: torch.Tensor, cu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lens = (cu[1:] - cu[:-1]).long()
        b, m = len(lens), int(lens.max())
        idx = torch.arange(m, device=x.device)[None, :] < lens[:, None]  # [B, M] valid
        out = x.new_zeros((b, m, *x.shape[1:]))
        out[idx] = x
        return out, idx

    def varlen(q, k, v, cu_q, cu_kv, *_a, **_k):
        """q [Nq, H, C], k/v [Nk, H, C]; sequences given by cumulative lengths."""
        if len(cu_q) == 2:
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
            return o[0].transpose(0, 1)
        qp, qm = _padded(q, cu_q)
        kp, km = _padded(k, cu_kv)
        vp, _ = _padded(v, cu_kv)
        o = F.scaled_dot_product_attention(
            qp.transpose(1, 2), kp.transpose(1, 2), vp.transpose(1, 2), attn_mask=km[:, None, None, :]
        )
        return o.transpose(1, 2)[qm]

    fa = types.ModuleType("flash_attn")
    fa.flash_attn_varlen_func = varlen
    fa.flash_attn_varlen_qkvpacked_func = lambda qkv, cu, *_a, **_k: varlen(qkv[:, 0], qkv[:, 1], qkv[:, 2], cu, cu)
    fa.flash_attn_varlen_kvpacked_func = lambda q, kv, cu_q, cu_kv, *_a, **_k: varlen(q, kv[:, 0], kv[:, 1], cu_q, cu_kv)

    def qkvpacked(qkv, *_a, **_k):  # [B, N, 3, H, C]
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    fa.flash_attn_qkvpacked_func = qkvpacked
    sys.modules["flash_attn"] = fa

    ply = types.ModuleType("plyfile")
    ply.PlyData = ply.PlyElement = None
    sys.modules["plyfile"] = ply
    sys.modules["utils3d"] = types.ModuleType("utils3d")
    # FlexiCubes imports one argument-checking helper from kaolin; a pass-through is enough.
    kaolin, k_utils, k_testing = (types.ModuleType(n) for n in ("kaolin", "kaolin.utils", "kaolin.utils.testing"))
    k_testing.check_tensor = lambda *_a, **_k: True
    kaolin.utils, k_utils.testing = k_utils, k_testing
    sys.modules.update({"kaolin": kaolin, "kaolin.utils": k_utils, "kaolin.utils.testing": k_testing})


def _hf_file(key: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    m = MODELS[key]
    return hf_hub_download(m["repo"], filename, revision=m["revision"])


def _load_trellis_model(name: str):
    from safetensors.torch import load_file
    from trellis import models as tm

    cfg = json.loads(Path(_hf_file("trellis", f"ckpts/{name}.json")).read_text())
    model = getattr(tm, cfg["name"])(**cfg["args"])
    model.load_state_dict(load_file(_hf_file("trellis", f"ckpts/{name}.safetensors")))
    return model.eval().cuda()


class VramMonitor:
    """Polls device-wide used memory (covers allocations torch's own counters do not see)."""

    def __init__(self) -> None:
        import torch

        self.torch = torch
        self.base = self._used()
        self.peak = self.base
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _used(self) -> float:
        free, total = self.torch.cuda.mem_get_info()
        return (total - free) / 2**20

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            self.peak = max(self.peak, self._used())

    def stop(self) -> dict:
        self._stop.set()
        self._t.join()
        t = self.torch
        return {
            "peakTorchAllocatedMb": round(t.cuda.max_memory_allocated() / 2**20, 1),
            "peakTorchReservedMb": round(t.cuda.max_memory_reserved() / 2**20, 1),
            "peakDeviceUsedMb": round(self.peak, 1),
            "deviceUsedBeforeMb": round(self.base, 1),
        }


# --------------------------------------------------------------------------------- generate
def generate(image_path: Path, out_dir: Path, seed: int, matting_side: int) -> None:
    import numpy as np
    import postprocess as pp
    import torch
    import torch.nn.functional as F
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the worker environment")
    gpu_name = torch.cuda.get_device_name(0)
    allowed = os.environ.get("ORIMIRU_ALLOWED_GPU", "")  # set by the runner's GPU lock
    if not allowed or allowed not in gpu_name:
        raise RuntimeError(f"refusing to run on '{gpu_name}' (only the project GPU is allowed; run through `make infer`)")
    t_all = time.perf_counter()
    timing: dict[str, float] = {}
    mon = VramMonitor()
    dev = torch.device("cuda")

    def tick(name: str, t0: float) -> None:
        torch.cuda.synchronize()
        timing[name] = round(time.perf_counter() - t0, 2)
        print(f"  [worker] {name}: {timing[name]} s", flush=True)

    # 1. background removal (BiRefNet)
    t0 = time.perf_counter()
    from transformers import AutoModelForImageSegmentation

    m = MODELS["matting"]
    rgb = Image.open(image_path).convert("RGB")
    if max(rgb.size) > 1024:
        rgb.thumbnail((1024, 1024), Image.LANCZOS)
    net = AutoModelForImageSegmentation.from_pretrained(m["repo"], revision=m["revision"], trust_remote_code=True)
    net = net.float().eval().to(dev)  # the checkpoint is stored in fp16
    x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].float().div(255).to(dev)
    x = F.interpolate(x, size=(matting_side, matting_side), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]
    with torch.inference_mode():
        pred = net((x - mean) / std)[-1].sigmoid()
    alpha = F.interpolate(pred.float(), size=(rgb.height, rgb.width), mode="bilinear", align_corners=False)[0, 0]
    alpha_u8 = (alpha.clamp(0, 1) * 255).round().byte().cpu().numpy()
    del net, pred, x
    torch.cuda.empty_cache()
    rgba = np.dstack([np.asarray(rgb), alpha_u8])
    Image.fromarray(rgba).save(out_dir / "cutout.png")
    tick("mattingSec", t0)

    # 2. conditioning image: crop to the object, 518², black background (TRELLIS convention)
    cond_img = Image.fromarray(pp.conditioning_image(rgba, size=518, margin=1.2))
    cond_img.save(out_dir / "cond.png")

    # 3. image features (DINOv2-L/14 + registers): last block output, parameter-free layer norm
    t0 = time.perf_counter()
    from transformers import AutoModel

    m = MODELS["image-encoder"]
    dino = AutoModel.from_pretrained(m["repo"], revision=m["revision"]).eval().to(dev)
    ci = torch.from_numpy(np.array(cond_img)).permute(2, 0, 1)[None].float().div(255).to(dev)
    with torch.inference_mode():
        hs = dino(pixel_values=(ci - mean) / std, output_hidden_states=True).hidden_states[-1]
    cond = F.layer_norm(hs.float(), hs.shape[-1:]).clone()
    del dino, hs
    torch.cuda.empty_cache()
    tick("imageEncoderSec", t0)

    # 4. TRELLIS
    t0 = time.perf_counter()
    _install_shims(ensure_upstream())
    from trellis.modules import sparse as sp
    from trellis.pipelines.samplers import FlowEulerGuidanceIntervalSampler

    pcfg = json.loads(Path(_hf_file("trellis", "pipeline.json")).read_text())["args"]
    names = {k: v.split("/")[-1] for k, v in pcfg["models"].items()}
    tick("importSec", t0)

    neg = torch.zeros_like(cond)
    torch.manual_seed(seed)
    with torch.no_grad():
        t0 = time.perf_counter()
        flow = _load_trellis_model(names["sparse_structure_flow_model"])
        dec = _load_trellis_model(names["sparse_structure_decoder"])
        reso = flow.resolution
        noise = torch.randn(1, flow.in_channels, reso, reso, reso, device=dev)
        ss = pcfg["sparse_structure_sampler"]
        z_s = FlowEulerGuidanceIntervalSampler(**ss["args"]).sample(
            flow, noise, cond=cond, neg_cond=neg, **ss["params"], verbose=False
        ).samples
        coords = torch.argwhere(dec(z_s) > 0)[:, [0, 2, 3, 4]].int()
        del flow, dec, z_s
        torch.cuda.empty_cache()
        tick("sparseStructureSec", t0)
        print(f"  [worker] occupied voxels (64^3 grid): {coords.shape[0]}", flush=True)

        t0 = time.perf_counter()
        flow = _load_trellis_model(names["slat_flow_model"])
        noise = sp.SparseTensor(feats=torch.randn(coords.shape[0], flow.in_channels, device=dev), coords=coords)
        sl = pcfg["slat_sampler"]
        slat = FlowEulerGuidanceIntervalSampler(**sl["args"]).sample(
            flow, noise, cond=cond, neg_cond=neg, **sl["params"], verbose=False
        ).samples
        norm = pcfg["slat_normalization"]
        slat = slat * torch.tensor(norm["std"], device=dev)[None] + torch.tensor(norm["mean"], device=dev)[None]
        del flow
        torch.cuda.empty_cache()
        tick("structuredLatentSec", t0)

        t0 = time.perf_counter()
        dec = _load_trellis_model(names["slat_decoder_mesh"])
        mesh = dec(slat)[0]
        verts = mesh.vertices.float().cpu().numpy()
        faces = mesh.faces.cpu().numpy().astype(np.int32)
        attrs = mesh.vertex_attrs.float().cpu().numpy() if mesh.vertex_attrs is not None else None
        del dec, mesh
        torch.cuda.empty_cache()
        tick("meshDecoderSec", t0)

        t0 = time.perf_counter()
        dec = _load_trellis_model(names["slat_decoder_gs"])
        gs = dec(slat)[0]
        gs_xyz = gs.get_xyz.float().cpu().numpy()
        gs_rgb = (0.5 + 0.28209479177387814 * gs._features_dc[:, 0, :].float()).clamp(0, 1).cpu().numpy()
        gs_opacity = gs.get_opacity.float().cpu().numpy().reshape(-1)
        gs_scale = gs.get_scaling.float().cpu().numpy()
        del dec, gs
        torch.cuda.empty_cache()
        tick("gaussianDecoderSec", t0)

    vram = mon.stop()
    timing["totalSec"] = round(time.perf_counter() - t_all, 2)
    np.savez(
        out_dir / "raw.npz",
        vertices=verts,
        faces=faces,
        vertex_attrs=attrs if attrs is not None else np.zeros((0, 6), np.float32),
        gs_xyz=gs_xyz,
        gs_rgb=gs_rgb,
        gs_opacity=gs_opacity,
        gs_scale=gs_scale,
    )
    import spconv

    (out_dir / "generate.json").write_text(
        json.dumps(
            {
                "gpu": gpu_name,
                "seed": seed,
                "occupiedVoxels": int(coords.shape[0]),
                "rawVertices": int(verts.shape[0]),
                "rawFaces": int(faces.shape[0]),
                "gaussians": int(gs_xyz.shape[0]),
                "timing": timing,
                "vram": vram,
                "versions": {
                    "torch": torch.__version__,
                    "spconv": spconv.__version__,
                    "cuda": torch.version.cuda,
                    "trellisCommit": UPSTREAM["commit"],
                },
            },
            indent=1,
        )
    )
    print(f"  [worker] done in {timing['totalSec']} s; VRAM {vram}", flush=True)


# ------------------------------------------------------------------------------------- mesh
def build_mesh(work_dir: Path, cfg: dict) -> None:
    import meshtools

    meshtools.build(work_dir, cfg)


def main() -> None:
    sys.path.insert(0, str(HERE))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--image", type=Path, required=True)
    g.add_argument("--out-dir", type=Path, required=True)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--matting-side", type=int, default=1024)
    b = sub.add_parser("mesh")
    b.add_argument("--work-dir", type=Path, required=True)
    b.add_argument("--config", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "generate":
        a.out_dir.mkdir(parents=True, exist_ok=True)
        generate(a.image, a.out_dir, a.seed, a.matting_side)
    else:
        build_mesh(a.work_dir, json.loads(a.config.read_text()))


if __name__ == "__main__":
    main()
