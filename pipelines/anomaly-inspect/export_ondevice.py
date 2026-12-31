# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "torch==2.16.0",
#   "transformers==5.27.1",
#   "onnx==1.24.0",
#   "onnxruntime==1.32.0",
#   "numpy==2.6.0",
#   "huggingface_hub",
# ]
# ///
"""Export the two ONNX files of the on-device ("your own photos") mode. CPU only.

    uv run pipelines/anomaly-inspect/export_ondevice.py            # export + verify + compare with the pinned hashes
    uv run pipelines/anomaly-inspect/export_ondevice.py --install  # … and copy into frontend/public/demos/anomaly-inspect/models/

`uv run` reads the dependency block above and builds an isolated environment; the project
environment is not touched. The existing pipeline (pipeline.py) does not use this file.

1. `dinov2-small-int8.onnx` — DINOv2 ViT-S/14 (`facebook/dinov2-small`, Apache-2.0) at a
   pinned revision: exported with torch.onnx (opset 17, dynamic height / width), then
   dynamically quantised to int8 (per channel, reduced range). Output: last hidden state
   `[1, 1 + gh·gw, 384]` (token 0 is [CLS]).
2. `patch-search.onnx` — written here node by node, no weights: similarities between two sets
   of patch vectors and the best match in both directions. It lets the nearest-neighbour search
   run inside the same WebAssembly runtime instead of a JavaScript loop.

The byte-exact result depends on the tool versions pinned above (they are the versions of the
evaluated export). With other versions the hashes may differ; then the accuracy check of
docs/demos/anomaly-inspect.md ("On-device mode") has to be repeated before shipping.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, also when a GPU is present

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "models" / "anomaly-inspect-ondevice"
PUBLIC = ROOT / "frontend" / "public" / "demos" / "anomaly-inspect" / "models"

SOURCE = {
    "repo": "facebook/dinov2-small",
    "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
    "weights": "model.safetensors",
    "weightsSha256": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
}
# What the pinned tool versions produce (and what the site ships).
EXPECTED = {
    "dinov2-small-int8.onnx": {"bytes": 24_429_256, "sha256": "ae39ab6749eedc3cdada14a133149b296fb920f758ab8b21532e6483d736e785"},
    "patch-search.onnx": {"bytes": 334, "sha256": "6dddbbcfe11a0d9c6ca1c4ed97af7269e37142bdf5d81c747bc96ef724f94c9f"},
}
DIM = 384
OPSET = 17


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def fetch_source() -> Path:
    from huggingface_hub import snapshot_download

    src = Path(
        snapshot_download(
            SOURCE["repo"],
            revision=SOURCE["revision"],
            local_dir=WORK / "source",
            allow_patterns=["config.json", "preprocessor_config.json", SOURCE["weights"], "README.md"],
        )
    )
    digest = sha256(src / SOURCE["weights"])
    if digest != SOURCE["weightsSha256"]:
        sys.exit(f"source weights SHA-256 mismatch: {digest}")
    return src


def export_backbone(src: Path, out: Path) -> Path:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import Dinov2Model

    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = Dinov2Model.from_pretrained(src).eval()

    class LastHidden(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.m(pixel_values=pixel_values).last_hidden_state

    fp32 = out / "dinov2-small.onnx"
    torch.onnx.export(
        LastHidden(model),
        (torch.randn(1, 3, 448, 448),),
        str(fp32),
        input_names=["pixel_values"],
        output_names=["last_hidden_state"],
        dynamic_axes={"pixel_values": {0: "batch", 2: "height", 3: "width"}, "last_hidden_state": {0: "batch", 1: "tokens"}},
        opset_version=OPSET,
        dynamo=False,
    )
    int8 = out / "dinov2-small-int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
    return int8


def export_search(out: Path) -> Path:
    """query [n, 384], bank [m, 384] (rows L2-normalised) → best similarity per query row and per bank row."""
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [
            helper.make_node("Transpose", ["bank"], ["bank_t"], perm=[1, 0]),
            helper.make_node("MatMul", ["query", "bank_t"], ["sim"]),
            helper.make_node("ReduceMax", ["sim"], ["query_best"], axes=[1], keepdims=0),
            helper.make_node("ReduceMax", ["sim"], ["bank_best"], axes=[0], keepdims=0),
        ],
        "patch-search",
        [
            helper.make_tensor_value_info("query", TensorProto.FLOAT, ["n", DIM]),
            helper.make_tensor_value_info("bank", TensorProto.FLOAT, ["m", DIM]),
        ],
        [
            helper.make_tensor_value_info("query_best", TensorProto.FLOAT, ["n"]),
            helper.make_tensor_value_info("bank_best", TensorProto.FLOAT, ["m"]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="orimiru", producer_version="1")
    model.ir_version = 8
    onnx.checker.check_model(model)
    path = out / "patch-search.onnx"
    path.write_bytes(model.SerializeToString(deterministic=True))
    return path


def verify(src: Path, int8: Path, search: Path) -> dict[str, float]:
    """The quantised file against the source weights in torch, and the search graph against numpy."""
    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import Dinov2Model

    model = Dinov2Model.from_pretrained(src).eval()
    sess = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst, mean = 1.0, []
    for h, w in [(448, 448), (448, 602), (672, 448), (224, 224)]:
        x = rng.standard_normal((1, 3, h, w)).astype(np.float32)
        with torch.inference_mode():
            ref = model(pixel_values=torch.from_numpy(x)).last_hidden_state.numpy()[0, 1:]
        got = sess.run(None, {"pixel_values": x})[0]
        assert got.shape == (1, 1 + (h // 14) * (w // 14), DIM), got.shape
        got = got[0, 1:]
        cos = (got * ref).sum(1) / np.linalg.norm(got, axis=1) / np.linalg.norm(ref, axis=1)
        worst = min(worst, float(cos.min()))
        mean.append(float(cos.mean()))
    s = ort.InferenceSession(str(search), providers=["CPUExecutionProvider"])
    q = rng.standard_normal((50, DIM)).astype(np.float32)
    b = rng.standard_normal((70, DIM)).astype(np.float32)
    qb, bb = s.run(["query_best", "bank_best"], {"query": q, "bank": b})
    sim = q @ b.T
    assert np.allclose(qb, sim.max(1), atol=1e-4) and np.allclose(bb, sim.max(0), atol=1e-4)
    return {"patchCosineVsFp32Torch_mean": round(float(np.mean(mean)), 4), "patchCosineVsFp32Torch_min": round(worst, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--install", action="store_true", help=f"copy the two files into {PUBLIC.relative_to(ROOT)}")
    ap.add_argument("--allow-different", action="store_true", help="do not fail when the hashes differ from the pinned ones")
    args = ap.parse_args()

    import numpy
    import onnx
    import onnxruntime
    import torch
    import transformers

    out = WORK / "export"
    out.mkdir(parents=True, exist_ok=True)
    src = fetch_source()
    int8 = export_backbone(src, out)
    search = export_search(out)
    quality = verify(src, int8, search)

    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in (int8, search)}
    report = {
        "source": SOURCE,
        "tools": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": onnxruntime.__version__,
            "numpy": numpy.__version__,
            "machine": platform.machine(),
            "device": "cpu",
        },
        "export": {"opset": OPSET, "quantisation": "onnxruntime quantize_dynamic, QInt8 weights, per_channel, reduce_range"},
        "files": files,
        "quality": quality,
        "matchesPinned": {n: files[n] == EXPECTED[n] for n in files},
    }
    (out / "export-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    same = all(report["matchesPinned"].values())
    if not same and not args.allow_different:
        sys.exit("the exported files differ from the pinned hashes (different tool versions?) — see --allow-different")
    if args.install:
        PUBLIC.mkdir(parents=True, exist_ok=True)
        for p in (int8, search):
            shutil.copyfile(p, PUBLIC / p.name)
        print("installed into", PUBLIC.relative_to(ROOT))


if __name__ == "__main__":
    main()
