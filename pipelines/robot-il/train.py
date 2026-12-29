"""Behaviour cloning: train the policy on the first N successful demonstrations.

    train.py --demos <folder of ep_*.npz> --count 50 --steps 6000 --out n50.pt

Runs in this folder's uv env on the local GPU (started by job.py under the GPU lock).
Every dataset size gets the same number of gradient steps, batch size and schedule, so the
only thing that differs between the policies is how many demonstrations they saw.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import layout
import numpy as np
import policy as pol
import torch


def load_demos(folder: Path, count: int) -> tuple[dict[str, np.ndarray], list[int]]:
    """The first `count` successful demonstrations (by seed), concatenated."""
    imgs, props, chunks, used = [], [], [], []
    for f in sorted(folder.glob("ep_*.npz")):
        d = np.load(f)
        meta = json.loads(str(d["meta"]))
        if meta["outcome"] != "success" or meta["seed"] >= layout.TEST_SEED0:
            continue
        imgs.append(d["images"])
        props.append(d["proprio"])
        chunks.append(pol.chunk_targets(d["actions"]))
        used.append(meta["seed"])
        if len(used) == count:
            break
    if len(used) < count:
        raise SystemExit(f"only {len(used)} successful demonstrations in {folder}, {count} wanted")
    return {"image": np.concatenate(imgs), "proprio": np.concatenate(props), "chunk": np.concatenate(chunks)}, used


def augment(img: torch.Tensor, max_shift: int = 6) -> torch.Tensor:
    """Random shift of up to ±6 px (pad by edge replication) and a small brightness change, per image."""
    b, _, h, w = img.shape
    pad = torch.nn.functional.pad(img, (max_shift,) * 4, mode="replicate")
    dx = torch.randint(0, 2 * max_shift + 1, (b,), device=img.device)
    dy = torch.randint(0, 2 * max_shift + 1, (b,), device=img.device)
    ys = (torch.arange(h, device=img.device)[None] + dy[:, None])[:, :, None].expand(b, h, w)
    xs = (torch.arange(w, device=img.device)[None] + dx[:, None])[:, None, :].expand(b, h, w)
    out = pad[torch.arange(b, device=img.device)[:, None, None], :, ys, xs].permute(0, 3, 1, 2)
    return (out * (1 + 0.1 * (torch.rand(b, 1, 1, 1, device=img.device) - 0.5))).clamp(0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("training needs the GPU (run through job.py)")
    torch.manual_seed(a.seed)
    dev = "cuda"
    data, used = load_demos(Path(a.demos), a.count)
    image = torch.from_numpy(data["image"]).to(dev)  # uint8 [N, H, W, 3], stays on the GPU
    proprio = torch.from_numpy(data["proprio"]).to(dev)
    chunk = torch.from_numpy(data["chunk"]).to(dev)
    n = len(image)

    model = pol.Policy().to(dev)
    flat = chunk[:, 0]
    model.p_mean.copy_(proprio.mean(0))
    model.p_std.copy_(proprio.std(0).clamp_min(1e-3))
    model.a_mean.copy_(flat.mean(0))
    model.a_std.copy_(flat.std(0).clamp_min(1e-3))
    target = (chunk - model.a_mean) / model.a_std

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    t0, losses = time.perf_counter(), []
    model.train()
    for step in range(a.steps):
        idx = torch.randint(0, n, (a.batch,), device=dev)
        img = augment(image[idx].permute(0, 3, 1, 2).float() / 255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(img, proprio[idx])
        loss = (pred.float() - target[idx]).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if (step + 1) % 500 == 0:
            print(f"n={a.count} step {step + 1}/{a.steps} L1 {np.mean(losses[-500:]):.4f}", flush=True)
    info = {
        "demos": a.count,
        "demoSeeds": used,
        "frames": n,
        "steps": a.steps,
        "batch": a.batch,
        "lr": a.lr,
        "finalLoss": float(np.mean(losses[-200:])),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainSeconds": round(time.perf_counter() - t0, 1),  # our own PyTorch code
        "torch": torch.__version__,
    }
    torch.save({"state": model.state_dict(), "chunk": model.chunk}, a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps(info, indent=1))
    print("TRAIN_DONE " + json.dumps({k: v for k, v in info.items() if k != "demoSeeds"}), flush=True)


if __name__ == "__main__":
    main()
