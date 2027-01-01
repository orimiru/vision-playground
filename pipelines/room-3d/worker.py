"""Room 3D worker. Runs in this folder's own uv environment (see pyproject.toml):

    worker.py build                                   CPU: compile gsplat's CUDA rasteriser once
    worker.py train --scene DIR --out-dir DIR --config cfg.json     GPU: fit the Gaussians

`train` must only be started by pipeline.py under `make infer` (machine-wide GPU lock); it
inherits CUDA_VISIBLE_DEVICES and LD_LIBRARY_PATH from the runner.

No pretrained network is involved: the "model" is the scene itself — a set of 3D Gaussians
optimised with gsplat (Apache-2.0) so that rendering them from each camera position
reproduces the photo taken there and the depth measured there.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CUDA_HOME = REPO_ROOT / ".tools" / "cuda" / "13.0"
sys.path.insert(0, str(HERE))


def ensure_toolkit() -> None:
    """Point torch's extension builder at the CUDA compiler from this env's pip wheels.

    There is no system CUDA toolkit here. The wheels (nvidia-cuda-nvcc, -crt, -nvvm,
    -runtime, -cccl) unpack into site-packages/nvidia/cu13; a toolkit-shaped folder of
    symlinks is staged under .tools/cuda/ (git-ignored).
    """
    import nvidia  # namespace package of the CUDA wheels

    cu13 = Path(next(iter(nvidia.__path__))) / "cu13"
    (CUDA_HOME / "lib64").mkdir(parents=True, exist_ok=True)
    for name in ("bin", "include", "nvvm"):
        link = CUDA_HOME / name
        if link.is_symlink() and link.resolve() != (cu13 / name).resolve():
            link.unlink()
        if not link.exists():
            link.symlink_to(cu13 / name)
    lib = CUDA_HOME / "lib64" / "libcudart.so"
    if lib.is_symlink() and not lib.exists():
        lib.unlink()
    if not lib.exists():
        lib.symlink_to(cu13 / "lib" / "libcudart.so.13")
    os.environ["CUDA_HOME"] = str(CUDA_HOME)
    os.environ["PATH"] = f"{CUDA_HOME / 'bin'}:{Path(sys.executable).parent}:{os.environ['PATH']}"
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(REPO_ROOT / "data" / "intermediate" / "room-3d" / "torch_extensions"))
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")  # the project GPU's architecture (sm_120)
    os.environ.setdefault("MAX_JOBS", "12")


def build() -> None:
    ensure_toolkit()
    from gsplat.cuda._backend import _C

    if _C is None:
        raise RuntimeError("gsplat's CUDA extension could not be built")
    print("gsplat backend ready:", _C.__file__)


# ----------------------------------------------------------------------------- data
def load_scene(scene: Path, calib: dict, max_depth: float, drop_frames: list[list[int]] | None = None):
    import cv2
    import numpy as np
    import r3d_geometry as g

    index = json.loads((scene / "frames.json").read_text())
    k = np.array([[calib["fx"], 0, calib["cx"]], [0, calib["fy"], calib["cy"]], [0, 0, 1]], dtype=np.float64)
    dist = np.asarray(calib["distortion"], dtype=np.float64)
    maps = None
    rgbs, depths, poses = [], [], []
    for i in g.kept_frames(len(index["frames"]), drop_frames):
        f = index["frames"][i]
        rgb = cv2.cvtColor(cv2.imread(str(scene / "rgb" / Path(f["rgb"]).name)), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(str(scene / "depth" / Path(f["depth"]).name), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
        if np.any(dist != 0):
            if maps is None:
                maps = cv2.initUndistortRectifyMap(k, dist, None, k, (rgb.shape[1], rgb.shape[0]), cv2.CV_32FC1)
            rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
            depth = cv2.remap(depth, *maps, cv2.INTER_NEAREST)  # never blend depths across an edge
        depth[depth > max_depth] = 0.0
        rgbs.append(rgb)
        depths.append(depth)
        poses.append(g.pose_matrix(np.asarray(f["position"]), np.asarray(f["quaternion"])))
    return np.stack(rgbs), np.stack(depths), np.stack(poses), (calib["fx"], calib["fy"], calib["cx"], calib["cy"])


def observed_region(depths, poses, k, train_idx, cfg):
    """The part of the scene that enough photos measured: a voxel grid + per-photo pixel masks.

    Returns (grid, origin, grid dilated for the final clean-up, inside [n,h,w] bool, outside [n,h,w] bool).
    inside  = pixel has a depth measurement that lies in the region
    outside = pixel has a depth measurement that lies outside it (background to leave empty)
    Pixels without a measurement are in neither.
    """
    import numpy as np
    import r3d_geometry as g

    vox = cfg["regionVoxel"]
    per_frame = [g.frame_voxels(g.backproject(depths[i], k, poses[i], 2)[0], vox) for i in train_idx]
    grid, origin = g.support_grid(per_frame, max(2, round(cfg["regionMinShare"] * len(train_idx))))
    grid = g.dilate(grid, 1)
    if cfg.get("excludeCylinders"):  # a spot that must stay empty (see samples.json)
        ix = np.argwhere(grid)
        centres = (ix + origin + 0.5) * vox
        gone = ix[g.in_cylinders(centres, cfg["excludeCylinders"])]
        grid[gone[:, 0], gone[:, 1], gone[:, 2]] = False
    grid = g.largest_component(grid)
    n, h, w = depths.shape
    inside = np.zeros((n, h, w), dtype=bool)
    outside = np.zeros((n, h, w), dtype=bool)
    for i in range(n):
        p, (v, u) = g.backproject(depths[i], k, poses[i], 1)
        hit = g.grid_lookup(grid, origin, p, vox)
        inside[i, v[hit], u[hit]] = True
        outside[i, v[~hit], u[~hit]] = True
    return grid, origin, g.dilate(grid, cfg["regionKeepDilate"]), inside, outside


def initial_points(rgbs, depths, poses, k, train_idx, cfg, inside):
    """Seed Gaussians from the measured depth: back-project, average per voxel, keep confirmed voxels."""
    import numpy as np
    import r3d_geometry as g

    pts, cols = [], []
    for i in train_idx:
        p, (v, u) = g.backproject(depths[i], k, poses[i], cfg["initStride"])
        ok = inside[i][v, u]
        pts.append(p[ok].astype(np.float32))
        cols.append(rgbs[i][v[ok], u[ok]].astype(np.float32) / 255.0)
    p, c, n = g.voxel_downsample(np.concatenate(pts), np.concatenate(cols), cfg["initVoxel"])
    keep = n >= cfg["initMinObservations"]
    p, c = p[keep], c[keep]
    if len(p) > cfg["maxGaussians"]:
        sel = np.random.default_rng(cfg["seed"]).choice(len(p), cfg["maxGaussians"], replace=False)
        p, c = p[sel], c[sel]
    return p.astype(np.float32), c.astype(np.float32)


# ----------------------------------------------------------------------------- training
def _ssim(a, b, window):
    """Mean SSIM of two [1,3,H,W] images in 0..1 (11x11 Gaussian window, sigma 1.5)."""
    import torch.nn.functional as F

    mu_a, mu_b = F.conv2d(a, window, groups=3), F.conv2d(b, window, groups=3)
    var_a = F.conv2d(a * a, window, groups=3) - mu_a**2
    var_b = F.conv2d(b * b, window, groups=3) - mu_b**2
    cov = F.conv2d(a * b, window, groups=3) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))).mean()


def train(scene: Path, out_dir: Path, cfg: dict, debug_dir: Path | None) -> None:
    ensure_toolkit()
    import numpy as np
    import r3d_geometry as g
    import torch
    from gsplat import rasterization
    from gsplat.strategy import MCMCStrategy
    from PIL import Image
    from scipy.spatial import cKDTree

    t_start = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    dev = torch.device("cuda")
    rgbs, depths, poses, k = load_scene(scene, cfg["calibration"], cfg["maxDepth"], cfg.get("dropFrames"))
    n, h, w = depths.shape
    train_idx, test_idx = g.split_train_test(n, cfg["testEvery"])
    grid, origin, keep_grid, inside_np, outside_np = observed_region(depths, poses, k, train_idx, cfg)
    pts, cols = initial_points(rgbs, depths, poses, k, train_idx, cfg, inside_np)
    dist, _ = cKDTree(pts).query(pts, k=4)
    spacing = np.clip(dist[:, 1:].mean(axis=1), 0.004, 0.2)
    t_loaded = time.perf_counter()

    gt_rgb = torch.from_numpy(rgbs).to(dev)  # uint8 [n,h,w,3]
    gt_depth = torch.from_numpy(depths).to(dev)
    inside = torch.from_numpy(inside_np).to(dev)
    outside = torch.from_numpy(outside_np).to(dev)
    # Colour is also compared on small unmeasured gaps next to the region (depth sensors drop
    # out on dark screens and at object edges); large unmeasured areas are "don't care".
    near = torch.nn.functional.max_pool2d(inside[:, None].float(), 2 * cfg["gapFillPx"] + 1, 1, cfg["gapFillPx"])[:, 0] > 0
    colour_mask = inside | (near & ~outside)
    empty_mask = outside & ~near  # measured background, away from the region's outline
    del near
    keep_t = torch.from_numpy(keep_grid).to(dev)
    origin_t = torch.from_numpy(origin).to(dev)
    grid_shape = torch.tensor(keep_grid.shape, device=dev)

    def in_region(means):
        idx = torch.floor(means / cfg["regionVoxel"]).long() - origin_t
        ok = ((idx >= 0) & (idx < grid_shape)).all(dim=1)
        hit = torch.zeros(len(means), dtype=torch.bool, device=dev)
        hit[ok] = keep_t[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        return hit
    viewmats = torch.linalg.inv(torch.from_numpy(poses).float().to(dev))  # world -> camera (OpenCV)
    kmat = torch.tensor([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]], dtype=torch.float32, device=dev)

    def logit(x):
        return torch.log(x / (1 - x))

    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.from_numpy(pts).to(dev)),
            "scales": torch.nn.Parameter(torch.log(torch.from_numpy(spacing).float().to(dev))[:, None].repeat(1, 3)),
            "quats": torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(len(pts), 4, device=dev), dim=1)),
            "opacities": torch.nn.Parameter(logit(torch.full((len(pts),), cfg["initOpacity"], device=dev))),
            "colors": torch.nn.Parameter(logit(torch.from_numpy(cols).to(dev).clamp(0.02, 0.98))),
        }
    )
    lrs = {"means": cfg["lrMeans"], "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 5e-3}
    optimizers = {name: torch.optim.Adam([params[name]], lr=lr, eps=1e-15) for name, lr in lrs.items()}
    iters = cfg["iterations"]
    means_sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / iters))
    # Per-photo brightness/colour correction: the camera's auto-exposure changes along the
    # path. Without it the optimiser "paints" exposure changes into the scene as haze.
    exposure = torch.nn.Parameter(torch.zeros(n, 2, 3, device=dev))
    exp_opt = torch.optim.Adam([exposure], lr=1e-3)

    def unwanted(p):
        """Outside the measured region, larger than a surface patch should be, or a long needle."""
        top = torch.sort(p["scales"], dim=1, descending=True).values
        needle = (top[:, 0] - top[:, 1] > math.log(cfg["needleRatio"])) & (top[:, 0] > math.log(cfg["needleMinLength"]))
        return ~in_region(p["means"]) | (top[:, 0] > math.log(cfg["maxScale"])) | needle

    strategy = MCMCStrategy(
        cap_max=cfg["maxGaussians"],
        noise_lr=cfg["noiseLr"],
        refine_start_iter=500,
        refine_stop_iter=int(iters * 0.8),
        refine_every=100,
        min_opacity=0.005,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()

    def render(viewmat, width=w, height=h, kk=kmat):
        out, alpha, info = rasterization(
            params["means"],
            torch.nn.functional.normalize(params["quats"], dim=1),
            torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]),
            torch.sigmoid(params["colors"]),
            viewmat[None],
            kk[None],
            width,
            height,
            near_plane=0.05,
            far_plane=30.0,
            render_mode="RGB+ED",
            packed=False,
        )
        return out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0], info

    gauss = torch.tensor([math.exp(-((i - 5) ** 2) / (2 * 1.5**2)) for i in range(11)], device=dev)
    gauss = gauss / gauss.sum()
    window = (gauss[:, None] * gauss[None, :])[None, None].repeat(3, 1, 1, 1)

    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(cfg["seed"])
    order: list[int] = []
    t_train = time.perf_counter()
    for step in range(iters):
        if not order:
            order = list(rng.permutation(train_idx))
        i = int(order.pop())
        rgb, depth, alpha, info = render(viewmats[i])
        strategy.step_pre_backward(params, optimizers, state, step, info)
        cm = colour_mask[i][..., None].float()
        target = gt_rgb[i].float() / 255.0 * cm  # outside the region the target is "nothing" (black, transparent)
        corrected = (rgb * torch.exp(exposure[i, 0]) + exposure[i, 1] * alpha[..., None]) * cm
        l1 = (corrected - target).abs().sum() / (cm.sum() * 3 + 1)
        ssim = _ssim(corrected.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None], window)
        valid = inside[i]
        depth_l1 = (depth - gt_depth[i]).abs()[valid].mean() if valid.any() else rgb.sum() * 0
        loss = (
            0.8 * l1
            + 0.2 * (1 - ssim)
            + cfg["depthWeight"] * depth_l1
            + cfg["emptyWeight"] * (alpha * empty_mask[i]).mean()
            + cfg["solidWeight"] * ((1 - alpha) * inside[i]).mean()
            + cfg["opacityReg"] * torch.sigmoid(params["opacities"]).mean()
            + cfg["scaleReg"] * torch.exp(params["scales"]).mean()
            + 0.01 * exposure[i].abs().mean()
        )
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        exp_opt.step()
        exp_opt.zero_grad(set_to_none=True)
        means_sched.step()
        if step % 100 == 0 and step < int(iters * 0.95):
            # Gaussians that drifted out of the measured region, or grew huge, are made
            # transparent; the strategy then re-uses them where detail is missing.
            with torch.no_grad():
                bad = unwanted(params)
                params["opacities"][bad] = -7.0
        strategy.step_post_backward(params, optimizers, state, step, info, lr=means_sched.get_last_lr()[0])
        if step % 2000 == 0 or step == iters - 1:
            print(f"  step {step:6d}  loss {loss.item():.4f}  l1 {l1.item():.4f}  depth {float(depth_l1):.4f} m  gaussians {len(params['means'])}", flush=True)
    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t_train

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate(indices):
        ps, ss, dm, cover = [], [], [], []
        for i in indices:
            rgb, depth, alpha, _ = render(viewmats[i])
            m = inside[i]
            if m.float().mean() < 0.05:
                continue
            rgb = rgb.clamp(0, 1)
            target = gt_rgb[i].float() / 255.0
            ps.append(float(-10 * torch.log10(((rgb - target) ** 2)[m].mean())))
            mm = m[None, None].float()
            ss.append(float(_ssim(rgb.permute(2, 0, 1)[None] * mm, target.permute(2, 0, 1)[None] * mm, window)))
            dm.append(float((depth - gt_depth[i]).abs()[m].median()))
            cover.append(float((alpha[m] > 0.5).float().mean()))
        return {
            "frames": len(ps),
            "regionShare": round(float(inside[indices].float().mean()), 4),
            "psnrDb": round(float(np.mean(ps)), 2),
            "psnrDbMin": round(float(np.min(ps)), 2),
            "ssim": round(float(np.mean(ss)), 4),
            "depthMedianAbsErrorM": round(float(np.mean(dm)), 4),
            "coverage": round(float(np.mean(cover)), 4),
        }

    with torch.no_grad():
        bad = unwanted(params)
        params["opacities"][bad] = -20.0
    metrics_test = evaluate(test_idx)  # after the final clean-up: this is what gets published
    metrics_train = evaluate(train_idx[:: max(1, len(train_idx) // 30)])
    with torch.no_grad():
        raw = {
            "means": params["means"].cpu().numpy(),
            "log_scales": params["scales"].cpu().numpy(),
            "quats": torch.nn.functional.normalize(params["quats"], dim=1).cpu().numpy(),
            "opacities": torch.sigmoid(params["opacities"]).cpu().numpy(),
            "colors": torch.sigmoid(params["colors"]).cpu().numpy(),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "raw.npz", **raw, init_points=pts)

    # ------------------------------------------------------------------ review renders
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

        def to_img(t):
            return (t.clamp(0, 1) * 255).byte().cpu().numpy()

        @torch.no_grad()
        def shot(c2w, width=w, height=h):
            vm = torch.linalg.inv(torch.from_numpy(c2w).float().to(dev))
            rgb, _, alpha, _ = render(vm, width, height)
            return to_img(rgb + (1 - alpha[..., None]) * 0.03)

        # 1. held-out photos: photo | render | absolute difference x3
        rows = []
        with torch.no_grad():
            for i in test_idx[:: max(1, len(test_idx) // 6)][:6]:
                rgb, _, _, _ = render(viewmats[i])
                target = gt_rgb[i].float() / 255.0
                m = inside[i][..., None].float()
                rows.append(np.concatenate([to_img(target), to_img(rgb), to_img((rgb.clamp(0, 1) - target).abs() * 3 * m)], axis=1))
        Image.fromarray(np.concatenate(rows, axis=0)).save(debug_dir / "heldout_photo-render-diff.jpg", quality=88)

        # 2. views nobody photographed: step back / up / sideways from eight camera positions
        def moved(c2w, back, up, side, yaw_deg):
            m = c2w.copy()
            a = math.radians(yaw_deg)
            ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
            m[:3, :3] = m[:3, :3] @ ry
            m[:3, 3] += -back * c2w[:3, 2] + side * c2w[:3, 0] + up * np.array([0, 0, 1.0])
            return m

        picks = [train_idx[int(j)] for j in np.linspace(0, len(train_idx) - 1, 8)]
        variants = [(0.0, 0.0, 0.0, 0.0), (0.5, 0.2, 0.0, 0.0), (0.2, 0.0, 0.4, -20.0), (0.2, 0.0, -0.4, 20.0)]
        grid = [np.concatenate([shot(moved(poses[i], *v)) for v in variants], axis=1) for i in picks]
        Image.fromarray(np.concatenate(grid, axis=0)).save(debug_dir / "novel_views.jpg", quality=85)

        # 3. overview from above (far outside the captured path: shows what is and is not there)
        centre = np.median(raw["means"][raw["opacities"] > 0.05], axis=0)
        ov = []
        for az in (0, 90, 180, 270):
            a = math.radians(az)
            eye = centre + np.array([math.cos(a) * 3.4, math.sin(a) * 3.4, 2.6])
            fwd = centre - eye
            fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, [0, 0, 1.0])
            right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            m = np.eye(4)
            m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, down, fwd, eye
            ov.append(shot(m))
        Image.fromarray(np.concatenate([np.concatenate(ov[:2], axis=1), np.concatenate(ov[2:], axis=1)], axis=0)).save(
            debug_dir / "overview.jpg", quality=85
        )

    report = {
        "frames": {"total": n, "train": len(train_idx), "test": len(test_idx), "width": w, "height": h},
        "initialPoints": int(len(pts)),
        "gaussians": int(len(raw["means"])),
        "iterations": iters,
        "metrics": {"heldOut": metrics_test, "train": metrics_train},
        "timingSec": {
            "load": round(t_loaded - t_start, 2),
            "train": round(train_sec, 2),
            "total": round(time.perf_counter() - t_start, 2),
        },
        "vramMb": {
            "peakAllocated": round(torch.cuda.max_memory_allocated() / 2**20),
            "peakReserved": round(torch.cuda.max_memory_reserved() / 2**20),
        },
        "versions": {"torch": torch.__version__, "gsplat": __import__("gsplat").__version__},
    }
    (out_dir / "train.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["metrics"]), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    t = sub.add_parser("train")
    t.add_argument("--scene", type=Path, required=True)
    t.add_argument("--out-dir", type=Path, required=True)
    t.add_argument("--config", type=Path, required=True)
    t.add_argument("--debug-dir", type=Path)
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    else:
        train(a.scene, a.out_dir, json.loads(a.config.read_text()), a.debug_dir)


if __name__ == "__main__":
    main()
