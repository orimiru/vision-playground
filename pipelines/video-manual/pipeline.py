"""Video to Manual — offline pipeline.

source video → constant-frame-rate web video → 2 frames/s → DINOv2 feature per frame →
smoothed cosine-distance change signal → peak picking (min/max step length) → one keyframe
per step (representative and sharp) → Qwen3-VL (child process, worker.py) writes a title and a one-sentence instruction
per step in English and Japanese → steps.json + signal.json + keyframes.

Nothing in the generated text is edited by hand: the manifest's steps are exactly the
model's replies (see data/intermediate/video-manual/<sample>/vlm-result.json).
"""

from __future__ import annotations

import json
from pathlib import Path

import adapter
import cv2
import media
import numpy as np
import segment as sg
import visualize
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = True
NEED_FREE_MB = 12000
MODELS = [adapter.DINO, adapter.VLM]
SAMPLE_ORDER = ["syphon-coffee", "slicing-steak", "chip-polishing"]

HERE = Path(__file__).parent
CONFIG = {
    "width": 640,
    "max_video_bytes": 2_400_000,
    "sample_fps": 2.0,  # frames per second that get a feature vector
    "window_sec": 1.5,  # smoothing window on each side of a candidate boundary
    "min_step_sec": 3.0,
    "max_step_sec": 20.0,
    "threshold_k": 2.0,  # threshold = median + k · MAD of the change signal …
    "threshold_floor": 0.03,  # … but never below this cosine distance
    "max_steps": 10,
    "task_frames": 12,  # frames spread over the whole video for the manual's title
    "frames_per_step": 5,  # frames shown to the VLM per step (plus the keyframe)
    "vlm_image_width": 512,
    "keyframe_width": 480,
}


def list_samples() -> list[Sample]:
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source=s["source"],
            inputs=[DATA_RAW / "video-manual" / s["file"]],
            config=CONFIG | {"clip": s["clip"], "fps": s["fps"]},
            asset_license=s["assetLicense"],
        )
        for s in json.loads((HERE / "samples.json").read_text())
    ]


def analyse(feats: np.ndarray, sharp: np.ndarray, cfg: dict, *, stride: int, fps: int, frame_count: int) -> dict:
    """Segmentation and keyframe choice from per-sample features (pure; no model)."""
    per_sec = fps / stride
    n = len(feats)
    change = sg.change_signal(feats, window=max(1, round(cfg["window_sec"] * per_sec)))
    threshold = sg.adaptive_threshold(change, cfg["threshold_k"], cfg["threshold_floor"])
    bounds = sg.pick_boundaries(
        change,
        min_len=max(1, round(cfg["min_step_sec"] * per_sec)),
        max_len=round(cfg["max_step_sec"] * per_sec),
        threshold=threshold,
        max_steps=cfg["max_steps"],
    )
    duration = frame_count / fps
    segs = sg.segments_from_boundaries([b.sample for b in bounds], n)
    times = [0.0, *(sg.boundary_time(b.sample, stride, fps) for b in bounds), duration]
    steps = []
    for i, (a, b) in enumerate(segs):
        key = sg.select_keyframe(feats, sharp, a, b)
        steps.append(
            {
                "index": i + 1,
                "start": round(times[i], 3),
                "end": round(times[i + 1], 3),
                "samples": (a, b),
                "keySample": key,
                "keyframeTime": round(sg.frame_mid_time(key * stride, fps), 3),
            }
        )
    return {
        "change": change,
        "threshold": threshold,
        "steps": steps,
        "boundaries": [
            {
                "time": round(sg.boundary_time(b.sample, stride, fps), 3),
                "strength": round(b.strength, 4),
                "forced": b.forced,
            }
            for b in bounds
        ],
    }


def torch_free() -> None:
    """Give DINOv2's memory back before the VLM child process starts."""
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _resized(frame: np.ndarray, width: int) -> Image.Image:
    im = Image.fromarray(frame)
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    return im


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    cfg = sample.config
    fps = int(cfg["fps"])
    master = ctx.work_dir / "master.mp4"
    media.make_master(sample.inputs[0], master, start=cfg["clip"][0], end=cfg["clip"][1], width=cfg["width"], fps=fps)
    stride = sg.sample_stride(fps, cfg["sample_fps"])
    frames, frame_count = media.read_frames(master, stride)
    height, width = frames[0].shape[:2]
    duration = frame_count / fps

    video_path = out.file("video", "video.mp4", description=f"H.264, {fps} fps constant, no audio")
    crf = media.encode_web(master, video_path, fps=fps, max_bytes=cfg["max_video_bytes"])
    if media.count_frames(video_path) != frame_count:
        raise RuntimeError("published video and analysed video differ in frame count")

    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    sharp = np.array([sg.laplacian_variance(g) for g in grays])
    motion = sg.motion_energy([cv2.resize(g, (96, 54), interpolation=cv2.INTER_AREA) for g in grays])

    feats = adapter.embed_frames(frames)
    np.save(ctx.work_dir / "feats.npy", feats)
    np.save(ctx.work_dir / "sharpness.npy", sharp)
    res = analyse(feats, sharp, cfg, stride=stride, fps=fps, frame_count=frame_count)

    vw = cfg["vlm_image_width"]
    task_picks = sg.spread_samples(0, len(frames), cfg["task_frames"])
    step_picks = [
        sorted({*sg.spread_samples(*s["samples"], cfg["frames_per_step"]), s["keySample"]}) for s in res["steps"]
    ]
    torch_free()
    vlm = adapter.write_steps(
        [_resized(frames[k], vw) for k in task_picks],
        [[_resized(frames[k], vw) for k in picks] for picks in step_picks],
        ctx.work_dir,
    )
    if "RTX 5080" not in vlm["device"]:
        raise RuntimeError(f"VLM worker ran on an unexpected device: {vlm['device']}")
    task = vlm["task"]
    steps = [
        {
            "index": s["index"],
            "start": s["start"],
            "end": s["end"],
            **text,
            "keyframe": f"keyframe-{s['index']:02d}",
            "keyframeTime": s["keyframeTime"],
        }
        for s, text in zip(res["steps"], vlm["steps"], strict=True)
    ]

    doc = {
        "fps": fps,
        "frameCount": frame_count,
        "duration": round(duration, 3),
        "task": task,
        "steps": steps,
    }
    sg.validate_steps(doc)
    signal = {
        "dt": stride / fps,
        "change": [round(float(v), 4) for v in res["change"]],
        "motion": [round(float(v), 4) for v in motion],
        "threshold": round(float(res["threshold"]), 4),
        "boundaries": res["boundaries"],
    }

    keyframes = [_resized(frames[s["keySample"]], cfg["keyframe_width"]) for s in res["steps"]]
    for s, kf in zip(steps, keyframes, strict=True):
        out.image(s["keyframe"], f"{s['keyframe']}.webp", kf, quality=80)
    thumb = keyframes[len(keyframes) // 2].copy()
    thumb.thumbnail((320, 320), Image.LANCZOS)
    out.image("thumbnail", "thumb.webp", thumb, quality=76)
    out.json(
        "steps", "steps.json", doc, description="steps with times in seconds, generated text and keyframe asset keys"
    )
    out.json("signal", "signal.json", signal, description="per-sample change signal, motion energy and boundaries")

    visualize.contact_sheet(doc, signal, keyframes, REPO_ROOT / "outputs" / "video-manual" / f"{sample.id}-sheet.jpg")
    print(f"  {sample.id}: {duration:.1f} s, {frame_count} frames, {len(steps)} steps, video crf {crf}")
    for s in steps:
        print(f"    {s['index']}. {s['start']:.1f}-{s['end']:.1f}  {s['title']['en']} / {s['title']['ja']}")
    return Result(
        data_kind="model-output",
        image_size=(width, height),
        data={
            "duration": doc["duration"],
            "fps": fps,
            "frameCount": frame_count,
            "numSteps": len(steps),
            "task": task,
            # The runner's peakVramMb only covers this process (DINOv2); the VLM runs in a child.
            "vlm": {k: vlm[k] for k in ("peakVramMb", "peakVramReservedMb", "loadSec", "generateSec")},
        },
        notes={
            "time": "all times are seconds from the start of video.mp4",
            "frames": f"video.mp4 has a constant {fps} fps; frame n (0-based) is shown during [n/fps, (n+1)/fps)",
            "steps": "start/end are half-open [start, end); steps are contiguous and cover the whole video",
            "keyframeTime": "middle of the keyframe's frame, (n + 0.5)/fps — seek here to show exactly that frame",
            "signal": f"change[k] and motion[k] belong to time k·dt (dt = {stride}/{fps} s); change is the cosine distance between the mean DINOv2 feature of the {cfg['window_sec']} s before and after that time; motion is the mean absolute grey-level difference to the previous sample (0–1)",
            "boundaries": "time is midway between the two feature samples it separates; forced = inserted only to respect the maximum step length",
            "text": "task, title and instruction are unedited output of the vision-language model",
        },
        license_notes=sample.source.get("license"),
    )
