"""Video to Manual — offline pipeline.

source video (no audio kept) → constant-frame-rate web video → 2 frames/s → DINOv2 feature
per frame (change signal, hard cuts, frame choice) → vision-language model, five stages
(manual.py): it *watches* the video in windows of a few seconds and notes what the hands
do, groups the windows into steps, then writes each step (title, instruction, tools,
check) from frames of that step, and finally translates the manual into Japanese →
steps.json + notes.json + signal.json + keyframes.

Nothing in the generated text is edited by hand: every published sentence is a model
reply (data/intermediate/video-manual/<sample>/vlm-transcript.json keeps all prompts and
replies). reference/<sample>.json is a procedure written by a reviewer from contact sheets
and reference/<sample>.review.json their verdict per generated step; both are used only
to report quality, never as model input.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import adapter
import cv2
import manual as mn
import media
import numpy as np
import segment as sg
import visualize
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "2"
NEEDS_GPU = True
NEED_FREE_MB = 12000
MODELS = [adapter.DINO, adapter.VLM]

HERE = Path(__file__).parent
SAMPLES = json.loads((HERE / "samples.json").read_text())
SAMPLE_ORDER = [s["id"] for s in SAMPLES]
CONFIG = {
    "width": 640,  # published video
    "analysis_width": 1280,  # master the models see (same frames as the published video, more detail)
    "max_video_bytes": 2_400_000,
    "sample_fps": 2.0,  # frames per second that get a feature vector
    "window_sec": 1.5,  # smoothing window on each side of a point of the change signal
    "threshold_k": 2.0,  # chart threshold = median + k · MAD of the change signal …
    "threshold_floor": 0.03,  # … but never below this cosine distance
    "cut_threshold": 0.2,  # change above this is a hard cut (new camera view): windows never straddle one
    "observe_sec": 4.0,  # length of one observation window
    "observe_min_sec": 2.0,
    "observe_frames": 5,  # frames shown per observation window
    "min_steps": 3,  # at least this many steps, and at least one per `windows_per_step_max` windows
    "windows_per_step_max": 4,
    "max_steps": 8,
    "snap_sec": 1.5,  # a step boundary moves to the strongest change within this distance
    "task_frames": 8,  # frames spread over the whole video for the manual's title
    "frames_per_step": 8,  # most different frames of a step shown when it is written
    "vlm_image_width": 1024,
    "keyframe_width": 480,
    "notes_chunk": 8,
}


def list_samples() -> list[Sample]:
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source=s["source"],
            inputs=[DATA_RAW / "video-manual" / s["file"]],
            config=CONFIG
            | {"clips": s["clips"], "fps": s["fps"], "crop": s.get("crop"), "masks": s.get("masks", [])}
            | s.get("config", {}),
            asset_license=s["assetLicense"],
        )
        for s in SAMPLES
    ]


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


def _even(a: int, b: int, count: int) -> list[int]:
    """Up to `count` samples of [a, b) including the first and the last, evenly spaced."""
    n = b - a
    return sorted({a + round(i * (n - 1) / max(1, count - 1)) for i in range(min(count, n))})


def text_hash(task: dict, steps: list[dict]) -> str:
    """Identifies one generated manual, so a review can never be attached to different text."""
    payload = [task, [[s["title"], s["instruction"], s["tools"], s["check"]] for s in steps]]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def load_review(sample_id: str, digest: str, count: int) -> dict | None:
    """The reviewer's verdicts for exactly this text, or None (stale reviews are ignored)."""
    path = HERE / "reference" / f"{sample_id}.review.json"
    if not path.exists():
        return None
    review = json.loads(path.read_text())
    verdicts = [s["verdict"] for s in review["steps"]]
    if review["textHash"] != digest or len(verdicts) != count:
        print(f"  {sample_id}: review is for other text ({review['textHash']} ≠ {digest}) — not published")
        return None
    if any(v not in ("right", "partly", "wrong") for v in verdicts):
        raise ValueError(f"{path}: verdicts must be right / partly / wrong")
    return {
        "verdicts": verdicts,
        "right": verdicts.count("right"),
        "partly": verdicts.count("partly"),
        "wrong": verdicts.count("wrong"),
        "reviewedOn": review["reviewedOn"],
        "method": review["method"],
    }


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    cfg = sample.config
    fps = int(cfg["fps"])
    master = ctx.work_dir / "master.mp4"
    media.make_master(
        sample.inputs[0],
        master,
        clips=cfg["clips"],
        width=cfg["analysis_width"],
        fps=fps,
        crop=cfg["crop"],
        masks=cfg["masks"],
    )
    stride = sg.sample_stride(fps, cfg["sample_fps"])
    per_sec = fps / stride
    frames, frame_count = media.read_frames(master, stride)
    n = len(frames)
    width = cfg["width"]
    height = 2 * round(frames[0].shape[0] * width / frames[0].shape[1] / 2)  # ffmpeg's scale=width:-2
    duration = frame_count / fps

    video_path = out.file("video", "video.mp4", description=f"H.264, {fps} fps constant, no audio")
    crf = media.encode_web(master, video_path, fps=fps, width=cfg["width"], max_bytes=cfg["max_video_bytes"])
    if media.count_frames(video_path) != frame_count:
        raise RuntimeError("published video and analysed video differ in frame count")

    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    sharp = np.array([sg.laplacian_variance(g) for g in grays])
    motion = sg.motion_energy([cv2.resize(g, (96, 54), interpolation=cv2.INTER_AREA) for g in grays])
    feats = adapter.embed_frames(frames)
    change = sg.change_signal(feats, window=max(1, round(cfg["window_sec"] * per_sec)))
    threshold = sg.adaptive_threshold(change, cfg["threshold_k"], cfg["threshold_floor"])
    torch_free()

    # ---- frames for the vision-language model (what it sees is exactly these files)
    img_dir = ctx.work_dir / "vlm"
    if img_dir.exists():
        for p in img_dir.iterdir():
            p.unlink()
    img_dir.mkdir(exist_ok=True)
    paths = []
    for k, f in enumerate(frames):
        paths.append(img_dir / f"f-{k:04d}.png")
        _resized(f, cfg["vlm_image_width"]).save(paths[-1])

    min_w = max(1, round(cfg["observe_min_sec"] * per_sec))
    cuts = sg.hard_cuts(change, cfg["cut_threshold"], min_w)
    windows = mn.split_windows(n, cuts, target=round(cfg["observe_sec"] * per_sec), minimum=min_w)
    win_times = [(a * stride / fps, min(duration, b * stride / fps)) for a, b in windows]

    with adapter.Vlm(ctx.work_dir) as vlm:
        # 0. scene: names of the things that appear (used when the steps are written)
        task_picks = sg.spread_samples(0, n, cfg["task_frames"])
        scene = mn.parse_scene(
            vlm.ask([paths[k] for k in task_picks], mn.SCENE_PROMPT.format(n=len(task_picks)), 400, stage="scene")
        )

        # 1. observe: each window on its own, so one misreading cannot spread to the next
        observations: list[dict] = []
        for (a, b), (t0, t1) in zip(windows, win_times, strict=True):
            picks = _even(a, b, cfg["observe_frames"])
            prompt = mn.OBSERVE_PROMPT.format(n=len(picks), span=max(1, round(t1 - t0)))
            observations.append(mn.parse_observation(vlm.ask([paths[k] for k in picks], prompt, 220, stage="observe")))
        log = mn.observation_log(observations, win_times)

        # 2. task title
        reply = vlm.ask(
            [paths[k] for k in task_picks], mn.TASK_PROMPT.format(n=len(task_picks), log=log), 80, stage="task"
        )
        task_en = mn.required(mn.extract_json(reply), "task").rstrip(".")

        # 3. plan: group windows into steps (text only)
        prompt = mn.PLAN_PROMPT.format(
            task=task_en,
            count=len(windows),
            log=log,
            min_steps=min(cfg["max_steps"], max(cfg["min_steps"], len(windows) // cfg["windows_per_step_max"])),
            max_steps=cfg["max_steps"],
        )
        plan_reply = vlm.ask([], prompt, 900, stage="plan")
        plan = mn.repair_plan(mn.extract_json(plan_reply).get("steps"), len(windows), cfg["max_steps"])
        plan = mn.merge_idle_steps(plan, [o["working"] for o in observations])

        # boundaries: window edges, moved to the strongest change nearby
        radius = round(cfg["snap_sec"] * per_sec)
        bounds: list[int] = []
        for first, _, _ in plan[1:]:
            coarse = windows[first][0]
            lo = bounds[-1] if bounds else 0
            bounds.append(sg.snap_boundary(change, coarse, radius, lo + min_w - 1, n - min_w + 1))
        segs = sg.segments_from_boundaries(bounds, n)
        times = [0.0, *(sg.boundary_time(b, stride, fps) for b in bounds), duration]

        # 4. write each step from its own frames
        whats = [w for _, _, w in plan]
        steps_en: list[dict] = []
        step_picks: list[list[int]] = []
        for i, ((a, b), (first, last, _)) in enumerate(zip(segs, plan, strict=True)):
            picks = sg.diverse_samples(feats, a, b, cfg["frames_per_step"])
            step_picks.append(picks)
            notes = " ".join(f"({j - first + 1}) {observations[j]['action']}" for j in range(first, last))
            prompt = mn.WRITE_PROMPT.format(
                task=task_en,
                outline=mn.outline(whats, i),
                items="; ".join(scene["items"]) or "(not listed)",
                n=len(picks),
                index=i + 1,
                seconds=round(times[i + 1] - times[i]),
                notes=notes,
            )
            steps_en.append(mn.parse_step(vlm.ask([paths[k] for k in picks], prompt, 320, stage="write")))

        # 5. Japanese: the whole manual in one call (consistent terms); step by step if that reply is malformed
        english = {"task": task_en, "steps": steps_en}
        try:
            reply = vlm.ask(
                [], mn.JAPANESE_PROMPT.format(manual=mn.english_manual_json(task_en, steps_en)), 2400, stage="japanese"
            )
            japanese = mn.parse_japanese(reply, english)
        except ValueError as e:
            print(f"  {sample.id}: whole-manual translation rejected ({e}); translating step by step")
            japanese = {"task": "", "steps": []}
            for s in steps_en:
                one = {"task": task_en, "steps": [s]}
                reply = vlm.ask(
                    [],
                    mn.JAPANESE_PROMPT.format(manual=mn.english_manual_json(task_en, [s])),
                    600,
                    stage="japanese-step",
                )
                got = mn.parse_japanese(reply, one)
                japanese["task"] = japanese["task"] or got["task"]
                japanese["steps"].append(got["steps"][0])

        # 6. the observation notes in Japanese (shown as "what the AI saw")
        gloss = mn.glossary(english, japanese)
        notes_ja: list[str] = []
        for i in range(0, len(observations), cfg["notes_chunk"]):
            chunk = [o["action"] for o in observations[i : i + cfg["notes_chunk"]]]
            listed = "\n".join(f"{j + 1}. {a}" for j, a in enumerate(chunk))
            reply = vlm.ask(
                [],
                mn.JAPANESE_NOTES_PROMPT.format(glossary=gloss, count=len(chunk), notes=listed),
                900,
                stage="japanese-notes",
            )
            notes_ja += mn.parse_notes(reply, len(chunk))

    if vlm.device not in (None, "cuda"):
        raise RuntimeError(f"VLM worker ran on an unexpected device: {vlm.device}")
    stats_path = ctx.work_dir / "vlm-stats.json"
    if "peakVramMb" in vlm.stats and vlm.stats["cachedCalls"] == 0:
        stats_path.write_text(json.dumps(vlm.stats))  # a complete, uncached run: keep its measurements
    measured = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    (ctx.work_dir / "vlm-transcript.json").write_text(json.dumps(vlm.transcript, ensure_ascii=False, indent=1))

    task = {"en": task_en, "ja": japanese["task"]}
    steps = []
    for i, ((a, b), en, ja) in enumerate(zip(segs, steps_en, japanese["steps"], strict=True)):
        key = sg.select_keyframe(feats, sharp, a, b)
        steps.append(
            {
                "index": i + 1,
                "start": round(times[i], 3),
                "end": round(times[i + 1], 3),
                "title": {"en": en["title"], "ja": ja["title"]},
                "instruction": {"en": en["instruction"], "ja": ja["instruction"]},
                "tools": {"en": en["tools"], "ja": ja["tools"]},
                "check": {"en": en["check"], "ja": ja["check"]},
                "keyframe": f"keyframe-{i + 1:02d}",
                "keyframeTime": round(sg.frame_mid_time(key * stride, fps), 3),
                "_keySample": key,
            }
        )
    digest = text_hash(task, steps)
    review = load_review(sample.id, digest, len(steps))
    key_samples = [s.pop("_keySample") for s in steps]
    if review:
        for s, v in zip(steps, review["verdicts"], strict=True):
            s["review"] = v

    doc = {
        "fps": fps,
        "frameCount": frame_count,
        "duration": round(duration, 3),
        "task": task,
        "textHash": digest,
        "steps": steps,
    }
    if review:
        doc["review"] = {k: review[k] for k in ("right", "partly", "wrong", "reviewedOn", "method")}
    sg.validate_steps(doc)
    signal = {
        "dt": stride / fps,
        "change": [round(float(v), 4) for v in change],
        "motion": [round(float(v), 4) for v in motion],
        "threshold": round(float(threshold), 4),
        "boundaries": [
            {
                "time": round(sg.boundary_time(b, stride, fps), 3),
                "strength": round(float(change[b]), 4),
                "forced": False,
            }
            for b in bounds
        ],
    }
    notes_doc = {
        "framesPerNote": cfg["observe_frames"],
        "notes": [
            {"start": round(t0, 3), "end": round(t1, 3), "text": {"en": o["action"], "ja": ja}}
            for (t0, t1), o, ja in zip(win_times, observations, notes_ja, strict=True)
        ],
    }

    keyframes = [_resized(frames[k], cfg["keyframe_width"]) for k in key_samples]
    for s, kf in zip(steps, keyframes, strict=True):
        out.image(s["keyframe"], f"{s['keyframe']}.webp", kf, quality=80)
    thumb = keyframes[len(keyframes) // 2].copy()
    thumb.thumbnail((320, 320), Image.LANCZOS)
    out.image("thumbnail", "thumb.webp", thumb, quality=76)
    out.json(
        "steps",
        "steps.json",
        doc,
        description="steps with times in seconds, generated text (title, instruction, tools, check), keyframe asset keys and the reviewer's verdicts",
    )
    out.json(
        "notes",
        "notes.json",
        notes_doc,
        description="the model's observation per window of a few seconds (raw model output and its Japanese translation)",
    )
    out.json("signal", "signal.json", signal, description="per-sample change signal, motion energy and step boundaries")

    sheet_dir = REPO_ROOT / "outputs" / "video-manual"
    visualize.contact_sheet(doc, signal, keyframes, sheet_dir / f"{sample.id}-sheet.jpg")
    visualize.evidence_sheet(
        doc,
        [[_resized(frames[k], 200) for k in picks] for picks in step_picks],
        sheet_dir / f"{sample.id}-evidence.jpg",
    )
    (sheet_dir / f"{sample.id}-log.txt").write_text(
        f"task: {task_en}\nscene: {scene}\n\nobservations\n{log}\n\nplan reply\n{plan_reply}\n\nplan used\n"
        + "\n".join(f"{i + 1}. windows {a + 1}-{b}: {w}" for i, (a, b, w) in enumerate(plan))
        + "\n\nnotes (ja)\n"
        + "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(notes_ja))
        + "\n"
    )
    print(
        f"  {sample.id}: {duration:.1f} s, {frame_count} frames, {len(windows)} windows, {len(steps)} steps, video crf {crf}, text {digest}"
    )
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
            "numObservations": len(windows),
            "task": task,
            "textHash": digest,
            "review": doc.get("review"),
            "inputs": {
                "audio": "none (the audio track is removed before analysis)",
                "subtitles": "none (the clip has no captions; regions masked in the source are listed under masks)",
                "masks": cfg["masks"],
                "crop": cfg["crop"],
                "clips": cfg["clips"],
            },
            # The runner's peakVramMb only covers this process (DINOv2); the VLM runs in a child.
            "vlm": {
                "calls": vlm.stats["calls"],
                **{
                    k: measured[k]
                    for k in ("peakVramMb", "peakVramReservedMb", "loadSec", "generateSec")
                    if k in measured
                },
            },
        },
        notes={
            "time": "all times are seconds from the start of video.mp4",
            "frames": f"video.mp4 has a constant {fps} fps; frame n (0-based) is shown during [n/fps, (n+1)/fps)",
            "steps": "start/end are half-open [start, end); steps are contiguous and cover the whole video",
            "keyframeTime": "middle of the keyframe's frame, (n + 0.5)/fps — seek here to show exactly that frame",
            "signal": f"change[k] and motion[k] belong to time k·dt (dt = {stride}/{fps} s); change is the cosine distance between the mean DINOv2 feature of the {cfg['window_sec']} s before and after that time; motion is the mean absolute grey-level difference to the previous sample (0–1)",
            "boundaries": f"a step starts where the vision-language model's plan starts it (window edge), moved to the strongest change within {cfg['snap_sec']} s; time is midway between the two feature samples it separates",
            "notes": "notes.json: one model observation per window [start, end) in seconds",
            "text": "task, title, instruction, tools, check and the notes are unedited output of the vision-language model, written from frames only (no audio, no subtitles); Japanese is the same model's translation of its English",
            "review": "steps[].review and review counts are a reviewer's judgement against a reference procedure (manual annotation, not model output); absent when the text has not been reviewed",
        },
        license_notes=sample.source.get("license"),
    )
