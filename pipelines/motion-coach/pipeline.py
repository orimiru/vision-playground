"""Motion Coach — precomputed pose tracks for the sample clips.

For each clip prepared by `fetch_sample.py`:

    frames → person box (RT-DETR) → 17 body keypoints per frame (ViTPose+ Huge)
           → light temporal smoothing → `pose.bin` (int16 [frames, 17, 3])
    frames + head keypoints → face blurred → `clip.mp4`, poster, thumbnail

The browser replays the keypoints in sync with the clip and computes angles, repetitions,
tempo, range of motion and posture shares from them. The live-camera mode of the page uses
a different, much smaller model (MediaPipe Pose Landmarker) in the visitor's browser; it is
listed in MODELS for the provenance panel but is not run here.

    uv run --with imageio-ffmpeg python pipelines/motion-coach/fetch_sample.py
    make infer DEMO=motion-coach
"""

from __future__ import annotations

import json
from pathlib import Path

import adapter
import media
import numpy as np
import postprocess
import visualize
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW, REPO_ROOT
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "2"
NEEDS_GPU = True
NEED_FREE_MB = 5000
MODELS = [
    {
        "name": adapter.POSE["name"],
        "role": "2-D body keypoints (17 points, COCO layout) for every frame of the sample clip — computed in advance",
        "revision": adapter.POSE["revision"],
        "license": "Apache-2.0",
        "url": f"https://huggingface.co/{adapter.POSE['repo']}",
    },
    {
        "name": adapter.DETECTOR["name"],
        "role": "finds the person's bounding box for the keypoint model — computed in advance",
        "revision": adapter.DETECTOR["revision"],
        "license": "Apache-2.0",
        "url": f"https://huggingface.co/{adapter.DETECTOR['repo']}",
    },
    {
        "name": "MediaPipe Pose Landmarker (lite, float16, v1)",
        "role": "live-camera mode only: runs in the visitor's browser — not run by this pipeline, not used for the sample analysis",
        "revision": "float16/1 (2023-04-27)",
        "license": "Apache-2.0",
        "url": "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker",
    },
]

HERE = Path(__file__).parent
SPECS = json.loads((HERE / "samples.json").read_text())
SAMPLE_ORDER = [s["id"] for s in SPECS]
REVIEW_DIR = REPO_ROOT / "outputs" / "motion-coach"


def list_samples() -> list[Sample]:
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source=s["source"],
            inputs=[DATA_RAW / "motion-coach" / f"{s['id']}.mp4"],
            config={
                "clip": s["clip"],
                "exercise": s["exercise"],
                "sha1": s["sha1"],
                "view": s.get("view", "front"),
                "licenseNotes": s["licenseNotes"],
            },
            asset_license=s["assetLicense"],
        )
        for s in SPECS
    ]


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    frames, fps = media.read_frames(sample.inputs[0])
    height, width = frames[0].shape[:2]

    raw, boxes = adapter.estimate(frames, ctx.device)
    kpts = postprocess.smooth_track(raw)

    # Faces are blurred in everything that is published or rendered for review.
    discs = postprocess.face_circles(raw)
    cloth = postprocess.clothing_boxes(raw, boxes)
    # wordmark first: the blur would otherwise smear its colour into the disc
    blurred = [media.blur_disc(media.remove_yellow_marks(f, *c), *d) for f, d, c in zip(frames, discs, cloth, strict=True)]

    media.encode_h264(blurred, out.file("video", "clip.mp4", description="H.264 yuv420p, no audio, faststart; face blurred, clothing wordmark removed"), fps)
    poster_i = int(sample.config["clip"].get("posterFrame", len(frames) // 3))
    poster = Image.fromarray(blurred[poster_i])
    out.image("poster", "poster.webp", poster, quality=80, description=f"frame {poster_i} of the clip, face blurred")
    thumb = poster.copy()
    thumb.thumbnail((320, 320))
    out.image("thumbnail", "thumb.webp", thumb, quality=78)
    out.array(
        "pose",
        "pose.bin",
        postprocess.quantize(kpts),
        description="int16 [frame, keypoint, (x, y, score)]; x, y in 1/8 px of the clip, score in 1/1000",
    )

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    visualize.contact_sheet(blurred, kpts, REVIEW_DIR / f"{sample.id}-pose-sheet.jpg")
    media.encode_h264(visualize.overlay_frames(blurred, kpts), REVIEW_DIR / f"{sample.id}-pose-overlay.mp4", fps, crf=28)

    score = raw[:, 5:, 2]
    return Result(
        data_kind="model-output",
        inference_mode="precomputed",
        data={
            "exercise": sample.config["exercise"],
            "view": sample.config["view"],
            "fps": round(fps, 3),
            "frameCount": len(frames),
            "durationSec": round(len(frames) / fps, 3),
            "posterFrame": poster_i,
            "keypoints": postprocess.COCO_KEYPOINTS,
            "coordScale": postprocess.COORD_SCALE,
            "scoreScale": postprocess.SCORE_SCALE,
            "faceBlurred": True,
            "wordmarkRemoved": True,
            "meanBodyScore": round(float(score.mean()), 3),
            "lowScoreShare": round(float((score < 0.5).mean()), 4),
        },
        image_size=(width, height),
        notes={
            "pose": "Model output: 17 COCO keypoints per frame from ViTPose+ Huge on the person box found by RT-DETR, "
            "then a 5-frame score-weighted moving average on x/y. 2-D image coordinates, no depth. "
            "Left/right are the person's own.",
            "derived": "Angles, repetitions, tempo, range of motion and posture shares are not stored: the browser "
            "computes them from the keypoints (interactive analysis).",
            "faceBlur": "The face is pixelated and blurred in the published clip and poster, using a disc placed from "
            "the head keypoints of every frame. The yellow wordmark printed on the shirt and shorts is painted out "
            "(colour-keyed inpainting between shoulders and knees). Pose estimation ran on the unedited frames.",
        },
        license_notes=sample.config["licenseNotes"],
    )


def _self_check() -> None:
    ids = [s["id"] for s in SPECS]
    assert len(ids) == len(set(ids)), "duplicate sample id"
    assert np.dtype(np.int16).itemsize == 2


_self_check()
