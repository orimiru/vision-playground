"""Motion Coach — publishes the sample clips. No model runs here.

Pose estimation happens in the visitor's browser (MediaPipe Pose Landmarker, WebAssembly),
so this pipeline only copies the short clips prepared by `fetch_sample.py` and writes a
poster and thumbnail for each. The manifests therefore contain *no* pose data.

    uv run --with imageio-ffmpeg python pipelines/motion-coach/fetch_sample.py
    make infer DEMO=motion-coach
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
from orimiru_common.export import AssetWriter
from orimiru_common.paths import DATA_RAW
from orimiru_common.pipeline import Result, RunContext, Sample
from PIL import Image

VERSION = "1"
NEEDS_GPU = False
# Not used by this pipeline: listed so the page's provenance panel names the model that
# runs on the visitor's device. Files live in frontend/public/demos/motion-coach/models/.
MODELS = [
    {
        "name": "MediaPipe Pose Landmarker (lite / full, float16, v1)",
        "role": "pose estimation in the visitor's browser — not run by this pipeline",
        "revision": "float16/1 (2023-04-27)",
        "license": "Apache-2.0",
        "url": "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker",
    }
]

HERE = Path(__file__).parent
SPECS = json.loads((HERE / "samples.json").read_text())
SAMPLE_ORDER = [s["id"] for s in SPECS]


def list_samples() -> list[Sample]:
    return [
        Sample(
            id=s["id"],
            title=s["title"],
            source=s["source"],
            inputs=[DATA_RAW / "motion-coach" / f"{s['id']}.mp4"],
            config={"clip": s["clip"], "suggest": s["suggest"], "sha1": s["sha1"]},
            asset_license="Public domain (U.S. federal government work; excerpt re-encoded without creative changes)",
        )
        for s in SPECS
    ]


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    src = sample.inputs[0]
    cap = cv2.VideoCapture(str(src))
    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"cannot decode {src}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    height, width = frame.shape[:2]
    first = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    shutil.copyfile(src, out.file("video", "clip.mp4", description="H.264 yuv420p, no audio, faststart"))
    out.image("poster", "poster.webp", first, quality=80, description="first frame of the clip")
    thumb = first.copy()
    thumb.thumbnail((320, 320))
    out.image("thumbnail", "thumb.webp", thumb, quality=78)

    return Result(
        # The published file is unprocessed real footage; the schema has no dedicated kind
        # for "input media only", and nothing here is model output or a placeholder.
        data_kind="source-media",
        inference_mode="on-device",
        data={
            "suggest": sample.config["suggest"],
            "durationSec": round(frames / fps, 2) if fps else None,
            "fps": round(fps, 2),
        },
        image_size=(width, height),
        notes={
            "content": "Input video only. No pose, keypoints or angles are stored: they are computed live "
            "in the browser by MediaPipe Pose Landmarker.",
        },
        license_notes="Use of this U.S. government footage does not imply endorsement by the CDC or HHS.",
    )
