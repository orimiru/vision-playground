"""Model access for Motion Coach: person detection (RT-DETR) + 2-D keypoints (ViTPose+).

Everything model-specific stays in this file; the pipeline only sees
`estimate(frames) -> (keypoints [T, 17, 3], boxes [T, 4])` in pixel coordinates.
Must be called inside the project's GPU lock (the runner does that for NEEDS_GPU pipelines).
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from postprocess import expand_box, fill_missing_boxes, pick_person

DETECTOR = {
    "name": "RT-DETR R50vd (COCO + Objects365)",
    "repo": "PekingU/rtdetr_r50vd_coco_o365",
    "revision": "457857cec8ac28ddede40ecee9eed2beca321af8",
}
POSE = {
    "name": "ViTPose+ Huge",
    "repo": "usyd-community/vitpose-plus-huge",
    "revision": "9f36d7aec1800d23e97f10c2e74393aee92aa53f",
}
PERSON_LABEL = 0  # COCO "person" in RT-DETR's label map
COCO_HEAD = 0  # ViTPose+ has one decoder per training dataset; 0 = COCO (17 body keypoints)
DETECT_EVERY = 3  # the person moves little between frames; boxes in between are reused


def estimate(frames: list[np.ndarray], device: str, batch: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """frames: RGB uint8 [H, W, 3]. Returns keypoints [T, 17, 3] (x, y, score) and boxes [T, 4] (xyxy)."""
    from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation

    height, width = frames[0].shape[:2]
    dtype = torch.float16 if device == "cuda" else torch.float32

    det_proc = AutoProcessor.from_pretrained(DETECTOR["repo"], revision=DETECTOR["revision"])
    det = RTDetrForObjectDetection.from_pretrained(DETECTOR["repo"], revision=DETECTOR["revision"], torch_dtype=dtype).to(device).eval()
    picked: list[np.ndarray | None] = [None] * len(frames)
    previous: np.ndarray | None = None
    with torch.inference_mode():
        for i in range(0, len(frames), DETECT_EVERY):
            inputs = det_proc(images=Image.fromarray(frames[i]), return_tensors="pt").to(device)
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
            out = det(**inputs)
            res = det_proc.post_process_object_detection(out, target_sizes=torch.tensor([(height, width)]), threshold=0.4)[0]
            keep = res["labels"] == PERSON_LABEL
            boxes = res["boxes"][keep].float().cpu().numpy()
            scores = res["scores"][keep].float().cpu().numpy()
            j = pick_person(boxes, scores, previous)
            if j is not None:
                previous = boxes[j]
                picked[i] = boxes[j]
    del det
    if device == "cuda":
        torch.cuda.empty_cache()
    boxes_xyxy = np.stack([expand_box(b, width, height) for b in fill_missing_boxes(picked)])

    pose_proc = AutoProcessor.from_pretrained(POSE["repo"], revision=POSE["revision"])
    pose = VitPoseForPoseEstimation.from_pretrained(POSE["repo"], revision=POSE["revision"], torch_dtype=dtype).to(device).eval()
    kpts = np.zeros((len(frames), 17, 3), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, len(frames), batch):
            chunk = range(s, min(len(frames), s + batch))
            images = [Image.fromarray(frames[i]) for i in chunk]
            # the processor wants COCO boxes: (x, y, w, h), one list per image
            xywh = [[[b[0], b[1], b[2] - b[0], b[3] - b[1]]] for b in (boxes_xyxy[i] for i in chunk)]
            inputs = pose_proc(images, boxes=xywh, return_tensors="pt").to(device)
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
            out = pose(**inputs, dataset_index=torch.full((len(images),), COCO_HEAD, device=device))
            out.heatmaps = out.heatmaps.float()  # the post-processing (scipy) does not take half floats
            results = pose_proc.post_process_pose_estimation(out, boxes=xywh)
            for i, r in zip(chunk, results, strict=True):
                kpts[i, :, :2] = r[0]["keypoints"].float().cpu().numpy()
                kpts[i, :, 2] = r[0]["scores"].float().cpu().numpy()
    del pose
    if device == "cuda":
        torch.cuda.empty_cache()
    return kpts, boxes_xyxy
