"""Pure logic for Video to Manual (numpy only, no torch) — unit-tested in tests/test_video_manual.py.

Conventions (also written to the manifest notes):

* The published video has a constant frame rate ``fps``. Frame ``n`` (0-based) is shown during
  ``[n / fps, (n + 1) / fps)`` seconds.
* Features are computed on every ``stride``-th frame ("samples"). Sample ``k`` is frame
  ``k * stride`` and its time is the *start* of that frame.
* ``change[k]`` compares the samples just before ``k`` with the samples from ``k`` on, so a
  boundary "at sample k" lies between samples ``k - 1`` and ``k``; its time is the midpoint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- time ↔ frame


def frame_time(index: int, fps: float) -> float:
    """Start time in seconds of frame `index`."""
    return index / fps


def frame_mid_time(index: int, fps: float) -> float:
    """A time safely inside frame `index` — what a player should seek to in order to show it."""
    return (index + 0.5) / fps


def time_to_frame(t: float, fps: float, frame_count: int) -> int:
    """Index of the frame shown at time `t`, clamped to the video."""
    return min(max(int(math.floor(t * fps + 1e-9)), 0), frame_count - 1)


def sample_stride(fps: float, sample_fps: float) -> int:
    return max(1, round(fps / sample_fps))


def sample_frames(frame_count: int, stride: int) -> list[int]:
    """Frame index of every sample."""
    return list(range(0, frame_count, stride))


def boundary_time(sample: int, stride: int, fps: float) -> float:
    """Time of a boundary at `sample`: midway between samples `sample - 1` and `sample`."""
    return (sample - 0.5) * stride / fps


# ---------------------------------------------------------------- change signal


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def change_signal(feats: np.ndarray, window: int) -> np.ndarray:
    """Smoothed cosine distance between "just before" and "from here on".

    feats: [n, C] one feature vector per sample. Returns [n] float32 where
    ``out[k] = 1 - cos(mean(feats[k-window:k]), mean(feats[k:k+window]))`` and ``out[0] = 0``.
    Averaging over a window ignores single odd frames (a hand passing by) while a lasting
    change of scene or activity produces a peak.
    """
    f = l2_normalize(np.asarray(feats, dtype=np.float64))
    n = len(f)
    out = np.zeros(n, dtype=np.float32)
    for k in range(1, n):
        a = f[max(0, k - window) : k].mean(0)
        b = f[k : k + window].mean(0)
        denom = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
        out[k] = max(0.0, 1.0 - float(a @ b) / denom)
    return out


def adaptive_threshold(signal: np.ndarray, k: float, floor: float) -> float:
    """median + k · MAD of the signal (robust to the peaks themselves), never below `floor`."""
    s = np.asarray(signal[1:], dtype=np.float64)
    if len(s) == 0:
        return floor
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med)))
    return max(floor, med + k * 1.4826 * mad)


@dataclass(frozen=True)
class Boundary:
    sample: int  # a new step starts at this sample
    strength: float  # change signal at the boundary
    forced: bool  # True: inserted only to keep a step under the maximum length


def _local_maxima(signal: np.ndarray) -> list[int]:
    n = len(signal)
    return [k for k in range(1, n) if signal[k] >= signal[k - 1] and (k == n - 1 or signal[k] > signal[k + 1])]


def pick_boundaries(
    signal: np.ndarray, *, min_len: int, max_len: int, threshold: float, max_steps: int | None = None
) -> list[Boundary]:
    """Choose step boundaries from the change signal. All lengths are in samples.

    1. Candidates are local maxima above `threshold`.
    2. Strongest first; a candidate is kept only if it is at least `min_len` away from the
       ends and from every boundary already kept (so no step is shorter than `min_len`).
    3. With `max_steps`, only the strongest `max_steps - 1` are kept.
    4. A step longer than `max_len` is split at the strongest point in its middle half
       (marked `forced`), repeatedly.
    """
    signal = np.asarray(signal, dtype=np.float64)
    n = len(signal)
    kept: list[int] = []
    for k in sorted((k for k in _local_maxima(signal) if signal[k] >= threshold), key=lambda k: (-signal[k], k)):
        if k < min_len or n - k < min_len:
            continue
        if all(abs(k - j) >= min_len for j in kept):
            kept.append(k)
        if max_steps is not None and len(kept) >= max_steps - 1:
            break
    forced: set[int] = set()
    while True:
        edges = [0, *sorted(kept), n]
        split = None
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            if b - a > max_len and b - a >= 2 * min_len:
                # keep forced cuts away from the ends, so a long step is not "split" into
                # itself plus a sliver
                edge = max(min_len, (b - a) // 4)
                lo, hi = a + edge, b - edge
                split = lo + int(np.argmax(signal[lo : hi + 1]))
                break
        if split is None:
            break
        kept.append(split)
        forced.add(split)
    return [Boundary(k, float(signal[k]), k in forced) for k in sorted(kept)]


def segments_from_boundaries(boundaries: list[int], n: int) -> list[tuple[int, int]]:
    """Half-open sample ranges [start, end) of the steps."""
    edges = [0, *boundaries, n]
    return list(zip(edges[:-1], edges[1:], strict=True))


# ---------------------------------------------------------------- keyframes


def select_keyframe(
    feats: np.ndarray, sharpness: np.ndarray, start: int, end: int, *, margin_frac: float = 0.15
) -> int:
    """Sample index of the keyframe of step [start, end): representative AND sharp.

    Among the samples of the step (minus a margin at both ends, where the previous/next
    activity bleeds in), drop the ones that look unlike the rest of the step (similarity to
    the step's mean feature more than 3 robust standard deviations below the median), then
    take the sharpest of what is left (variance of the Laplacian).
    """
    margin = int((end - start) * margin_frac)
    lo, hi = start + margin, end - margin
    if hi - lo < 1:
        lo, hi = start, end
    f = l2_normalize(np.asarray(feats[lo:hi], dtype=np.float64))
    sim = f @ l2_normalize(f.mean(0))
    med = float(np.median(sim))
    spread = 1.4826 * float(np.median(np.abs(sim - med)))
    ok = np.flatnonzero(sim >= med - 3.0 * spread - 1e-9)
    best = ok[int(np.argmax(np.asarray(sharpness[lo:hi])[ok]))]
    return lo + int(best)


def diverse_samples(feats: np.ndarray, start: int, end: int, count: int) -> list[int]:
    """Up to `count` samples of [start, end) that look as different from each other as
    possible, in time order — so the frames shown for a step cover its distinct moments
    (hand in, tool applied, part removed, result) instead of near-duplicates.

    Farthest-point sampling on cosine distance, seeded with the first and the last sample
    of the range (the state before and after the step).
    """
    n = end - start
    if n <= count:
        return list(range(start, end))
    f = l2_normalize(np.asarray(feats[start:end], dtype=np.float64))
    chosen = [0, n - 1] if count >= 2 else [n // 2]
    dist = np.min(1.0 - f @ f[chosen].T, axis=1)
    while len(chosen) < count:
        k = int(np.argmax(dist))
        chosen.append(k)
        dist = np.minimum(dist, 1.0 - f @ f[k])
    return [start + k for k in sorted(chosen)]


def snap_boundary(signal: np.ndarray, sample: int, radius: int, lo: int, hi: int) -> int:
    """Move a coarse boundary to the strongest change within `radius` samples, staying
    inside (lo, hi) so neighbouring boundaries keep their order. Ties keep the nearest."""
    a, b = max(lo + 1, sample - radius), min(hi - 1, sample + radius)
    if a > b:
        return min(max(sample, lo + 1), max(lo + 1, hi - 1))
    cand = range(a, b + 1)
    return max(cand, key=lambda k: (float(signal[k]), -abs(k - sample)))


def hard_cuts(signal: np.ndarray, threshold: float, min_gap: int) -> list[int]:
    """Samples where the picture changes abruptly (camera cut / new view): local maxima of
    the change signal above `threshold`, strongest first, at least `min_gap` apart."""
    kept: list[int] = []
    for k in sorted((k for k in _local_maxima(signal) if signal[k] >= threshold), key=lambda k: (-signal[k], k)):
        if all(abs(k - j) >= min_gap for j in kept):
            kept.append(k)
    return sorted(kept)


def spread_samples(start: int, end: int, count: int) -> list[int]:
    """`count` samples spread evenly inside [start, end) (centres of equal slices), in order."""
    n = end - start
    picks = sorted({start + min(n - 1, int((i + 0.5) * n / count)) for i in range(count)})
    return picks


def laplacian_variance(gray: np.ndarray) -> float:
    """Sharpness of a grayscale image: variance of a 4-neighbour Laplacian (higher = sharper)."""
    g = np.asarray(gray, dtype=np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def motion_energy(grays: list[np.ndarray]) -> np.ndarray:
    """Mean absolute difference between consecutive (small, grayscale) samples, in [0, 1]."""
    out = np.zeros(len(grays), dtype=np.float32)
    for k in range(1, len(grays)):
        out[k] = float(np.abs(grays[k].astype(np.float32) - grays[k - 1].astype(np.float32)).mean()) / 255.0
    return out


# ---------------------------------------------------------------- output validation


def validate_steps(doc: dict) -> None:
    """Raise ValueError unless `doc` is a well-formed steps file (see pipeline.py for the format)."""
    duration, fps = doc.get("duration"), doc.get("fps")
    if not (isinstance(duration, int | float) and duration > 0 and isinstance(fps, int | float) and fps > 0):
        raise ValueError("duration and fps must be positive numbers")
    for key in ("ja", "en"):
        if not str(doc.get("task", {}).get(key, "")).strip():
            raise ValueError(f"task.{key} is empty")
    steps = doc.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("steps must be a non-empty list")
    prev_end = 0.0
    for i, s in enumerate(steps):
        if s.get("index") != i + 1:
            raise ValueError(f"step {i}: index must be {i + 1}")
        if abs(s["start"] - prev_end) > 1e-6:
            raise ValueError(f"step {i + 1}: starts at {s['start']}, previous step ended at {prev_end}")
        if not s["end"] > s["start"]:
            raise ValueError(f"step {i + 1}: end must be after start")
        if not (s["start"] <= s["keyframeTime"] < s["end"]):
            raise ValueError(f"step {i + 1}: keyframeTime outside the step")
        for field in ("title", "instruction"):
            for key in ("ja", "en"):
                if not str(s.get(field, {}).get(key, "")).strip():
                    raise ValueError(f"step {i + 1}: {field}.{key} is empty")
        for key in ("ja", "en"):
            tools = s.get("tools", {}).get(key)
            if not isinstance(tools, list) or not all(isinstance(t, str) and t.strip() for t in tools):
                raise ValueError(f"step {i + 1}: tools.{key} must be a list of non-empty strings")
            if not isinstance(s.get("check", {}).get(key), str):
                raise ValueError(f"step {i + 1}: check.{key} must be a string (may be empty)")
        if bool(s["check"]["ja"].strip()) != bool(s["check"]["en"].strip()) or len(s["tools"]["ja"]) != len(
            s["tools"]["en"]
        ):
            raise ValueError(f"step {i + 1}: Japanese and English differ in tools/check")
        if not str(s.get("keyframe", "")).strip():
            raise ValueError(f"step {i + 1}: keyframe asset key missing")
        prev_end = s["end"]
    if abs(prev_end - duration) > 1e-6:
        raise ValueError(f"last step ends at {prev_end}, video lasts {duration}")
