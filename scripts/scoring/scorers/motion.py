"""Atomic CPU optical-flow motion scorer (zero run/suite state).

Computes dense Farneback optical flow on downscaled grayscale frames (~160px wide),
global/local decomposition, temporal jerk, near-static flag, and warp photometric error.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import scorer_config


def score_motion(
    video_path: Path | str,
    prompt: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    flow_width: int | None = None,
) -> dict[str, Any]:
    """Score one video for motion via CPU Farneback optical flow.

    Prompt is unused (accepted for uniform scorer interface).
    """
    _ = prompt
    path = Path(video_path)
    cfg = scorer_config("motion", config)
    fw = int(flow_width if flow_width is not None else (cfg.get("flow_width") or 160))
    near_static_thresh = float(cfg.get("near_static_p95_norm_thresh") or 0.002)

    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    ok, prev = cap.read()
    if not ok or prev is None:
        cap.release()
        raise RuntimeError(f"empty video {path}")

    h0, w0 = prev.shape[:2]
    scale = fw / float(w0)
    fh = max(8, int(round(h0 * scale)))
    diag = math.hypot(fw, fh)

    def gray_small(frame: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (fw, fh), interpolation=cv2.INTER_AREA)

    prev_g = gray_small(prev)
    mags: list[float] = []
    global_mags: list[float] = []
    local_mags: list[float] = []
    warp_errs: list[float] = []
    n_frames = 1

    grid_x, grid_y = np.meshgrid(
        np.arange(fw, dtype=np.float32), np.arange(fh, dtype=np.float32)
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            n_frames += 1
            cur_g = gray_small(frame)
            flow = cv2.calcOpticalFlowFarneback(
                prev_g,
                cur_g,
                None,
                0.5,
                3,
                15,
                3,
                5,
                1.2,
                0,
            )
            fx = flow[..., 0]
            fy = flow[..., 1]
            mag = np.sqrt(fx * fx + fy * fy)
            mags.append(float(mag.mean()))

            med_x = float(np.median(fx))
            med_y = float(np.median(fy))
            global_mags.append(math.hypot(med_x, med_y))
            res = np.sqrt((fx - med_x) ** 2 + (fy - med_y) ** 2)
            local_mags.append(float(res.mean()))

            map_x = (grid_x + fx).astype(np.float32)
            map_y = (grid_y + fy).astype(np.float32)
            warped = cv2.remap(
                prev_g,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            err = np.abs(warped.astype(np.float32) - cur_g.astype(np.float32)) / 255.0
            warp_errs.append(float(err.mean()))

            prev_g = cur_g
    finally:
        cap.release()

    if not mags:
        raise RuntimeError(f"single-frame video {path}")

    arr = np.asarray(mags, dtype=np.float64)
    garr = np.asarray(global_mags, dtype=np.float64)
    larr = np.asarray(local_mags, dtype=np.float64)
    warr = np.asarray(warp_errs, dtype=np.float64)
    jerk = np.abs(np.diff(arr)) if len(arr) > 1 else np.asarray([0.0])

    mean_mag = float(arr.mean())
    p95_mag = float(np.percentile(arr, 95))
    g_mean = float(garr.mean())
    l_mean = float(larr.mean())
    near_static = bool((p95_mag / diag) < near_static_thresh)
    wall_s = round(time.perf_counter() - t0, 3)

    return {
        "n_frames": n_frames,
        "n_pairs": len(mags),
        "width": int(w0),
        "height": int(h0),
        "flow_width": fw,
        "flow_mag_mean": mean_mag,
        "flow_mag_p95": p95_mag,
        "flow_mag_mean_norm": mean_mag / diag,
        "flow_mag_p95_norm": p95_mag / diag,
        "flow_mag_mean_per_s": mean_mag,
        "flow_std_over_time": float(arr.std(ddof=0)),
        "flow_jerk_mean": float(jerk.mean()),
        "global_mag_mean": g_mean,
        "local_mag_mean": l_mean,
        "global_frac": g_mean / (g_mean + l_mean + 1e-8),
        "near_static": near_static,
        "warp_err_mean": float(warr.mean()),
        "warp_err_p95": float(np.percentile(warr, 95)),
        "wall_s": wall_s,
    }
