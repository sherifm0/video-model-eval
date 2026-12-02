"""Atomic per-video flicker & artifact scorer (zero run/suite state).

Takes only a video file and optional config. Returns brightness flicker,
chroma-blob, stripe, and noise metrics plus optional locked-calibration z-score.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import REPO_ROOT, scorer_config
from .frames import ffprobe_ok, read_all_frames

_SCORING_DIR = str(REPO_ROOT / "scripts" / "scoring")
if _SCORING_DIR not in sys.path:
    sys.path.insert(0, _SCORING_DIR)
import detect_chroma_blobs as chroma  # noqa: E402


def brightness_series(frames: list[np.ndarray]) -> np.ndarray:
    """Mean grayscale luma (0..255) per frame."""
    vals = [
        float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean())
        for f in frames
    ]
    return np.asarray(vals, dtype=np.float64)


def flicker_from_brightness(series: np.ndarray) -> tuple[float, float]:
    """Return (flicker_mean, flicker_max) = mean & max |Δ mean_luma| between adjacent frames."""
    if series.size < 2:
        return 0.0, 0.0
    diffs = np.abs(np.diff(series))
    return float(diffs.mean()), float(diffs.max())


def chroma_scores(
    frames: list[np.ndarray],
    *,
    strict: bool,
    stride: int = 2,
) -> dict[str, Any]:
    if strict:
        sat = chroma.STRICT_SAT_THRESH
        imb = chroma.STRICT_IMBALANCE_THRESH
        val = chroma.STRICT_VAL_THRESH
        frame_thresh = chroma.STRICT_FRAME_THRESH
        area = chroma.STRICT_MIN_BLOB_AREA
    else:
        sat = chroma.DEFAULT_SAT_THRESH
        imb = chroma.DEFAULT_IMBALANCE_THRESH
        val = chroma.DEFAULT_VAL_THRESH
        frame_thresh = chroma.DEFAULT_FRAME_THRESH
        area = chroma.DEFAULT_MIN_BLOB_AREA
    blur = chroma.DEFAULT_BLUR_KSIZE

    fractions: list[float] = []
    over = 0
    for i, frame in enumerate(frames):
        if i % stride != 0:
            continue
        mask = chroma.blob_mask(
            frame,
            sat_thresh=sat,
            imbalance_thresh=imb,
            val_thresh=val,
            blur_ksize=blur,
            min_blob_area=area,
        )
        frac = float(mask.mean()) if mask.size else 0.0
        fractions.append(frac)
        if frac >= frame_thresh:
            over += 1
    if not fractions:
        return {"mean": 0.0, "max": 0.0, "frames_over": 0, "flag": False}
    arr = np.asarray(fractions, dtype=np.float64)
    mean_f = float(arr.mean())
    max_f = float(arr.max())
    summary = {
        "mean_blob_pixel_fraction": mean_f,
        "max_blob_pixel_fraction": max_f,
        "frames_over_threshold": over,
    }
    failed, _ = chroma.gate_failed(summary, frame_thresh=frame_thresh, max_mean=None)
    return {
        "mean": mean_f,
        "max": max_f,
        "frames_over": over,
        "flag": bool(failed),
    }


def stripe_score_frame(gray: np.ndarray) -> float:
    """High-frequency banding score on row/column mean profiles + 8-px blockiness."""
    g = gray.astype(np.float64)
    scores: list[float] = []

    for profile in (g.mean(axis=0), g.mean(axis=1)):
        n = profile.size
        if n < 16:
            continue
        centered = profile - profile.mean()
        mag = np.abs(np.fft.rfft(centered))
        freqs = np.fft.rfftfreq(n)
        hf = mag[(freqs >= (1.0 / 16.0)) & (freqs <= 0.5)]
        lf = mag[(freqs > 0) & (freqs < (1.0 / 32.0))]
        if hf.size == 0:
            continue
        lf_e = float(lf.mean()) + 1e-6 if lf.size else 1e-6
        scores.append(float(hf.mean() / lf_e))

    for axis in (1, 0):
        diffs = np.abs(np.diff(g, axis=axis))
        length = diffs.shape[axis]
        boundary_idx = list(range(7, length, 8))
        non_idx = [i for i in range(length) if (i % 8) != 7]
        if not boundary_idx or not non_idx:
            continue
        if axis == 1:
            b = float(diffs[:, boundary_idx].mean())
            nb = float(diffs[:, non_idx].mean()) + 1e-6
        else:
            b = float(diffs[boundary_idx, :].mean())
            nb = float(diffs[non_idx, :].mean()) + 1e-6
        scores.append(b / nb)

    return max(scores) if scores else 0.0


def noise_score_frame(gray: np.ndarray) -> float:
    """Mean abs residual vs mild Gaussian denoise (high-frequency energy)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    resid = np.abs(gray.astype(np.float64) - blur.astype(np.float64))
    return float(resid.mean())


def stripe_and_noise(frames: list[np.ndarray], *, stride: int = 2) -> tuple[float, float]:
    stripe_vals: list[float] = []
    noise_vals: list[float] = []
    for i, frame in enumerate(frames):
        if i % stride != 0:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        stripe_vals.append(stripe_score_frame(gray))
        noise_vals.append(noise_score_frame(gray))
    if not stripe_vals:
        return 0.0, 0.0
    return float(np.mean(stripe_vals)), float(np.mean(noise_vals))


def robust_mad_z(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (robust_z, median, mad) with 1.4826 scaling."""
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad
    if scale < 1e-9:
        z = np.zeros_like(arr, dtype=np.float64)
    else:
        z = (arr - med) / scale
    return z, med, mad


def apply_flicker_calibration(
    flicker_max: float,
    calibration: dict[str, Any],
) -> dict[str, Any]:
    """Apply a locked median/MAD/threshold calibration to a single flicker_max value."""
    med = float(calibration["median"])
    mad = float(calibration["mad"])
    thresh = float(calibration["threshold"])
    scale = 1.4826 * mad if mad > 0 else 1.0
    z = (float(flicker_max) - med) / scale
    return {
        "flicker_mad_z": float(z),
        "flicker_flag": bool(flicker_max > thresh),
        "flicker_threshold_used": thresh,
        "flicker_median": med,
        "flicker_mad": mad,
        "calib_set": str(calibration.get("calib_set") or "locked"),
    }


def score_flicker(
    video_path: Path | str,
    prompt: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    expected_frames: int | None = None,
    expected_size: tuple[int, int] | None = None,
    calibration: dict[str, Any] | None = None,
    return_frames: bool = False,
) -> dict[str, Any]:
    """Score one video for readability, brightness flicker, chroma blobs, stripe, and noise.

    Prompt is unused (accepted for uniform scorer interface).
    If `calibration` is provided (e.g. locked median/mad/threshold dict), computes
    `flicker_mad_z` and `flicker_flag` immediately on this single clip.
    """
    _ = prompt
    path = Path(video_path)
    cfg = scorer_config("flicker", config)
    stride = int(cfg.get("artifact_stride") or 2)

    out: dict[str, Any] = {
        "frame_count": 0,
        "width": 0,
        "height": 0,
        "bad_output": False,
        "bad_output_reason": "",
        "flicker_mean": None,
        "flicker_max": None,
        "flicker_mad_z": None,
        "flicker_flag": False,
        "chroma_default_mean": None,
        "chroma_default_max": None,
        "chroma_default_frames_over": None,
        "chroma_default_flag": False,
        "chroma_strict_mean": None,
        "chroma_strict_max": None,
        "chroma_strict_frames_over": None,
        "chroma_strict_flag": False,
        "stripe_score": None,
        "noise_score": None,
        "notes": "",
    }

    fp_ok, fp_reason = ffprobe_ok(path)
    frames, width, height, cv_err = read_all_frames(path)
    reasons: list[str] = []
    if not fp_ok:
        reasons.append(fp_reason)
    if cv_err:
        reasons.append(cv_err)
    out["frame_count"] = len(frames)
    out["width"] = width
    out["height"] = height

    if reasons:
        out["bad_output"] = True
        out["bad_output_reason"] = ";".join(reasons)
        if return_frames:
            out["_frames"] = frames
        return out

    notes: list[str] = []
    if expected_frames is not None and len(frames) != expected_frames:
        notes.append(f"frame_count={len(frames)}!=expected_{expected_frames}")
    if expected_size is not None and (width, height) != expected_size:
        notes.append(
            f"size={width}x{height}!=expected_{expected_size[0]}x{expected_size[1]}"
        )
    out["notes"] = ";".join(notes)

    bri = brightness_series(frames)
    f_mean, f_max = flicker_from_brightness(bri)
    out["flicker_mean"] = f_mean
    out["flicker_max"] = f_max

    if calibration:
        out.update(apply_flicker_calibration(f_max, calibration))

    d = chroma_scores(frames, strict=False, stride=stride)
    out["chroma_default_mean"] = d["mean"]
    out["chroma_default_max"] = d["max"]
    out["chroma_default_frames_over"] = d["frames_over"]
    out["chroma_default_flag"] = d["flag"]

    s = chroma_scores(frames, strict=True, stride=stride)
    out["chroma_strict_mean"] = s["mean"]
    out["chroma_strict_max"] = s["max"]
    out["chroma_strict_frames_over"] = s["frames_over"]
    out["chroma_strict_flag"] = s["flag"]

    stripe, noise = stripe_and_noise(frames, stride=stride)
    out["stripe_score"] = stripe
    out["noise_score"] = noise

    if return_frames:
        out["_frames"] = frames
    return out
