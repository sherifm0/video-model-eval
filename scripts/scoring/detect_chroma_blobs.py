#!/usr/bin/env python3
"""Detect oversaturated neon-blob artifacts in a video.

Neon blobs are bright, highly saturated regions where one RGB channel
dominates (any neon color — magenta, cyan, green, electric red, etc.).
This script samples frames, flags those pixels, drops tiny speckles via
connected components, and prints a JSON summary.

Usage:
  python detect_chroma_blobs.py video.mp4
  python detect_chroma_blobs.py video.mp4 --stride 2
  python detect_chroma_blobs.py video.mp4 --json   # compact one-liner
  python detect_chroma_blobs.py video.mp4 --gate   # CI: exit 2 if blobs fail
  python detect_chroma_blobs.py video.mp4 --strict --gate  # mushy neon recipe

Exit codes:
  0  scored OK (and passed --gate when enabled)
  1  I/O / decode error
  2  --gate failed (blob thresholds exceeded)
Without --gate, a high blob score still exits 0 (score-only mode).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


# Defaults: catch bright near-clipped neon highlights (Phase 0 apple mildly trips).
# Soft mush / mid-bright neon greens often sit below these — use --strict.
DEFAULT_SAT_THRESH = 240          # HSV S in [0, 255]
DEFAULT_IMBALANCE_THRESH = 100    # max(R,G,B) - min(R,G,B)
DEFAULT_VAL_THRESH = 220          # HSV V in [0, 255]; neon blobs are bright
DEFAULT_FRAME_THRESH = 0.02       # 2% of pixels → "bad" frame
DEFAULT_MIN_BLOB_AREA = 64        # drop connected components smaller than this
DEFAULT_BLUR_KSIZE = 3            # odd; 0 disables blur before threshold

# --strict: tuned to fail mushy neon clips like Downloads/superOLD.mp4
# (defaults pass that clip; sat/val are too high for mid-bright green mush).
STRICT_SAT_THRESH = 200
STRICT_IMBALANCE_THRESH = 80
STRICT_VAL_THRESH = 180
STRICT_FRAME_THRESH = 0.02
STRICT_MIN_BLOB_AREA = 32


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Score a video for oversaturated neon-blob chroma artifacts.",
    )
    p.add_argument(
        "video",
        type=Path,
        help="Path to an .mp4 (or any OpenCV-readable) video",
    )
    p.add_argument(
        "--sat-thresh",
        type=float,
        default=None,
        help=f"HSV saturation threshold 0–255 (default {DEFAULT_SAT_THRESH}; --strict {STRICT_SAT_THRESH})",
    )
    p.add_argument(
        "--imbalance-thresh",
        type=float,
        default=None,
        help=(
            f"RGB channel max−min gap threshold 0–255 "
            f"(default {DEFAULT_IMBALANCE_THRESH}; --strict {STRICT_IMBALANCE_THRESH})"
        ),
    )
    p.add_argument(
        "--val-thresh",
        type=float,
        default=None,
        help=(
            f"HSV value/brightness threshold 0–255 "
            f"(default {DEFAULT_VAL_THRESH}; --strict {STRICT_VAL_THRESH})"
        ),
    )
    p.add_argument(
        "--frame-thresh",
        type=float,
        default=None,
        help=(
            f"Blob pixel fraction that marks a frame bad "
            f"(default {DEFAULT_FRAME_THRESH})"
        ),
    )
    p.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Process every Nth frame (default 1 = every frame)",
    )
    p.add_argument(
        "--min-blob-area",
        type=int,
        default=None,
        help=(
            f"Min connected-component area in pixels "
            f"(default {DEFAULT_MIN_BLOB_AREA}; --strict {STRICT_MIN_BLOB_AREA}; 0 = keep all)"
        ),
    )
    p.add_argument(
        "--blur",
        type=int,
        default=DEFAULT_BLUR_KSIZE,
        help=(
            f"Odd Gaussian blur kernel before mask; 0 disables "
            f"(default {DEFAULT_BLUR_KSIZE})"
        ),
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Use the mushy-neon recipe "
            f"(sat={STRICT_SAT_THRESH}, val={STRICT_VAL_THRESH}, "
            f"imbalance={STRICT_IMBALANCE_THRESH}, "
            f"min-blob-area={STRICT_MIN_BLOB_AREA}). "
            "Explicit --sat-thresh / --val-thresh / etc. still win."
        ),
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Compact one-line JSON (default: pretty-printed with indent=2)",
    )
    p.add_argument(
        "--gate",
        action="store_true",
        help=(
            "Fail with exit code 2 if any frame exceeds --frame-thresh "
            "(or max blob fraction >= frame-thresh). Off by default so "
            "existing score-only runs keep exiting 0."
        ),
    )
    p.add_argument(
        "--max-mean",
        type=float,
        default=None,
        metavar="MEAN",
        help=(
            "With --gate: also fail if mean_blob_pixel_fraction exceeds MEAN. "
            "Ignored unless --gate is set."
        ),
    )
    args = p.parse_args(argv)
    apply_threshold_defaults(args)
    return args


def apply_threshold_defaults(args: argparse.Namespace) -> None:
    """Fill unset thresholds from default or --strict recipe."""
    if args.strict:
        sat, imb, val, frame, area = (
            STRICT_SAT_THRESH,
            STRICT_IMBALANCE_THRESH,
            STRICT_VAL_THRESH,
            STRICT_FRAME_THRESH,
            STRICT_MIN_BLOB_AREA,
        )
    else:
        sat, imb, val, frame, area = (
            DEFAULT_SAT_THRESH,
            DEFAULT_IMBALANCE_THRESH,
            DEFAULT_VAL_THRESH,
            DEFAULT_FRAME_THRESH,
            DEFAULT_MIN_BLOB_AREA,
        )
    if args.sat_thresh is None:
        args.sat_thresh = sat
    if args.imbalance_thresh is None:
        args.imbalance_thresh = imb
    if args.val_thresh is None:
        args.val_thresh = val
    if args.frame_thresh is None:
        args.frame_thresh = frame
    if args.min_blob_area is None:
        args.min_blob_area = area


EXIT_OK = 0
EXIT_IO = 1
EXIT_GATE = 2


def gate_failed(
    summary: dict,
    frame_thresh: float,
    max_mean: float | None,
) -> tuple[bool, list[str]]:
    """Return (failed, reasons) for CI-style blob gating."""
    reasons: list[str] = []
    if int(summary["frames_over_threshold"]) > 0:
        reasons.append(
            f"frames_over_threshold={summary['frames_over_threshold']} > 0"
        )
    if float(summary["max_blob_pixel_fraction"]) >= frame_thresh:
        reasons.append(
            f"max_blob_pixel_fraction={summary['max_blob_pixel_fraction']:.6f} "
            f">= frame_thresh={frame_thresh}"
        )
    if max_mean is not None and float(summary["mean_blob_pixel_fraction"]) > max_mean:
        reasons.append(
            f"mean_blob_pixel_fraction={summary['mean_blob_pixel_fraction']:.6f} "
            f"> max_mean={max_mean}"
        )
    # Deduplicate logically overlapping frame reasons while keeping both checks.
    return (len(reasons) > 0, reasons)


def blob_mask(
    bgr: np.ndarray,
    sat_thresh: float,
    imbalance_thresh: float,
    val_thresh: float,
    blur_ksize: int,
    min_blob_area: int,
) -> np.ndarray:
    """Return a boolean HxW mask of neon-blob pixels.

    A pixel counts when it is:
      1. highly saturated (HSV S),
      2. bright (HSV V) — neon glow, not dark dye, and
      3. channel-imbalanced in RGB (max − min across B,G,R).
    Optional blur + connected-component filtering drop speckles.
    """
    work = bgr
    if blur_ksize and blur_ksize >= 3:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        work = cv2.GaussianBlur(bgr, (k, k), 0)

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    # OpenCV stores BGR; imbalance is hue-agnostic (any neon color).
    channels = work.astype(np.float32)
    imbalance = channels.max(axis=2) - channels.min(axis=2)

    mask = (
        (sat >= sat_thresh)
        & (val >= val_thresh)
        & (imbalance >= imbalance_thresh)
    )

    if min_blob_area > 0:
        mask = filter_small_components(mask, min_blob_area)

    return mask


def filter_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Keep only 8-connected components with area >= min_area."""
    u8 = mask.astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    keep = np.zeros_like(mask)
    # label 0 is background
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_area:
            keep[labels == label] = True
    return keep


def analyze_video(
    path: Path,
    sat_thresh: float,
    imbalance_thresh: float,
    val_thresh: float,
    frame_thresh: float,
    stride: int,
    min_blob_area: int,
    blur_ksize: int,
) -> dict:
    if stride < 1:
        raise ValueError("--stride must be >= 1")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Could not open video: {path}")

    frame_index = 0
    sampled = 0
    fractions: list[float] = []
    bad_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % stride != 0:
                frame_index += 1
                continue

            mask = blob_mask(
                frame,
                sat_thresh=sat_thresh,
                imbalance_thresh=imbalance_thresh,
                val_thresh=val_thresh,
                blur_ksize=blur_ksize,
                min_blob_area=min_blob_area,
            )
            frac = float(mask.mean()) if mask.size else 0.0
            fractions.append(frac)
            if frac >= frame_thresh:
                bad_frames += 1

            sampled += 1
            frame_index += 1
    finally:
        cap.release()

    if sampled == 0:
        raise OSError(f"No frames decoded from: {path}")

    arr = np.asarray(fractions, dtype=np.float64)
    return {
        "video": str(path),
        "frames_sampled": sampled,
        "frames_total_seen": frame_index,
        "stride": stride,
        "thresholds": {
            "sat_thresh": sat_thresh,
            "imbalance_thresh": imbalance_thresh,
            "val_thresh": val_thresh,
            "frame_thresh": frame_thresh,
            "min_blob_area": min_blob_area,
            "blur": blur_ksize,
        },
        "mean_blob_pixel_fraction": float(arr.mean()),
        "max_blob_pixel_fraction": float(arr.max()),
        "frames_over_threshold": bad_frames,
        "frames_over_threshold_pct": float(100.0 * bad_frames / sampled),
    }


def emit_json(summary: dict, compact: bool) -> None:
    if compact:
        print(json.dumps(summary, separators=(",", ":")))
    else:
        print(json.dumps(summary, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    video = args.video.expanduser()
    if not video.is_file():
        print(json.dumps({"error": f"file not found: {video}"}), file=sys.stderr)
        return EXIT_IO

    try:
        summary = analyze_video(
            path=video,
            sat_thresh=args.sat_thresh,
            imbalance_thresh=args.imbalance_thresh,
            val_thresh=args.val_thresh,
            frame_thresh=args.frame_thresh,
            stride=args.stride,
            min_blob_area=args.min_blob_area,
            blur_ksize=args.blur,
        )
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return EXIT_IO

    summary["thresholds"]["strict"] = bool(args.strict)
    summary["gate"] = {
        "enabled": bool(args.gate),
        "max_mean": args.max_mean,
        "passed": None,
        "reasons": [],
    }

    exit_code = EXIT_OK
    if args.gate:
        failed, reasons = gate_failed(
            summary,
            frame_thresh=args.frame_thresh,
            max_mean=args.max_mean,
        )
        summary["gate"]["passed"] = not failed
        summary["gate"]["reasons"] = reasons
        if failed:
            exit_code = EXIT_GATE

    # Always print the summary (including gate fail) so CI logs stay useful.
    emit_json(summary, compact=args.json)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
