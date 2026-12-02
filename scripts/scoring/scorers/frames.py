"""Pure video frame utilities & cache fingerprinting (zero run/suite state)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def evenly_spaced_indices(n_frames: int, k: int = 5) -> list[int]:
    """Inclusive endpoints: linspace(0, n-1, k) rounded to int with unique middle indices."""
    if n_frames <= 0:
        return []
    if n_frames == 1:
        return [0]
    raw = np.linspace(0, n_frames - 1, k)
    idx = [int(round(x)) for x in raw]
    seen: set[int] = set()
    fixed: list[int] = []
    for v in idx:
        v = max(0, min(n_frames - 1, v))
        if v in seen:
            for d in (1, -1, 2, -2, 3, -3):
                cand = max(0, min(n_frames - 1, v + d))
                if cand not in seen:
                    v = cand
                    break
        seen.add(v)
        fixed.append(v)
    if k >= 2:
        fixed[0] = 0
        fixed[-1] = n_frames - 1
        mid = fixed[1:-1]
        used = {0, n_frames - 1}
        cleaned = [0]
        for v in mid:
            if v in used:
                for cand in range(n_frames):
                    if cand not in used:
                        v = cand
                        break
            used.add(v)
            cleaned.append(v)
        cleaned.append(n_frames - 1)
        fixed = cleaned
    return fixed


def video_frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"opencv_unreadable: {path}")
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if n > 0:
        return n
    # Fallback: count by sequential read when container header omits frame count
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"opencv_unreadable: {path}")
    cnt = 0
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            cnt += 1
    finally:
        cap.release()
    if cnt <= 0:
        raise OSError(f"empty_video: {path}")
    return cnt


def read_all_frames(path: Path) -> tuple[list[np.ndarray], int, int, str]:
    """Decode all frames sequentially. Returns (frames, width, height, err_reason)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], 0, 0, "opencv_unreadable"
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        return [], 0, 0, "zero_frames"
    h, w = frames[0].shape[:2]
    return frames, int(w), int(h), ""


def read_indexed_frames(path: Path, indices: list[int]) -> list[np.ndarray]:
    """Decode selected frames via sequential read (reliable across mp4 codecs)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"opencv_unreadable: {path}")
    want = set(indices)
    got: dict[int, np.ndarray] = {}
    i = 0
    try:
        while want:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if i in want:
                got[i] = frame.copy()
                want.remove(i)
            i += 1
    finally:
        cap.release()
    missing = [j for j in indices if j not in got]
    if missing:
        raise OSError(f"missing frames {missing} from {path} (decoded through {i})")
    return [got[j] for j in indices]


def extract_frames_to_dir(
    video_path: Path,
    indices: list[int],
    out_dir: Path,
) -> list[Path]:
    """Write selected BGR frames as JPEG files into out_dir, returning paths in index order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    want = set(indices)
    got: dict[int, Path] = {}
    i = 0
    try:
        while want:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if i in want:
                p = out_dir / f"{video_path.stem}_f{i:02d}.jpg"
                cv2.imwrite(str(p), bgr)
                got[i] = p
                want.remove(i)
            i += 1
    finally:
        cap.release()
    missing = [j for j in indices if j not in got]
    if missing:
        raise RuntimeError(f"{video_path}: missing frames {missing} (n={n}, read={i})")
    return [got[j] for j in indices]


def ffprobe_ok(path: Path) -> tuple[bool, str]:
    """Verify a video file has a decodable video stream via ffprobe."""
    if not path.is_file():
        return False, "missing_file"
    if path.stat().st_size == 0:
        return False, "zero_bytes"
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return False, f"ffprobe_rc_{proc.returncode}"
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return False, "ffprobe_bad_json"
    streams = info.get("streams") or []
    if not streams:
        return False, "no_video_stream"
    return True, ""


def file_content_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """SHA-256 hex digest of a file's bytes (content-addressed cache key)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def file_stat_key(path: Path) -> str:
    """Fast cache key using resolved path + file size + mtime_ns."""
    p = Path(path).resolve()
    st = p.stat()
    return f"{p}|{st.st_size}|{st.st_mtime_ns}"
