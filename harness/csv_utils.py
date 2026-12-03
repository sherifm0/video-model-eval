"""Shared CSV I/O, locking, and schema constants for video-model-eval.

Provides advisory file locking compatible with viewer/serve.py, atomic CSV
writes, and the canonical runs.csv / repeat_runs.csv column schemas.
"""

from __future__ import annotations

import csv
import fcntl
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CSV_LOCK = ROOT / "results" / ".csv.lock"

TAG_FIELDS = ["outcome", "quality_tags", "safety_behavior", "notes"]
# Harness-assigned generation result (ok/oom/crash/timeout/bad). Kept apart from the human-owned `outcome` tag
# column so a successful generation never looks like a human "ok" tag.
GEN_FIELDS = ["gen_outcome"]

RUNS_FIELDS = [
    "timestamp",
    "model",
    "prompt_set",
    "prompt_id",
    "bucket",
    "steps",
    "seed",
    "resolution",
    "clip_length_s",
    "latency_s",
    "peak_memory_rss_mib",
    "status",
    "error",
    "output_path",
    "job_id",
    "attempt",
    *TAG_FIELDS,
]

HARNESS_RUNS_FIELDS = [
    "timestamp",
    "model",
    "prompt_set",
    "prompt_id",
    "bucket",
    "steps",
    "seed",
    "resolution",
    "clip_length_s",
    "latency_s",
    "peak_memory_rss_mib",
    "peak_swap_used_mib",
    "min_memory_free_pct",
    "status",
    "error",
    "output_path",
    "job_id",
    "attempt",
    *GEN_FIELDS,
    *TAG_FIELDS,
]

REPEAT_FIELDS = [
    "timestamp",
    "model",
    "prompt_set",
    "prompt_id",
    "bucket",
    "steps",
    "seed",
    "resolution",
    "clip_length_s",
    "repeat_index",
    "latency_s",
    "peak_memory_rss_mib",
    "status",
    "error",
    "output_path",
    "job_id",
    "attempt",
    *GEN_FIELDS,
    *TAG_FIELDS,
]

PROBE_RUNS_FIELDS = [
    "timestamp",
    "model",
    "prompt_set",
    "prompt_id",
    "bucket",
    "steps",
    "seed",
    "resolution",
    "width",
    "height",
    "clip_length_s",
    "repeat_index",
    "latency_s",
    "peak_memory_rss_mib",
    "peak_swap_used_mib",
    "min_memory_free_pct",
    "status",
    "error",
    "output_path",
    "job_id",
    "attempt",
    *GEN_FIELDS,
    *TAG_FIELDS,
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def csv_lock():
    """Advisory lock shared with viewer/serve.py so tag edits and appended rows never interleave."""
    ensure_parent(CSV_LOCK)
    with CSV_LOCK.open("a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def read_csv_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists() or path.stat().st_size == 0:
        return [], []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = [
            {k: (v or "") for k, v in r.items() if k is not None}
            for r in reader
            if any(r.values())
        ]
    return header, rows


def write_csv_atomic(
    path: Path, header: list[str], rows: list[dict[str, str]]
) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=header, extrasaction="ignore", restval=""
        )
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_csv(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    """Locked read-modify-write with temp file + rename.

    Preserves existing columns (including viewer tags) and appends any missing
    columns from `fieldnames` with blank values.
    """
    ensure_parent(path)
    with csv_lock():
        header, rows = read_csv_table(path)
        header = header + [c for c in fieldnames if c not in header]
        rows.append(
            {k: ("" if row.get(k) is None else str(row.get(k))) for k in header}
        )
        write_csv_atomic(path, header, rows)
