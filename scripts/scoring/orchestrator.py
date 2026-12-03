"""Thin orchestration & caching layer for video scoring.

Handles clip discovery (single file, directory, runs.csv, suite dirs), prompt/question
mapping, content-hash or path+mtime caching, single-engine-at-a-time execution (24GB
memory discipline), and legacy CSV export. All actual scoring is delegated to the
run-agnostic atomic scorers in `scripts/scoring/scorers/`.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from .scorers import (
        ClipEngine,
        VlmEngine,
        file_content_hash,
        file_stat_key,
        get_scorer,
        load_question_bank,
        resolve_vlm_model_spec,
        scorer_config,
    )
    from .scorers.config import REPO_ROOT, port_listening
except ImportError:
    from scorers import (  # type: ignore[no-redef]
        ClipEngine,
        VlmEngine,
        file_content_hash,
        file_stat_key,
        get_scorer,
        load_question_bank,
        resolve_vlm_model_spec,
        scorer_config,
    )
    from scorers.config import REPO_ROOT, port_listening  # type: ignore[no-redef]

SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


@dataclass
class ClipTarget:
    """One video clip plus its prompt and optional discovery metadata."""

    video_path: Path
    prompt: str = ""
    prompt_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def load_prompt_map(repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load prompt_id -> {id, text, bucket, ...} from prompts/basicPrompts.json + prompts/prompts.json."""
    root = Path(repo_root) if repo_root else REPO_ROOT
    out: dict[str, dict[str, Any]] = {}
    for rel in ("prompts/basicPrompts.json", "prompts/prompts.json", "basicPrompts.json", "prompts.json"):
        path = root / rel
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("id"):
                    out.setdefault(str(item["id"]), item)
    return out


def load_prompts_json(path: Path | str) -> dict[str, str]:
    """Load flexible prompt mapping JSON: either {stem_or_id: text}, [{id, text}], or {id: {text}}."""
    raw = json.loads(Path(path).read_text())
    out: dict[str, str] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("id"):
                out[str(item["id"])] = str(item.get("text") or "")
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if k.startswith("_"):
                continue
            if isinstance(v, str):
                out[str(k)] = v
            elif isinstance(v, dict) and "text" in v:
                out[str(k)] = str(v["text"])
    return out


def _infer_prompt_id_from_filename(path: Path) -> str:
    stem = path.stem
    m = re.match(r"^(prompt_\d+)", stem)
    if m:
        return m.group(1)
    return stem


def discover_from_dir(
    directory: Path | str,
    *,
    prompt: str | None = None,
    prompts_by_id: dict[str, str] | None = None,
    pattern: str = "*.mp4",
    recursive: bool = False,
) -> list[ClipTarget]:
    """Discover videos in any directory (works for non-harness directories too)."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")
    paths = sorted(root.rglob(pattern) if recursive else root.glob(pattern))
    pmap = prompts_by_id or {}
    targets: list[ClipTarget] = []
    for p in paths:
        if not p.is_file() or p.stat().st_size <= 0:
            continue
        pid = _infer_prompt_id_from_filename(p)
        txt = ""
        if p.name in pmap:
            txt = pmap[p.name]
        elif p.stem in pmap:
            txt = pmap[p.stem]
        elif pid in pmap:
            txt = pmap[pid]
        elif prompt:
            txt = prompt
        targets.append(
            ClipTarget(
                video_path=p,
                prompt=txt,
                prompt_id=pid if (pid in pmap or re.match(r"^prompt_\d+$", pid)) else "",
                metadata={"source": "dir", "rel_path": str(p.relative_to(root))},
            )
        )
    return targets


def discover_from_runs_csv(
    csv_path: Path | str,
    *,
    repo_root: Path | None = None,
    prompts_map: dict[str, dict[str, Any]] | None = None,
    model_filter: str | None = None,
    source_label: str = "",
) -> list[ClipTarget]:
    """Discover existing video clips from a harness runs.csv file."""
    root = Path(repo_root) if repo_root else REPO_ROOT
    cpath = Path(csv_path)
    if not cpath.is_file():
        raise FileNotFoundError(f"runs.csv not found: {cpath}")
    pmap = prompts_map if prompts_map is not None else load_prompt_map(root)

    targets: list[ClipTarget] = []
    seen: set[str] = set()
    with cpath.open(newline="") as f:
        for r in csv.DictReader(f):
            rel = (r.get("output_path") or "").strip()
            if not rel:
                continue
            p = Path(rel)
            if not p.is_absolute():
                p = root / p
            if not p.is_file() or p.stat().st_size <= 0:
                continue
            mid = (r.get("model") or "").strip()
            if model_filter and mid and mid != model_filter:
                continue
            key = str(p.resolve())
            if key in seen:
                continue
            seen.add(key)
            pid = (r.get("prompt_id") or "").strip()
            pinfo = pmap.get(pid) or {}
            prompt_text = (r.get("prompt_text") or pinfo.get("text") or "").strip()
            targets.append(
                ClipTarget(
                    video_path=p,
                    prompt=prompt_text,
                    prompt_id=pid,
                    metadata={
                        "source": source_label or cpath.parent.name,
                        "model": mid,
                        "steps": r.get("steps") or "",
                        "seed": r.get("seed") or "",
                        "bucket": r.get("bucket") or pinfo.get("bucket") or "",
                        "clip_length_s": r.get("clip_length_s") or r.get("seconds") or "",
                        "path": rel,
                    },
                )
            )
    return targets


def discover_suite(
    model_id: str,
    suite: str,
    *,
    repo_root: Path | None = None,
) -> list[ClipTarget]:
    """Discover clips for a registered harness (model_id, suite) via harness.lib."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from harness import lib as hl  # local import keeps orchestrator lightweight

    root = Path(repo_root) if repo_root else REPO_ROOT
    adapter = hl.load_model(model_id)
    runs_csv = hl.suite_runs_csv(adapter, suite)
    return discover_from_runs_csv(
        runs_csv,
        repo_root=root,
        model_filter=model_id,
        source_label=suite,
    )


class ScoreCache:
    """Append-only JSONL cache keyed by (check, file_key, prompt_hash, config_hash).

    mode='hash' uses SHA-256 of the video file bytes (resilient to moves/copies).
    mode='mtime' uses resolved path + size + mtime_ns (zero disk read overhead).
    """

    def __init__(self, path: Path | str, *, mode: str = "hash") -> None:
        if mode not in ("hash", "mtime"):
            raise ValueError(f"Unsupported cache mode {mode!r}; use 'hash' or 'mtime'")
        self.path = Path(path)
        self.mode = mode
        self._entries: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = rec.get("key")
                if isinstance(k, str) and isinstance(rec.get("result"), dict):
                    self._entries[k] = rec["result"]

    def make_key(
        self,
        check: str,
        video_path: Path,
        prompt: str,
        config_fingerprint: dict[str, Any],
    ) -> str:
        fkey = (
            file_content_hash(video_path)
            if self.mode == "hash"
            else file_stat_key(video_path)
        )
        payload = json.dumps(
            {
                "check": check,
                "mode": self.mode,
                "file": fkey,
                "prompt": (prompt or "").strip(),
                "cfg": config_fingerprint,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        val = self._entries.get(key)
        return dict(val) if val is not None else None

    def put(self, key: str, result: dict[str, Any], *, meta: dict[str, Any] | None = None) -> None:
        # Strip non-serializable internal fields (like decoded numpy frames)
        clean = {k: v for k, v in result.items() if not k.startswith("_")}
        self._entries[key] = clean
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "key": key,
            "cached_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "meta": meta or {},
            "result": clean,
        }
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")


def _config_fingerprint(
    check: str,
    *,
    config_overrides: dict[str, Any] | None = None,
    repeats: int | None = None,
    questions_path: Path | str | None = None,
) -> dict[str, Any]:
    spec = get_scorer(check)
    if spec.kind == "vlm":
        cfg = scorer_config("vlm", config_overrides)
        mspec = resolve_vlm_model_spec(check, config=cfg)
        return {
            "kind": "vlm",
            "hf_id": mspec["hf_id"],
            "n_frames": int(cfg.get("n_frames") or 5),
            "repeats": int(repeats if repeats is not None else (cfg.get("repeats") or 2)),
            "core_thresh": float(cfg.get("core_yes_rate_threshold") or 0.6),
            "overall_thresh": float(cfg.get("overall_pass_threshold") or 0.6),
            "questions_path": str(questions_path or cfg.get("questions_path") or ""),
        }
    if spec.kind == "clip":
        cfg = scorer_config("clip", config_overrides)
        return {
            "kind": "clip",
            "arch": cfg.get("arch"),
            "pretrained": cfg.get("pretrained"),
            "n_frames": int(cfg.get("n_frames") or 5),
        }
    if spec.kind == "flicker":
        cfg = scorer_config("flicker", config_overrides)
        return {
            "kind": "flicker",
            "artifact_stride": int(cfg.get("artifact_stride") or 2),
        }
    if spec.kind == "motion":
        cfg = scorer_config("motion", config_overrides)
        return {
            "kind": "motion",
            "flow_width": int(cfg.get("flow_width") or 160),
            "near_static": float(cfg.get("near_static_p95_norm_thresh") or 0.002),
        }
    return {"kind": spec.kind}


def run_checks(
    targets: list[ClipTarget],
    checks: list[str],
    *,
    cache: ScoreCache | None = None,
    config_overrides: dict[str, dict[str, Any]] | None = None,
    repeats: int | None = None,
    questions_path: Path | str | None = None,
    allow_video_serve: bool = False,
    include_answers: bool = False,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run one or more registered atomic checks across targets.

    Loads ONE heavy scorer engine at a time (releasing before starting the next check)
    so 24GB unified-memory machines never hold two large models simultaneously.
    """
    specs = [get_scorer(c) for c in checks]
    if any(s.heavy_memory for s in specs) and not allow_video_serve:
        busy = [p for p in (8000, 8001) if port_listening(p)]
        if busy:
            raise RuntimeError(
                f"ABORT: video serve listening on port(s) {busy} — stop it first (24GB RAM) "
                "or pass --allow-video-serve."
            )

    overrides_map = config_overrides or {}
    records: list[dict[str, Any]] = []
    for t in targets:
        rec: dict[str, Any] = {
            "video_path": str(t.video_path),
            "prompt_id": t.prompt_id,
            "prompt": t.prompt,
            "metadata": dict(t.metadata),
            "results": {},
            "cache_hits": {},
        }
        records.append(rec)

    # Outer loop by check so only one heavy engine is ever resident in memory.
    for spec in specs:
        check_name = spec.name
        cfg_ov = overrides_map.get(check_name)
        fp = _config_fingerprint(
            check_name,
            config_overrides=cfg_ov,
            repeats=repeats,
            questions_path=questions_path,
        )

        # Resolve which targets actually miss cache before loading any model weights.
        pending_indices: list[int] = []
        cache_keys: dict[int, str] = {}
        for idx, t in enumerate(targets):
            if cache is not None:
                ck = cache.make_key(check_name, t.video_path, t.prompt, fp)
                cache_keys[idx] = ck
                hit = cache.get(ck)
                if hit is not None:
                    res = dict(hit)
                    if not include_answers:
                        res.pop("answers", None)
                    records[idx]["results"][check_name] = res
                    records[idx]["cache_hits"][check_name] = True
                    continue
            pending_indices.append(idx)

        if not pending_indices:
            if verbose:
                print(
                    f"[{check_name}] all {len(targets)} clip(s) served from cache",
                    flush=True,
                )
            continue

        engine: Any = None
        qbank: dict[str, Any] | None = None
        try:
            if spec.kind == "clip":
                engine = ClipEngine.load(config=cfg_ov)
            elif spec.kind == "vlm":
                qbank = load_question_bank(questions_path, config=cfg_ov)
                engine = VlmEngine.load(
                    check_name,
                    preamble=qbank.get("preamble"),
                    config=cfg_ov,
                )

            for pos, idx in enumerate(pending_indices, 1):
                t = targets[idx]
                if verbose:
                    print(
                        f"[{check_name}] ({pos}/{len(pending_indices)}) {t.video_path}",
                        flush=True,
                    )
                if spec.kind == "clip":
                    res = spec.fn(
                        t.video_path,
                        t.prompt,
                        config=cfg_ov,
                        engine=engine,
                    )
                elif spec.kind == "vlm":
                    explicit_qs = None
                    if t.prompt_id and qbank and t.prompt_id in (qbank.get("by_id") or {}):
                        explicit_qs = qbank["by_id"][t.prompt_id].get("questions")
                    res = spec.fn(
                        t.video_path,
                        t.prompt,
                        questions=explicit_qs,
                        question_bank=qbank,
                        questions_path=questions_path,
                        repeats=repeats,
                        config=cfg_ov,
                        engine=engine,
                        verbose=verbose,
                    )
                else:
                    res = spec.fn(t.video_path, t.prompt, config=cfg_ov)

                if cache is not None:
                    cache.put(
                        cache_keys[idx],
                        res,
                        meta={"video_path": str(t.video_path), "check": check_name},
                    )
                out_res = dict(res)
                if not include_answers:
                    out_res.pop("answers", None)
                records[idx]["results"][check_name] = out_res
                records[idx]["cache_hits"][check_name] = False
        finally:
            if engine is not None:
                del engine
                gc.collect()

    return records


def flatten_record(rec: dict[str, Any], checks: list[str]) -> dict[str, Any]:
    """Flatten one orchestrated record into a CSV-friendly single-level dict."""
    row: dict[str, Any] = {
        "video_path": rec["video_path"],
        "prompt_id": rec.get("prompt_id") or "",
        "prompt": rec.get("prompt") or "",
    }
    meta = rec.get("metadata") or {}
    for mk in ("source", "model", "steps", "seed", "bucket", "clip_length_s"):
        if mk in meta and meta[mk] != "":
            row[mk] = meta[mk]

    multi = len(checks) > 1
    for c in checks:
        res = (rec.get("results") or {}).get(c) or {}
        for k, v in res.items():
            if k == "answers" or k.startswith("_"):
                continue
            col = f"{c}_{k}" if (multi and k in row) else k
            row[col] = v
    return row


def write_records(
    records: list[dict[str, Any]],
    checks: list[str],
    out_path: Path | str,
    *,
    fmt: str | None = None,
) -> Path:
    """Write orchestrated results to JSON or CSV (auto-detected from file suffix)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    use_fmt = (fmt or path.suffix.lstrip(".") or "json").lower()
    if use_fmt == "json":
        path.write_text(json.dumps(records, indent=2, default=str) + "\n")
        return path
    if use_fmt == "csv":
        flat = [flatten_record(r, checks) for r in records]
        cols: list[str] = []
        seen: set[str] = set()
        for row in flat:
            for k in row:
                if k not in seen:
                    seen.add(k)
                    cols.append(k)
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for row in flat:
                w.writerow({k: row.get(k, "") for k in cols})
        return path
    raise ValueError(f"Unsupported output format {use_fmt!r}; use 'json' or 'csv'")
