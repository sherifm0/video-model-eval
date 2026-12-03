"""Unified generation plan resolver, dry-run inspector, and executor.

Drives all suites in harness/suites/*.json across both Rapid-MLX serve and CLI
backends defined in harness/models/*.json. Zero model-specific branching in code:
model quirks live in harness/models/*.json and suite legacy-path overrides live
in harness/suites/*.json.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUITES_DIR = ROOT / "harness" / "suites"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import harness_lib as hl  # noqa: E402
from harness import csv_utils, gen_backends as gb  # noqa: E402

VALID_PROMPT_SETS = ("basic", "main", "all")


def list_suite_names() -> list[str]:
    if not SUITES_DIR.is_dir():
        return []
    return sorted(p.stem for p in SUITES_DIR.glob("*.json"))


def load_suite(suite_or_path: str) -> tuple[dict[str, Any], Path]:
    candidate = Path(suite_or_path)
    if candidate.is_file():
        return json.loads(candidate.read_text()), candidate
    rel = ROOT / suite_or_path
    if rel.is_file():
        return json.loads(rel.read_text()), rel
    by_name = SUITES_DIR / f"{suite_or_path}.json"
    if by_name.is_file():
        return json.loads(by_name.read_text()), by_name
    known = ", ".join(list_suite_names()) or "(none)"
    raise FileNotFoundError(
        f"unknown suite {suite_or_path!r}; add harness/suites/{suite_or_path}.json (known: {known})"
    )


def parse_int_list(raw: Any, default: list[int]) -> list[int]:
    if raw is None:
        return list(default)
    if isinstance(raw, int):
        return [raw]
    if isinstance(raw, list):
        return [int(x) for x in raw]
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    return [int(p) for p in parts] if parts else list(default)


def parse_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [p.strip() for p in str(raw).split(",") if p.strip()]


def _runtime_cfg() -> dict[str, Any]:
    rt = dict((hl.load_eval_config().get("runtime") or {}))
    if not rt and (ROOT / "config.json").is_file():
        rt = csv_utils.load_json(ROOT / "config.json")
    return rt


def load_prompts(prompt_set: str, prompt_ids: list[str] | None = None) -> list[dict[str, Any]]:
    cfg = _runtime_cfg()
    sets = cfg.get("prompt_sets") or {"basic": "basicPrompts.json", "main": "prompts.json"}

    def _read(label: str) -> list[dict[str, Any]]:
        path = ROOT / sets[label]
        raw = csv_utils.load_json(path)
        out: list[dict[str, Any]] = []
        for item in raw:
            tagged = dict(item)
            tagged["prompt_set"] = label
            out.append(tagged)
        return out

    if prompt_set == "basic":
        prompts = _read("basic")
    elif prompt_set == "main":
        prompts = _read("main")
    elif prompt_set == "all":
        prompts = _read("basic") + _read("main")
    else:
        raise ValueError(f"prompt_set must be one of {VALID_PROMPT_SETS}; got {prompt_set!r}")

    if prompt_ids:
        by_id = {p["id"]: p for p in prompts}
        # If caller supplied explicit prompt_ids outside prompt_set, search full prompt pool.
        missing = [pid for pid in prompt_ids if pid not in by_id]
        if missing and prompt_set != "all":
            by_id = {p["id"]: p for p in (_read("basic") + _read("main"))}
            missing = [pid for pid in prompt_ids if pid not in by_id]
        if missing:
            raise ValueError(f"unknown prompt_ids: {missing}")
        return [by_id[pid] for pid in prompt_ids]
    return prompts


def compute_frames(adapter: dict[str, Any], seconds: int, explicit_frames: int | None) -> int:
    if explicit_frames is not None:
        return int(explicit_frames)
    gen = adapter.get("generation") or {}
    fps = int(gen.get("fps") or 24)
    fr = gen.get("frames") or {}
    offset = int(fr.get("offset", 1))
    step = int(fr.get("step", 4))
    raw = seconds * fps + offset
    rem = (raw - offset) % step
    if rem:
        raw += step - rem
    lo = int(fr.get("min", 1))
    hi = int(fr.get("max", 10000))
    return max(lo, min(hi, raw))


def _format_path(template: str, **kw: Any) -> Path:
    rendered = template.format(**kw)
    p = Path(rendered)
    return p if p.is_absolute() else (ROOT / p)


def _format_clip_path(
    template: str,
    *,
    repeats_total: int,
    repeat_index: int | None,
    **kw: Any,
) -> Path:
    fmt_kw = dict(kw)
    fmt_kw["repeat"] = repeat_index if repeat_index is not None else 1
    rendered = template.format(**fmt_kw)
    p = Path(rendered)
    if repeats_total > 1 and repeat_index is not None and "{repeat}" not in template:
        p = p.with_name(f"{p.stem}_r{repeat_index}{p.suffix}")
    return p if p.is_absolute() else (ROOT / p)


@dataclass
class PlannedClip:
    kind: str  # "main" or "repeat"
    prompt: dict[str, Any]
    steps: int
    seed: int
    seconds: int
    frames: int
    resolution: str
    width: int
    height: int
    repeat_index: int | None
    dest: Path
    csv_path: Path
    timeout_s: float
    status: str = "pending"  # pending | skip_csv | skip_file | reuse_suite
    reuse_row: dict[str, str] | None = None


@dataclass
class ResolvedPlan:
    model_id: str
    suite_name: str
    suite_source: str
    adapter: dict[str, Any]
    backend: str
    prompt_set: str
    prompts: list[dict[str, Any]]
    steps: list[int]
    seeds: list[int]
    seconds: list[int]
    frames_by_seconds: dict[int, int]
    resolution: str
    width: int
    height: int
    repeats: int
    csv_path: Path
    repeat_csv_path: Path | None
    log_path: Path
    pidfile_path: Path
    serve_log_path: Path
    output_template: str
    reuse_suite: str | None
    reuse_csv_path: Path | None
    max_retries: int
    first_clip_max_s: float | None
    min_free_gib: float
    min_free_pct: float | None
    max_swap_mib: float | None
    swap_limit_mib: float | None
    mem_gate_max_wait_s: float
    allow_exceed_workload: bool
    include_wh_columns: bool
    caffeinate: bool
    detached: bool
    limit: int
    base_url: str
    serve_port: int
    manage_server: bool
    clips: list[PlannedClip]
    caveats: list[str]
    latency_estimate: dict[str, Any]


def _read_csv_rows_safe(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists() or path.stat().st_size == 0:
        return []
    try:
        _, rows = csv_utils.read_csv_table(path)
        return rows
    except Exception:  # noqa: BLE001
        try:
            with path.open(newline="") as f:
                return list(csv.DictReader(f))
        except Exception:  # noqa: BLE001
            return []


def _row_matches_clip(
    row: dict[str, str],
    *,
    model_id: str,
    prompt_id: str,
    steps: int,
    seed: int,
    seconds: int,
    resolution: str,
    repeat_index: int | None,
) -> bool:
    r_model = (row.get("model") or "").strip()
    if r_model and r_model != model_id:
        return False
    if (row.get("prompt_id") or "").strip() != prompt_id:
        return False
    try:
        if int(float(row.get("steps") or -1)) != steps:
            return False
        if int(float(row.get("seed") or -1)) != seed:
            return False
    except ValueError:
        return False
    r_sec = (row.get("clip_length_s") or "").strip()
    if r_sec:
        try:
            if int(float(r_sec)) != seconds:
                return False
        except ValueError:
            pass
    r_res = (row.get("resolution") or "").strip()
    if r_res and r_res.lower() != resolution.lower():
        return False
    if repeat_index is not None:
        r_rep = (row.get("repeat_index") or "").strip()
        if r_rep:
            try:
                if int(float(r_rep)) != repeat_index:
                    return False
            except ValueError:
                return False
    return True


def _gen_outcome(row: dict[str, str]) -> str:
    """Generation result: new rows use gen_outcome; older rows stored it in the (now human-only) outcome column."""
    return (row.get("gen_outcome") or row.get("outcome") or "").strip().lower()


def _row_is_terminal(row: dict[str, str]) -> bool:
    status = (row.get("status") or "").strip().lower()
    outcome = _gen_outcome(row)
    if status in ("ok", "skipped") or outcome == gb.OUTCOME_OK:
        return True
    if outcome in gb.TERMINAL_OUTCOMES:
        return True
    return False


def _find_matching_row(
    rows: list[dict[str, str]],
    *,
    model_id: str,
    prompt_id: str,
    steps: int,
    seed: int,
    seconds: int,
    resolution: str,
    repeat_index: int | None,
    require_ok_file: bool = False,
) -> dict[str, str] | None:
    for r in rows:
        if not _row_matches_clip(
            r,
            model_id=model_id,
            prompt_id=prompt_id,
            steps=steps,
            seed=seed,
            seconds=seconds,
            resolution=resolution,
            repeat_index=repeat_index,
        ):
            continue
        if not _row_is_terminal(r):
            continue
        if require_ok_file:
            status = (r.get("status") or "").strip().lower()
            outcome = _gen_outcome(r)
            if status in ("ok", "skipped") or outcome == gb.OUTCOME_OK:
                rel = (r.get("output_path") or "").strip()
                if not rel or not (ROOT / rel).is_file() or (ROOT / rel).stat().st_size <= 1024:
                    continue
        return r
    return None


def estimate_latency(
    model_id: str,
    *,
    steps: list[int],
    seconds: list[int],
    width: int,
    height: int,
    frames_by_seconds: dict[int, int],
) -> dict[str, Any]:
    """Estimate per-clip latency from existing ok rows in results/**/runs.csv."""
    exact: list[float] = []
    same_len: list[float] = []
    other: list[tuple[float, float]] = []
    res_str = f"{width}x{height}"
    target_pf = width * height * frames_by_seconds[seconds[0]]
    results_dir = ROOT / "results"
    if results_dir.is_dir():
        for csv_path in sorted(results_dir.rglob("*runs*.csv")):
            for row in _read_csv_rows_safe(csv_path):
                if (row.get("model") or "").strip() != model_id:
                    continue
                if (row.get("status") or "").strip().lower() != "ok":
                    continue
                try:
                    lat = float(row.get("latency_s") or 0)
                    r_steps = int(float(row.get("steps") or 0))
                    r_sec = int(float(row.get("clip_length_s") or 2))
                except ValueError:
                    continue
                if lat <= 0:
                    continue
                r_res = (row.get("resolution") or "640x384").strip()
                if r_steps in steps and r_sec in seconds and r_res == res_str:
                    exact.append(lat)
                elif r_steps in steps and r_sec in seconds:
                    same_len.append(lat)
                else:
                    try:
                        rw, rh = hl.parse_size(r_res)
                    except Exception:  # noqa: BLE001
                        rw, rh = 640, 384
                    r_pf = rw * rh * (r_sec * 24 + 1)
                    if r_pf > 0:
                        other.append((lat, target_pf / r_pf))
    if exact:
        med = statistics.median(exact)
        return {
            "median_s": round(med, 1),
            "basis": f"{len(exact)} exact prior ok clips ({model_id} {res_str} {seconds}s)",
        }
    if same_len:
        med = statistics.median(same_len)
        return {
            "median_s": round(med, 1),
            "basis": f"{len(same_len)} prior ok clips ({model_id} {seconds}s)",
        }
    if other:
        scaled = [lat * ratio for lat, ratio in other]
        med = statistics.median(scaled)
        return {
            "median_s": round(med, 1),
            "basis": f"scaled from {len(other)} prior ok clips by pixel_frames ratio (approx)",
        }
    return {"median_s": None, "basis": "no prior ok clips for this model"}


def _merged_suite_dict(suite_raw: dict[str, Any], model_id: str) -> dict[str, Any]:
    merged = dict(suite_raw)
    overrides_map = suite_raw.get("model_overrides") or {}
    model_ov = overrides_map.get(model_id)
    if isinstance(model_ov, dict):
        merged.update(model_ov)
    return merged


def resolve_plan(
    *,
    suite_name_or_path: str,
    model_id: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> ResolvedPlan:
    ov = dict(overrides or {})
    suite_raw, suite_path = load_suite(suite_name_or_path)
    suite_name = str(suite_raw.get("name") or suite_path.stem)

    resolved_model = (
        model_id
        or ov.get("model")
        or suite_raw.get("default_model")
        or hl.default_harness_model_id()
    )
    adapter = hl.load_model(str(resolved_model))
    mid = str(adapter["id"])
    backend = "cli" if hl.is_cli_backend(adapter) else "serve"

    suite = _merged_suite_dict(suite_raw, mid)
    gen_cfg = adapter.get("generation") or {}
    root_cfg = _runtime_cfg()

    prompt_set = str(ov.get("prompt_set") or suite.get("prompt_set") or "basic")
    prompt_ids_override = parse_str_list(ov.get("prompt_ids"))
    prompt_ids = prompt_ids_override if prompt_ids_override else parse_str_list(suite.get("prompt_ids"))
    prompts = load_prompts(prompt_set, prompt_ids if prompt_ids else None)

    adapter_steps = list((gen_cfg.get("steps") or {}).get("values") or [8])
    if ov.get("steps") is not None:
        steps = parse_int_list(ov["steps"], adapter_steps)
    elif suite.get("steps") is not None:
        steps = parse_int_list(suite["steps"], adapter_steps)
    else:
        steps = [int(s) for s in adapter_steps]

    suite_seeds = parse_int_list(suite.get("seeds"), [42])
    seeds = parse_int_list(ov.get("seeds"), suite_seeds)

    suite_seconds = parse_int_list(suite.get("seconds"), [2])
    seconds = parse_int_list(ov.get("seconds"), suite_seconds)

    explicit_frames = ov.get("frames") if ov.get("frames") is not None else suite.get("frames")
    frames_by_seconds = {
        sec: compute_frames(adapter, sec, int(explicit_frames) if (explicit_frames is not None and len(seconds) == 1) else None)
        for sec in seconds
    }

    resolution = str(ov.get("resolution") or suite.get("resolution") or gen_cfg.get("default_size") or "640x384")
    width, height = hl.parse_size(resolution)

    repeats = int(ov["repeats"]) if ov.get("repeats") is not None else int(suite.get("repeats") or 1)
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1; got {repeats}")

    allow_exceed = bool(ov.get("allow_exceed_workload") or suite.get("allow_exceed_workload", False))

    # Feasibility checks against adapter metadata
    caveats: list[str] = []
    mult = int(gen_cfg.get("size_multiple_of") or 32)
    if width % mult or height % mult:
        raise ValueError(f"{mid}: resolution {resolution} is not a multiple of {mult}")
    wl_max = int((gen_cfg.get("workload") or {}).get("maximum") or 0)
    for sec in seconds:
        pf = hl.pixel_frames(width, height, frames_by_seconds[sec])
        if wl_max and pf > wl_max:
            msg = f"{mid}: {resolution}x{frames_by_seconds[sec]}f = {pf:,} pixel_frames > workload max {wl_max:,}"
            if not allow_exceed:
                raise ValueError(f"{msg} (pass --allow-exceed-workload to override)")
            caveats.append(f"OVER_WORKLOAD_ALLOWED: {msg}")
        else:
            caveats.append(
                f"{resolution}x{frames_by_seconds[sec]}f = {pf:,} pixel_frames"
                + (f" (max {wl_max:,})" if wl_max else "")
            )
    if (gen_cfg.get("steps") or {}).get("notes"):
        caveats.append(str(gen_cfg["steps"]["notes"]))
    if gen_cfg.get("guidance_scale") is None:
        caveats.append("guidance_scale omitted (distilled / unsupported)")
    if backend == "cli":
        cli_bin, cli_src = hl.resolve_cli_bin(adapter)
        if not Path(cli_bin).is_file():
            env_key = hl.cli_config(adapter).get("bin_env")
            hint = f" (set {env_key} or install {hl.cli_config(adapter)['bin']!r} on PATH)" if env_key else ""
            caveats.append(f"WARNING: cli.bin missing at {cli_bin}{hint}")
        else:
            caveats.append(f"cli.bin: {cli_bin} ({cli_src})")

    # Paths (output_template, csv, log, pidfile, serve_log)
    fmt_base = {"model": mid, "suite": suite_name, "resolution": resolution}
    output_template = str(
        ov.get("output_template")
        or suite.get("output_template")
        or "outputs/{model}/{suite}/{steps}_{seconds}s_seed{seed}/{prompt_id}.mp4"
    )
    # Respect adapter output_naming for standard harness suites unless overridden by suite model_overrides or CLI.
    if (
        ov.get("output_template") is None
        and mid not in (suite_raw.get("model_overrides") or {})
        and suite_name in (adapter.get("output_naming") or {})
    ):
        adapter_out_root = str((adapter.get("paths") or {}).get("outputs_root") or "outputs/{id}").format(
            id=mid, alias=adapter.get("alias", mid)
        )
        naming = str(adapter["output_naming"][suite_name])
        output_template = f"{adapter_out_root}/{naming}"

    csv_tpl = str(ov.get("csv") or suite.get("csv") or "results/{model}/{suite}/runs.csv")
    log_tpl = str(ov.get("log") or suite.get("log") or "results/{model}/{suite}/run.log")
    pid_tpl = str(ov.get("pidfile") or suite.get("pidfile") or "results/{model}/{suite}/run.pid")
    csv_path = _format_path(csv_tpl, **fmt_base)
    log_path = _format_path(log_tpl, **fmt_base)
    pidfile_path = _format_path(pid_tpl, **fmt_base)
    serve_log_path = hl.results_root(adapter) / "serve.log"

    reuse_suite_name = None if ov.get("no_reuse") else suite.get("reuse_suite")
    reuse_csv_path: Path | None = None
    if reuse_suite_name:
        try:
            r_raw, _ = load_suite(str(reuse_suite_name))
            r_merged = _merged_suite_dict(r_raw, mid)
            r_csv_tpl = str(r_merged.get("csv") or "results/{model}/{suite}/runs.csv")
            reuse_csv_path = _format_path(r_csv_tpl, model=mid, suite=str(reuse_suite_name), resolution=resolution)
        except Exception:  # noqa: BLE001
            reuse_csv_path = hl.suite_runs_csv(adapter, str(reuse_suite_name))

    timeout_default = float(ov["timeout_s"]) if ov.get("timeout_s") is not None else float(suite.get("timeout_s") or 1800.0)
    timeout_by_steps = {
        int(k): float(v) for k, v in (suite.get("timeout_s_by_steps") or {}).items()
    }
    if ov.get("timeout_s") is not None:
        timeout_by_steps = {}

    max_retries = int(ov["max_retries"]) if ov.get("max_retries") is not None else int(suite.get("max_retries") or 0)
    if ov.get("no_first_clip_gate"):
        first_clip_max_s = None
    elif ov.get("first_clip_max_s") is not None:
        first_clip_max_s = float(ov["first_clip_max_s"])
    else:
        raw_fc = suite.get("first_clip_max_s")
        first_clip_max_s = float(raw_fc) if raw_fc is not None else None

    min_free_gib = float(ov["min_free_gib"]) if ov.get("min_free_gib") is not None else float(suite.get("min_free_gib") or 5.0)
    min_free_pct = (
        float(ov["min_free_pct"])
        if ov.get("min_free_pct") is not None
        else (float(suite["min_free_pct"]) if suite.get("min_free_pct") is not None else None)
    )
    max_swap_mib = (
        float(ov["max_swap_mib"])
        if ov.get("max_swap_mib") is not None
        else (float(suite["max_swap_mib"]) if suite.get("max_swap_mib") is not None else None)
    )
    swap_limit_mib = (
        float(ov["swap_limit_mib"])
        if ov.get("swap_limit_mib") is not None
        else (float(suite["swap_limit_mib"]) if suite.get("swap_limit_mib") is not None else 40960.0)
    )
    mem_gate_max_wait_s = float(ov.get("mem_gate_max_wait_s") or suite.get("mem_gate_max_wait_s") or 300.0)
    include_wh_columns = bool(suite.get("include_wh_columns", False))
    caffeinate = bool(suite.get("caffeinate", True)) if ov.get("caffeinate") is None else bool(ov["caffeinate"])
    detached = bool(suite.get("detached", False)) if ov.get("detached") is None else bool(ov["detached"])
    limit = int(ov.get("limit") or 0)

    # Read existing CSVs once for dry-run & dedupe planning (read-only).
    existing_main_rows = _read_csv_rows_safe(csv_path)
    reuse_rows = _read_csv_rows_safe(reuse_csv_path) if reuse_csv_path else []

    clips: list[PlannedClip] = []
    for sec in seconds:
        frames = frames_by_seconds[sec]
        for st in steps:
            t_s = float(timeout_by_steps.get(st, timeout_default))
            for seed in seeds:
                for p in prompts:
                    rep_range: list[int | None] = (
                        [None] if repeats == 1 else list(range(1, repeats + 1))
                    )
                    for rep_idx in rep_range:
                        dest = _format_clip_path(
                            output_template,
                            repeats_total=repeats,
                            repeat_index=rep_idx,
                            model=mid,
                            suite=suite_name,
                            steps=st,
                            seconds=sec,
                            seed=seed,
                            prompt_id=p["id"],
                            resolution=resolution,
                        )
                        clip = PlannedClip(
                            kind="main",
                            prompt=p,
                            steps=st,
                            seed=seed,
                            seconds=sec,
                            frames=frames,
                            resolution=resolution,
                            width=width,
                            height=height,
                            repeat_index=rep_idx,
                            dest=dest,
                            csv_path=csv_path,
                            timeout_s=t_s,
                        )
                        if _find_matching_row(
                            existing_main_rows,
                            model_id=mid,
                            prompt_id=p["id"],
                            steps=st,
                            seed=seed,
                            seconds=sec,
                            resolution=resolution,
                            repeat_index=rep_idx,
                        ):
                            clip.status = "skip_csv"
                        elif reuse_rows and rep_idx is None:
                            src = _find_matching_row(
                                reuse_rows,
                                model_id=mid,
                                prompt_id=p["id"],
                                steps=st,
                                seed=seed,
                                seconds=sec,
                                resolution=resolution,
                                repeat_index=None,
                                require_ok_file=True,
                            )
                            if src is not None:
                                clip.status = "reuse_suite"
                                clip.reuse_row = src
                            elif dest.is_file() and dest.stat().st_size > 1024:
                                clip.status = "skip_file"
                        elif dest.is_file() and dest.stat().st_size > 1024:
                            clip.status = "skip_file"
                        clips.append(clip)

    # Optional suite-level repeats_config (e.g. Wan main / main_canary 3x repeats at 8 steps).
    repeat_csv_path: Path | None = None
    repeats_cfg = suite.get("repeats_config")
    if isinstance(repeats_cfg, dict) and not ov.get("no_repeats"):
        rep_steps = int(repeats_cfg.get("steps", 8))
        rep_count = int(repeats_cfg.get("count", 3))
        rep_ids = parse_str_list(repeats_cfg.get("prompt_ids"))
        # Only run repeats when rep_steps is in active steps and prompts overlap
        prompts_by_id = {p["id"]: p for p in prompts}
        active_rep_prompts = [prompts_by_id[pid] for pid in rep_ids if pid in prompts_by_id]
        if active_rep_prompts and rep_steps in steps and rep_count > 0:
            rep_csv_tpl = str(repeats_cfg.get("csv") or "results/{model}/{suite}/repeat_runs.csv")
            repeat_csv_path = _format_path(rep_csv_tpl, **fmt_base)
            existing_rep_rows = _read_csv_rows_safe(repeat_csv_path)
            rep_out_tpl = str(
                repeats_cfg.get("output_template")
                or "outputs/{model}/{suite}/{steps}/repeats/{prompt_id}_r{repeat}.mp4"
            )
            rep_sec = seconds[0]
            rep_frames = frames_by_seconds[rep_sec]
            rep_seed = seeds[0]
            rep_t_s = float(timeout_by_steps.get(rep_steps, timeout_default))
            for p in active_rep_prompts:
                for rep_idx in range(1, rep_count + 1):
                    dest = _format_clip_path(
                        rep_out_tpl,
                        repeats_total=rep_count,
                        repeat_index=rep_idx,
                        model=mid,
                        suite=suite_name,
                        steps=rep_steps,
                        seconds=rep_sec,
                        seed=rep_seed,
                        prompt_id=p["id"],
                        resolution=resolution,
                    )
                    clip = PlannedClip(
                        kind="repeat",
                        prompt=p,
                        steps=rep_steps,
                        seed=rep_seed,
                        seconds=rep_sec,
                        frames=rep_frames,
                        resolution=resolution,
                        width=width,
                        height=height,
                        repeat_index=rep_idx,
                        dest=dest,
                        csv_path=repeat_csv_path,
                        timeout_s=rep_t_s,
                    )
                    if _find_matching_row(
                        existing_rep_rows,
                        model_id=mid,
                        prompt_id=p["id"],
                        steps=rep_steps,
                        seed=rep_seed,
                        seconds=rep_sec,
                        resolution=resolution,
                        repeat_index=rep_idx,
                    ):
                        clip.status = "skip_csv"
                    elif dest.is_file() and dest.stat().st_size > 1024:
                        clip.status = "skip_file"
                    clips.append(clip)

    lat_est = estimate_latency(
        mid,
        steps=steps,
        seconds=seconds,
        width=width,
        height=height,
        frames_by_seconds=frames_by_seconds,
    )

    return ResolvedPlan(
        model_id=mid,
        suite_name=suite_name,
        suite_source=str(suite_path.relative_to(ROOT) if suite_path.is_relative_to(ROOT) else suite_path),
        adapter=adapter,
        backend=backend,
        prompt_set=prompt_set,
        prompts=prompts,
        steps=steps,
        seeds=seeds,
        seconds=seconds,
        frames_by_seconds=frames_by_seconds,
        resolution=resolution,
        width=width,
        height=height,
        repeats=repeats,
        csv_path=csv_path,
        repeat_csv_path=repeat_csv_path,
        log_path=log_path,
        pidfile_path=pidfile_path,
        serve_log_path=serve_log_path,
        output_template=output_template,
        reuse_suite=str(reuse_suite_name) if reuse_suite_name else None,
        reuse_csv_path=reuse_csv_path,
        max_retries=max_retries,
        first_clip_max_s=first_clip_max_s,
        min_free_gib=min_free_gib,
        min_free_pct=min_free_pct,
        max_swap_mib=max_swap_mib,
        swap_limit_mib=swap_limit_mib,
        mem_gate_max_wait_s=mem_gate_max_wait_s,
        allow_exceed_workload=allow_exceed,
        include_wh_columns=include_wh_columns,
        caffeinate=caffeinate,
        detached=detached,
        limit=limit,
        base_url=str(root_cfg.get("base_url") or "http://127.0.0.1:8001"),
        serve_port=int(root_cfg.get("serve_port") or 8001),
        manage_server=bool(root_cfg.get("manage_server", True)),
        clips=clips,
        caveats=caveats,
        latency_estimate=lat_est,
    )


def _rel(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def plan_to_dict(plan: ResolvedPlan) -> dict[str, Any]:
    main_clips = [c for c in plan.clips if c.kind == "main"]
    rep_clips = [c for c in plan.clips if c.kind == "repeat"]
    pending = [c for c in plan.clips if c.status == "pending"]
    if plan.limit:
        pending_after_limit = pending[: plan.limit]
    else:
        pending_after_limit = pending
    skip_csv = sum(1 for c in plan.clips if c.status == "skip_csv")
    skip_file = sum(1 for c in plan.clips if c.status == "skip_file")
    reuse_cnt = sum(1 for c in plan.clips if c.status == "reuse_suite")
    med = plan.latency_estimate.get("median_s")
    est_total_min = round((med * len(pending_after_limit)) / 60.0, 1) if med is not None else None
    sample_outputs = [_rel(c.dest) for c in plan.clips[:3]]
    return {
        "model": plan.model_id,
        "backend": plan.backend,
        "suite": plan.suite_name,
        "suite_source": plan.suite_source,
        "prompt_set": plan.prompt_set,
        "prompt_count": len(plan.prompts),
        "prompt_ids": [p["id"] for p in plan.prompts],
        "steps": plan.steps,
        "seeds": plan.seeds,
        "seconds": plan.seconds,
        "frames_by_seconds": {str(k): v for k, v in plan.frames_by_seconds.items()},
        "resolution": plan.resolution,
        "repeats": plan.repeats,
        "counts": {
            "total": len(plan.clips),
            "main": len(main_clips),
            "repeats": len(rep_clips),
            "skip_csv": skip_csv,
            "skip_file": skip_file,
            "reuse_suite": reuse_cnt,
            "pending": len(pending),
            "to_generate": len(pending_after_limit),
        },
        "paths": {
            "output_template": plan.output_template,
            "sample_outputs": sample_outputs,
            "csv": _rel(plan.csv_path),
            "repeat_csv": _rel(plan.repeat_csv_path),
            "reuse_csv": _rel(plan.reuse_csv_path),
            "log": _rel(plan.log_path),
            "pidfile": _rel(plan.pidfile_path),
            "serve_log": _rel(plan.serve_log_path),
        },
        "gates": {
            "max_retries": plan.max_retries,
            "first_clip_max_s": plan.first_clip_max_s,
            "min_free_gib": plan.min_free_gib,
            "min_free_pct": plan.min_free_pct,
            "max_swap_mib": plan.max_swap_mib,
            "swap_limit_mib": plan.swap_limit_mib,
            "allow_exceed_workload": plan.allow_exceed_workload,
        },
        "execution": {
            "detached": plan.detached,
            "caffeinate": plan.caffeinate,
            "limit": plan.limit,
        },
        "estimate": {
            "per_clip_s": med,
            "basis": plan.latency_estimate.get("basis"),
            "pending_total_min": est_total_min,
            "pending_total_h": round(est_total_min / 60.0, 2) if est_total_min is not None else None,
        },
        "live_system": {
            "free_disk_gib": round(gb.free_gib(), 1),
            **gb.read_live_memory(),
        },
        "caveats": plan.caveats,
    }


def print_dry_run(plan: ResolvedPlan, *, as_json: bool = False) -> None:
    d = plan_to_dict(plan)
    if as_json:
        print(json.dumps(d, indent=2))
        return
    c = d["counts"]
    p = d["paths"]
    e = d["estimate"]
    g = d["gates"]
    s = d["live_system"]
    print("=== GENERATION DRY-RUN PLAN (no server started, no files written) ===")
    print(f"model:       {d['model']} (backend={d['backend']})")
    print(f"suite:       {d['suite']} ({d['suite_source']})")
    print(
        f"prompts:     {d['prompt_set']} ({d['prompt_count']}: "
        f"{d['prompt_ids'][0]}..{d['prompt_ids'][-1]})"
        if d["prompt_ids"]
        else f"prompts:     {d['prompt_set']} (0)"
    )
    print(
        f"grid:        seconds={d['seconds']} frames={d['frames_by_seconds']} "
        f"steps={d['steps']} seeds={d['seeds']} res={d['resolution']} repeats={d['repeats']}"
    )
    print(
        f"clips:       total={c['total']} (main={c['main']}, repeats={c['repeats']}) | "
        f"skip_csv={c['skip_csv']} skip_file={c['skip_file']} reuse={c['reuse_suite']} "
        f"-> to_generate={c['to_generate']}"
    )
    print(f"outputs:     {p['output_template']}")
    if p["sample_outputs"]:
        print(f"  sample:    {p['sample_outputs'][0]}")
    print(f"csv:         {p['csv']}" + (f" (repeats: {p['repeat_csv']})" if p["repeat_csv"] else ""))
    if p["reuse_csv"]:
        print(f"reuse_from:  {plan.reuse_suite} ({p['reuse_csv']})")
    print(f"log/pid:     {p['log']} | {p['pidfile']}")
    print(
        f"gates:       retries={g['max_retries']} first_clip_max_s={g['first_clip_max_s']} "
        f"min_free_gib={g['min_free_gib']} min_free_pct={g['min_free_pct']} "
        f"max_swap_mib={g['max_swap_mib']} swap_limit_mib={g['swap_limit_mib']}"
    )
    print(
        f"live_sys:    disk_free={s['free_disk_gib']} GiB "
        f"mem_free={s['memory_free_pct']}% swap_used={s['swap_used_mib']} MiB"
    )
    if e["per_clip_s"] is not None:
        print(
            f"estimate:    ~{e['per_clip_s']}s/clip ({e['basis']}) -> "
            f"~{e['pending_total_min']} min ({e['pending_total_h']} h) for {c['to_generate']} pending"
        )
    else:
        print(f"estimate:    unknown ({e['basis']})")
    for cav in d["caveats"]:
        print(f"caveat:      {cav}")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def launch_detached(plan: ResolvedPlan, forward_argv: list[str]) -> int:
    """Spawn `scripts/generate.py --foreground ...` detached under caffeinate -i."""
    if plan.pidfile_path.exists():
        try:
            old_pid = int(plan.pidfile_path.read_text().strip())
            if _pid_alive(old_pid):
                print(
                    f"REFUSE: active run pid={old_pid} recorded in {_rel(plan.pidfile_path)}",
                    file=sys.stderr,
                )
                return 2
        except ValueError:
            pass
    csv_utils.ensure_parent(plan.log_path)
    csv_utils.ensure_parent(plan.pidfile_path)

    # Strip --detached / -d and append --foreground so child executes directly.
    cleaned: list[str] = []
    for tok in forward_argv:
        if tok in ("--detached", "-d", "--foreground"):
            continue
        cleaned.append(tok)
    cleaned.append("--foreground")

    py_cmd = [sys.executable, str(ROOT / "scripts" / "generate.py"), *cleaned]
    if plan.caffeinate and shutil.which("caffeinate"):
        cmd = ["caffeinate", "-i", *py_cmd]
    else:
        cmd = py_cmd

    log_f = plan.log_path.open("a")
    log_f.write(
        f"\n===== detached launch {csv_utils.utc_now()} model={plan.model_id} "
        f"suite={plan.suite_name} cmd={' '.join(cmd)} =====\n"
    )
    log_f.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    plan.pidfile_path.write_text(f"{proc.pid}\n")
    print(
        f"LAUNCHED detached pid={proc.pid} model={plan.model_id} suite={plan.suite_name}\n"
        f"  log:     {_rel(plan.log_path)}\n"
        f"  pidfile: {_rel(plan.pidfile_path)}"
    )
    return 0


def _fields_for_clip(plan: ResolvedPlan, clip: PlannedClip) -> list[str]:
    if clip.kind == "repeat":
        return list(csv_utils.REPEAT_FIELDS)
    if plan.include_wh_columns or plan.repeats > 1:
        return list(csv_utils.PROBE_RUNS_FIELDS)
    return list(csv_utils.HARNESS_RUNS_FIELDS)


def _build_row(
    plan: ResolvedPlan,
    clip: PlannedClip,
    *,
    latency: Any,
    mem: dict[str, Any],
    status: str,
    error: str,
    job_id: str,
    attempt: int,
    outcome: str,
    notes: str,
) -> dict[str, Any]:
    # `notes` is human-owned (it counts as "tagged" in the viewer). Harness remarks go to `error` instead.
    if notes and notes not in (error or ""):
        error = f"{error}; {notes}" if error else notes
    return {
        "timestamp": csv_utils.utc_now(),
        "model": plan.model_id,
        "prompt_set": clip.prompt.get("prompt_set", plan.prompt_set),
        "prompt_id": clip.prompt["id"],
        "bucket": clip.prompt.get("bucket", ""),
        "steps": clip.steps,
        "seed": clip.seed,
        "resolution": clip.resolution,
        "width": clip.width,
        "height": clip.height,
        "clip_length_s": clip.seconds,
        "repeat_index": clip.repeat_index if clip.repeat_index is not None else "",
        "latency_s": latency,
        "peak_memory_rss_mib": mem.get("peak_memory_rss_mib", ""),
        "peak_swap_used_mib": mem.get("peak_swap_used_mib", ""),
        "min_memory_free_pct": mem.get("min_memory_free_pct", ""),
        "status": status,
        "error": error[:500] if error else "",
        "output_path": _rel(clip.dest) or str(clip.dest),
        "job_id": job_id,
        "attempt": attempt,
        "gen_outcome": outcome,
        # Human-owned tag column: the harness never fills it (see docs/failure-tags.md).
        "outcome": "",
        "quality_tags": "",
        "safety_behavior": "",
        "notes": "",
    }


def execute_plan(plan: ResolvedPlan) -> int:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    csv_utils.ensure_parent(plan.csv_path)
    csv_utils.ensure_parent(plan.log_path)
    csv_utils.ensure_parent(plan.pidfile_path)
    plan.pidfile_path.write_text(f"{os.getpid()}\n")

    # 1) Materialize reuse_suite rows (no regeneration, no clip copy).
    reused = 0
    for clip in plan.clips:
        if clip.status == "reuse_suite" and clip.reuse_row is not None:
            row = dict(clip.reuse_row)
            row["timestamp"] = csv_utils.utc_now()
            row["job_id"] = f"reused from {plan.reuse_suite}"
            csv_utils.append_csv(clip.csv_path, _fields_for_clip(plan, clip), row)
            reused += 1
            print(
                f"reuse {clip.prompt['id']} steps={clip.steps} seed={clip.seed} "
                f"<- {plan.reuse_suite} path={row.get('output_path')}",
                flush=True,
            )

    # 2) Build worklist of pending or existing-on-disk-without-csv clips.
    worklist = [c for c in plan.clips if c.status in ("pending", "skip_file")]
    if plan.limit:
        pending_only = [c for c in worklist if c.status == "pending"][: plan.limit]
        worklist = pending_only

    free0 = gb.free_gib()
    print(
        f"generate suite={plan.suite_name} model={plan.model_id} backend={plan.backend} "
        f"reused={reused} worklist={len(worklist)} free_gib={free0:.1f} csv={_rel(plan.csv_path)}",
        flush=True,
    )
    with plan.log_path.open("a") as lf:
        lf.write(
            f"\n===== start {csv_utils.utc_now()} suite={plan.suite_name} "
            f"model={plan.model_id} reused={reused} worklist={len(worklist)} =====\n"
        )

    if not worklist:
        print(f"DONE suite={plan.suite_name} model={plan.model_id} nothing to generate", flush=True)
        return 0

    if free0 < plan.min_free_gib:
        print(f"DISK_GATE: free {free0:.1f} GiB < {plan.min_free_gib} GiB; stopping.", flush=True)
        return 5

    use_cli = plan.backend == "cli"
    serve: gb.ServeManager | None = None
    client: gb.ServeClient | None = None
    if not use_cli:
        serve = gb.ServeManager(
            adapter=plan.adapter,
            base_url=plan.base_url,
            serve_port=plan.serve_port,
            serve_log=plan.serve_log_path,
            manage_server=plan.manage_server,
        )
        client = gb.ServeClient(
            base_url=plan.base_url,
            model=str(plan.adapter["alias"]),
            guidance_scale=(plan.adapter.get("generation") or {}).get("guidance_scale"),
        )

    fps_i = int((plan.adapter.get("generation") or {}).get("fps") or 24)
    first_real_done = False
    latencies_ok: list[float] = []
    total = len(worklist)

    for idx, clip in enumerate(worklist, start=1):
        label = (
            f"[{idx}/{total}] {clip.prompt['id']} {clip.seconds}s@{clip.steps} "
            f"seed={clip.seed}"
            + (f" r{clip.repeat_index}" if clip.repeat_index is not None else "")
        )

        # Re-check disk before every clip.
        free_now = gb.free_gib()
        if free_now < plan.min_free_gib:
            print(
                f"DISK_GATE: free {free_now:.1f} GiB < {plan.min_free_gib} GiB before {label}; stopping.",
                flush=True,
            )
            return 5

        # Validate existing file on disk if present; skip if good, regenerate if corrupt.
        if clip.dest.exists():
            bad = gb.validate_mp4(
                clip.dest,
                expect_frames=clip.frames,
                expect_w=clip.width,
                expect_h=clip.height,
                expect_seconds=clip.seconds,
            )
            if bad is None:
                row = _build_row(
                    plan,
                    clip,
                    latency="",
                    mem={},
                    status="skipped",
                    error="",
                    job_id="",
                    attempt=0,
                    outcome="",
                    notes=f"skipped existing good mp4 in {plan.suite_name}",
                )
                csv_utils.append_csv(clip.csv_path, _fields_for_clip(plan, clip), row)
                print(f"{label} skip (existing good mp4)", flush=True)
                continue
            print(f"{label} bad existing mp4 ({bad}); regenerating", flush=True)
            try:
                clip.dest.unlink()
            except OSError:
                pass

        # Pre-clip memory/swap headroom gate.
        if not gb.wait_for_memory_headroom(
            min_free_pct=plan.min_free_pct,
            max_swap_mib=plan.max_swap_mib,
            label=label,
            max_wait_s=plan.mem_gate_max_wait_s,
        ):
            return 6

        clip.dest.parent.mkdir(parents=True, exist_ok=True)

        # Ensure serve is ready for this step setting (serve backend only).
        if not use_cli:
            assert serve is not None
            try:
                serve.ensure_steps(clip.steps)
            except Exception as exc:  # noqa: BLE001
                err_msg = f"serve ensure failed: {exc}"
                row = _build_row(
                    plan,
                    clip,
                    latency="",
                    mem={},
                    status="error",
                    error=err_msg,
                    job_id="",
                    attempt=1,
                    outcome=gb.OUTCOME_CRASH,
                    notes=err_msg,
                )
                csv_utils.append_csv(clip.csv_path, _fields_for_clip(plan, clip), row)
                print(f"{label} outcome=crash ({err_msg})", flush=True)
                if not first_real_done and plan.first_clip_max_s is not None:
                    print("FIRST_CLIP_GATE: serve failed before first clip; stopping.", flush=True)
                    return 3
                continue

        outcome = gb.OUTCOME_CRASH
        status = "error"
        error = ""
        latency = 0.0
        mem: dict[str, Any] = {}
        job_id = ""
        attempt_used = 0
        for attempt in range(1, plan.max_retries + 2):
            attempt_used = attempt
            print(
                f"{label} starting attempt={attempt}/{plan.max_retries + 1} "
                f"(timeout={clip.timeout_s:.0f}s, backend={plan.backend})...",
                flush=True,
            )
            if use_cli:
                outcome, status, error, latency, mem, job_id = gb.run_cli_clip(
                    adapter=plan.adapter,
                    prompt_text=clip.prompt["text"],
                    seed=clip.seed,
                    dest=clip.dest,
                    timeout_s=clip.timeout_s,
                    expect_frames=clip.frames,
                    expect_w=clip.width,
                    expect_h=clip.height,
                    expect_seconds=clip.seconds,
                    fps=fps_i,
                    swap_limit_mib=plan.swap_limit_mib,
                )
            else:
                assert serve is not None and client is not None
                outcome, status, error, latency, mem, job_id = gb.run_serve_clip(
                    serve=serve,
                    client=client,
                    prompt_text=clip.prompt["text"],
                    seconds=clip.seconds,
                    resolution=clip.resolution,
                    seed=clip.seed,
                    dest=clip.dest,
                    timeout_s=clip.timeout_s,
                    expect_frames=clip.frames,
                    expect_w=clip.width,
                    expect_h=clip.height,
                    swap_limit_mib=plan.swap_limit_mib,
                )
            if outcome == gb.OUTCOME_OK:
                break
            if attempt <= plan.max_retries:
                print(
                    f"{label} attempt={attempt} failed ({outcome}: {error[:160]}); retrying...",
                    flush=True,
                )
                try:
                    if clip.dest.exists():
                        clip.dest.unlink()
                except OSError:
                    pass
                time.sleep(2)
                if not use_cli and serve is not None and not serve.health_ok():
                    try:
                        serve.ensure_steps(clip.steps)
                    except Exception as exc:  # noqa: BLE001
                        error = f"serve ensure after retry failed: {exc}"
                        outcome = gb.OUTCOME_CRASH
                        status = "error"
                        break

        row = _build_row(
            plan,
            clip,
            latency=latency,
            mem=mem,
            status=status,
            error=error,
            job_id=job_id,
            attempt=attempt_used,
            outcome=outcome,
            notes="" if outcome == gb.OUTCOME_OK else f"attempts={attempt_used}",
        )
        csv_utils.append_csv(clip.csv_path, _fields_for_clip(plan, clip), row)
        print(
            f"{label} outcome={outcome} latency={latency}s "
            f"rss={mem.get('peak_memory_rss_mib', '')} attempts={attempt_used} "
            f"free_gib={gb.free_gib():.1f}",
            flush=True,
        )
        with plan.log_path.open("a") as lf:
            lf.write(
                f"{csv_utils.utc_now()} {clip.prompt['id']} steps={clip.steps} seed={clip.seed} "
                f"outcome={outcome} latency={latency} attempts={attempt_used} err={error[:200]}\n"
            )

        if outcome == gb.OUTCOME_OK:
            latencies_ok.append(float(latency))

        if not first_real_done:
            first_real_done = True
            if plan.first_clip_max_s is not None:
                if outcome != gb.OUTCOME_OK:
                    print(
                        f"FIRST_CLIP_GATE: first clip failed ({outcome}: {error[:200]}); stopping.",
                        flush=True,
                    )
                    return 3
                if latency > plan.first_clip_max_s:
                    print(
                        f"FIRST_CLIP_GATE: first clip {latency}s > {plan.first_clip_max_s}s; stopping.",
                        flush=True,
                    )
                    return 4
            remaining = total - idx
            eta_s = latency * remaining
            print(
                f"ETA_FROM_FIRST: first_clip={latency}s remaining={remaining} "
                f"~ {eta_s / 3600:.2f}h ({plan.model_id} {plan.suite_name})",
                flush=True,
            )

    mean_lat = round(sum(latencies_ok) / len(latencies_ok), 1) if latencies_ok else None
    print(
        f"DONE suite={plan.suite_name} model={plan.model_id} "
        f"ok={len(latencies_ok)} mean_latency={mean_lat} csv={_rel(plan.csv_path)}",
        flush=True,
    )
    return 0
