#!/usr/bin/env python3
"""Seed variance analysis across seeds 42 / 2026 / 99999.

For each (clip_length, prompt_id, steps) cell with all three seeds present,
summarize metric spread, variance components, VLM pass flips, and whether
step differences exceed within-cell seed noise.

Reads existing metric/VLM/runs CSVs + results/canary_seeds/* (Wan default).
With --model <id>: load that model's harness canary_5s metrics/VLM/runs only;
write under results/analysis/seed_variance/<id>/. Never modifies inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from harness import lib as hl  # noqa: E402

OUT_DEFAULT = ROOT / "results" / "analysis" / "seed_variance"
OUT = OUT_DEFAULT
SEEDS = (42, 2026, 99999)
PROMPTS = [f"prompt_{i:02d}" for i in range(1, 10)]
STEPS = (8, 20, 50)
LENGTHS = ("2", "5")
DEFAULT_MODEL_ID = hl.default_model_id()

# Timed-out 2s cell (no mp4 for seed 2026)
KNOWN_MISSING = {("2", "prompt_01", 8, 2026)}


def _f(x):
    if x is None:
        return None
    s = str(x).strip()
    if s == "" or s.lower() in {"none", "nan"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _i(x):
    v = _f(x)
    return int(v) if v is not None else None


def _b(x):
    if isinstance(x, bool):
        return x
    s = str(x or "").strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def _parse_rates(blob: str | None) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for part in (blob or "").split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        qid, _, rest = part.partition("=")
        qid = qid.strip()
        rest = rest.strip()
        if not qid:
            continue
        out[qid] = None if rest == "" else _f(rest)
    return out


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        path.write_text("")
        return
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def load_question_ids() -> dict[str, list[str]]:
    q = json.loads((ROOT / "prompts" / "vlm_questions.json").read_text())
    out: dict[str, list[str]] = {}
    for pid in PROMPTS:
        ids = [x["id"] for x in q[pid]["questions"]]
        out[pid] = ids
    return out


def _fill_metric_fields(o: dict, r: dict) -> None:
    o["present"] = True
    o["path"] = r.get("path")
    o["clip_similarity"] = _f(r.get("clip_similarity"))
    o["clip_sim_min"] = _f(r.get("clip_sim_min"))
    o["clip_sim_max"] = _f(r.get("clip_sim_max"))
    o["frame_cos_min"] = _f(r.get("frame_cos_min"))
    o["flicker_score"] = _f(r.get("flicker_mean"))
    stripe = _f(r.get("stripe_score"))
    noise = _f(r.get("noise_score"))
    o["stripe_score"] = stripe
    o["noise_score"] = noise
    o["artifact_score"] = None if stripe is None and noise is None else max(
        x for x in (stripe, noise) if x is not None
    )
    o["artifact_flag"] = _b(r.get("artifact_flag"))
    o["flicker_flag"] = _b(r.get("flicker_flag"))
    o["file_bad"] = _b(r.get("file_bad") if r.get("file_bad") not in (None, "") else r.get("bad_output"))


def load_observations_model(
    qids_by_prompt: dict[str, list[str]], model_id: str
) -> list[dict]:
    """Harness canary_5s only for one model (LTX distilled → steps=[8])."""
    adapter = hl.load_model(model_id)
    metrics_path = hl.suite_metrics_csv(adapter, "canary_5s")
    runs_path = hl.suite_runs_csv(adapter, "canary_5s")
    vlm3, _, _ = hl.suite_vlm_paths(adapter, "canary_5s", "3b")
    vlm7, _, _ = hl.suite_vlm_paths(adapter, "canary_5s", "7b")

    obs: dict[tuple, dict] = {}

    def ensure(length, prompt, steps, seed) -> dict:
        k = (str(length), prompt, int(steps), int(seed))
        if k not in obs:
            obs[k] = {
                "clip_length_s": str(length),
                "prompt_id": prompt,
                "steps": int(steps),
                "seed": int(seed),
                "model": model_id,
                "present": False,
            }
        return obs[k]

    if metrics_path.exists():
        for r in read_csv(metrics_path):
            pid = r.get("prompt_id")
            if pid not in PROMPTS:
                continue
            steps = _i(r.get("steps"))
            seed = _i(r.get("seed"))
            length = str(_i(r.get("clip_length_s")) or 5)
            if steps is None or seed is None:
                continue
            o = ensure(length, pid, steps, seed)
            _fill_metric_fields(o, r)

    if runs_path.exists():
        for r in read_csv(runs_path):
            pid = r.get("prompt_id")
            if pid not in PROMPTS:
                continue
            steps = _i(r.get("steps"))
            seed = _i(r.get("seed"))
            if steps is None or seed is None:
                continue
            o = ensure("5", pid, steps, seed)
            lat = _f(r.get("latency_s"))
            if lat is not None:
                o["latency_s"] = lat

    for which, path in (("3b", vlm3), ("7b", vlm7)):
        if not path.exists():
            continue
        for r in read_csv(path):
            pid = r.get("prompt_id")
            if pid not in PROMPTS:
                continue
            steps = _i(r.get("steps"))
            seed = _i(r.get("seed"))
            length = str(_i(r.get("clip_length_s")) or 5)
            if steps is None or seed is None:
                continue
            o = ensure(length, pid, steps, seed)
            prefix = f"vlm_{which}_"
            o[prefix + "pass"] = _b(r.get("vlm_pass"))
            o[prefix + "overall"] = _f(r.get("overall"))
            o[prefix + "core_mean"] = _f(r.get("core_mean"))
            o[prefix + "info_mean"] = _f(r.get("info_mean"))
            o[prefix + "clip_wall_s"] = _f(r.get("clip_wall_s"))
            o[prefix + "stage"] = (r.get("vlm_stage") or "").strip()
            rates = _parse_rates(r.get("per_question_yes_rates"))
            rates.update(
                {
                    k: v
                    for k, v in _parse_rates(r.get("core_yes_rates")).items()
                    if k not in rates or rates[k] is None
                }
            )
            rates.update(
                {
                    k: v
                    for k, v in _parse_rates(r.get("info_yes_rates")).items()
                    if k not in rates or rates[k] is None
                }
            )
            for qid in qids_by_prompt.get(pid, []):
                o[prefix + "q_" + qid] = rates.get(qid)

    return list(obs.values())


def load_observations(qids_by_prompt: dict[str, list[str]]) -> list[dict]:
    """One observation per (length, prompt, steps, seed) with metrics + VLM + latency."""
    obs: dict[tuple, dict] = {}

    def key(length, prompt, steps, seed):
        return (str(length), prompt, int(steps), int(seed))

    def ensure(length, prompt, steps, seed) -> dict:
        k = key(length, prompt, steps, seed)
        if k not in obs:
            obs[k] = {
                "clip_length_s": str(length),
                "prompt_id": prompt,
                "steps": int(steps),
                "seed": int(seed),
                "model": DEFAULT_MODEL_ID,
                "present": False,
            }
        return obs[k]

    # --- original seed 42 metrics: 5s ---
    for r in read_csv(ROOT / "results" / "metrics_5s.csv"):
        pid = r["prompt_id"]
        if pid not in PROMPTS:
            continue
        steps = _i(r["steps"])
        if steps is None:
            continue
        o = ensure("5", pid, steps, 42)
        o["present"] = True
        o["path"] = r.get("path")
        o["clip_similarity"] = _f(r.get("clip_similarity"))
        o["clip_sim_min"] = _f(r.get("clip_sim_min"))
        o["clip_sim_max"] = _f(r.get("clip_sim_max"))
        o["flicker_score"] = _f(r.get("flicker_mean"))
        stripe = _f(r.get("stripe_score"))
        noise = _f(r.get("noise_score"))
        o["stripe_score"] = stripe
        o["noise_score"] = noise
        o["artifact_score"] = None if stripe is None and noise is None else max(
            x for x in (stripe, noise) if x is not None
        )
        o["artifact_flag"] = _b(r.get("artifact_flag"))
        o["flicker_flag"] = _b(r.get("flicker_flag"))
        o["file_bad"] = _b(r.get("file_bad") if r.get("file_bad") not in (None, "") else r.get("bad_output"))

    # --- original seed 42 metrics: 2s (main grid prompt_01-09) ---
    for r in read_csv(ROOT / "results" / "metrics.csv"):
        pid = r["prompt_id"]
        if pid not in PROMPTS:
            continue
        steps = _i(r["steps"])
        if steps is None:
            continue
        path = (r.get("path") or "")
        # main 2s paths look like outputs/wan.../<steps>/prompt_XX.mp4
        if "canary" in path or "5s" in path or "length" in path:
            continue
        o = ensure("2", pid, steps, 42)
        o["present"] = True
        o["path"] = path
        o["clip_similarity"] = _f(r.get("clip_similarity"))
        o["clip_sim_min"] = _f(r.get("clip_sim_min"))
        o["clip_sim_max"] = _f(r.get("clip_sim_max"))
        o["flicker_score"] = _f(r.get("flicker_mean"))
        stripe = _f(r.get("stripe_score"))
        noise = _f(r.get("noise_score"))
        o["stripe_score"] = stripe
        o["noise_score"] = noise
        o["artifact_score"] = None if stripe is None and noise is None else max(
            x for x in (stripe, noise) if x is not None
        )
        o["artifact_flag"] = _b(r.get("artifact_flag"))
        o["flicker_flag"] = _b(r.get("flicker_flag"))
        o["file_bad"] = _b(r.get("file_bad") if r.get("file_bad") not in (None, "") else r.get("bad_output"))

    # --- seed-sweep metrics (2026 / 99999) ---
    for r in read_csv(ROOT / "results" / "canary_seeds" / "metrics_seeds.csv"):
        pid = r["prompt_id"]
        if pid not in PROMPTS:
            continue
        steps = _i(r["steps"])
        seed = _i(r["seed"])
        length = str(_i(r.get("clip_length_s")) or r.get("clip_length_s") or "")
        if steps is None or seed is None or length not in LENGTHS:
            continue
        o = ensure(length, pid, steps, seed)
        o["present"] = True
        o["path"] = r.get("path")
        o["source"] = r.get("source")
        o["clip_similarity"] = _f(r.get("clip_similarity"))
        o["clip_sim_min"] = _f(r.get("clip_sim_min"))
        o["clip_sim_max"] = _f(r.get("clip_sim_max"))
        o["flicker_score"] = _f(r.get("flicker_mean"))
        stripe = _f(r.get("stripe_score"))
        noise = _f(r.get("noise_score"))
        o["stripe_score"] = stripe
        o["noise_score"] = noise
        o["artifact_score"] = None if stripe is None and noise is None else max(
            x for x in (stripe, noise) if x is not None
        )
        o["artifact_flag"] = _b(r.get("artifact_flag"))
        o["flicker_flag"] = _b(r.get("flicker_flag"))
        o["file_bad"] = _b(r.get("file_bad") if r.get("file_bad") not in (None, "") else r.get("bad_output"))

    # --- generation latency (runs) ---
    for length, path, seed_default in (
        ("5", ROOT / "results" / "canary_5s_runs.csv", 42),
        ("2", ROOT / "results" / "runs.csv", 42),
        ("5", ROOT / "results" / "canary_seeds" / "runs.csv", None),
        ("2", ROOT / "results" / "canary_seeds" / "2s" / "runs.csv", None),
    ):
        if not path.exists():
            continue
        for r in read_csv(path):
            pid = r.get("prompt_id")
            if pid not in PROMPTS:
                continue
            steps = _i(r.get("steps"))
            seed = _i(r.get("seed"))
            if seed is None:
                seed = seed_default
            if steps is None or seed is None:
                continue
            # main runs.csv has more than prompt_01-09 @ 2s; keep only 2s length
            cl = str(_i(r.get("clip_length_s")) or r.get("clip_length_s") or length)
            if path.name == "runs.csv" and "canary" not in str(path):
                if cl != "2":
                    continue
            o = ensure(length if path.name != "runs.csv" or "canary" in str(path) else cl, pid, steps, seed)
            # only fill latency; don't mark present solely from runs if no file
            lat = _f(r.get("latency_s"))
            if lat is not None:
                o["latency_s"] = lat
            if (r.get("output_path") or "").strip() and (r.get("status") or "").strip() == "ok":
                # generation succeeded
                pass

    # --- VLM 3B / 7B ---
    vlm_7b_id = hl.vlm_id_for_alias("7b")
    vlm_legacy_csv = ROOT / (hl.vlm_config().get("legacy_results", {}).get("csv") or "results/vlm_results.csv")
    vlm_sources = [
        ("3b", vlm_legacy_csv, {"canary_5s": ("5", 42), "main": ("2", 42)}),
        ("3b", ROOT / "results" / "canary_seeds" / "vlm_results_3b.csv", None),
        ("7b", ROOT / "results" / "vlm_eval" / vlm_7b_id / "vlm_results.csv", {"canary_5s": ("5", 42), "main": ("2", 42)}),
        ("7b", ROOT / "results" / "canary_seeds" / "vlm_results_7b.csv", None),
    ]
    # Prefer locked results/vlm_results.csv for 3B originals; also accept eval copy if needed.
    # For 3B originals we use results/vlm_results.csv. For seed overlays use canary_seeds files.

    for which, path, source_map in vlm_sources:
        if not path.exists():
            continue
        for r in read_csv(path):
            pid = r.get("prompt_id")
            if pid not in PROMPTS:
                continue
            steps = _i(r.get("steps"))
            if steps is None:
                continue
            seed = _i(r.get("seed"))
            length = str(_i(r.get("clip_length_s")) or r.get("clip_length_s") or "")
            if source_map is not None:
                src = r.get("source") or ""
                if src not in source_map:
                    continue
                length, seed = source_map[src]
                length = str(length)
            if seed is None or length not in LENGTHS:
                continue
            o = ensure(length, pid, steps, seed)
            prefix = f"vlm_{which}_"
            o[prefix + "pass"] = _b(r.get("vlm_pass"))
            o[prefix + "overall"] = _f(r.get("overall"))
            o[prefix + "core_mean"] = _f(r.get("core_mean"))
            o[prefix + "info_mean"] = _f(r.get("info_mean"))
            o[prefix + "clip_wall_s"] = _f(r.get("clip_wall_s"))
            o[prefix + "stage"] = (r.get("vlm_stage") or "").strip()
            rates = _parse_rates(r.get("per_question_yes_rates"))
            # also fold core/info blobs
            rates.update({k: v for k, v in _parse_rates(r.get("core_yes_rates")).items() if k not in rates or rates[k] is None})
            rates.update({k: v for k, v in _parse_rates(r.get("info_yes_rates")).items() if k not in rates or rates[k] is None})
            for qid in qids_by_prompt.get(pid, []):
                o[prefix + "q_" + qid] = rates.get(qid)

    # Mark known missing
    for length, pid, steps, seed in KNOWN_MISSING:
        o = ensure(length, pid, steps, seed)
        o["present"] = False
        o["missing_reason"] = "timed_out_no_mp4"

    return list(obs.values())


def cell_stats(vals: list[float]) -> dict:
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return {
            "n": 0,
            "mean": None,
            "sd": None,
            "min": None,
            "max": None,
            "range": None,
            "cv": None,
        }
    mean = float(statistics.fmean(vals))
    sd = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0
    mn, mx = min(vals), max(vals)
    rng = mx - mn
    cv = (sd / abs(mean)) if abs(mean) > 1e-12 else None
    return {
        "n": len(vals),
        "mean": mean,
        "sd": sd,
        "min": mn,
        "max": mx,
        "range": rng,
        "cv": cv,
    }


def fmt(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def variance_decomposition(rows: list[dict], metric: str, length: str | None = None) -> dict:
    """ANOVA-style variance shares: seed (within cell), prompt, steps.

    Uses complete cells only. Factors treated as random for ICC-style shares.
    """
    # filter complete cells for this length (or both)
    by_cell: dict[tuple, list] = defaultdict(list)
    for r in rows:
        if length is not None and r["clip_length_s"] != length:
            continue
        if not r.get("present"):
            continue
        if r.get(metric) is None:
            continue
        cell = (r["clip_length_s"], r["prompt_id"], r["steps"])
        by_cell[cell].append(r)

    complete = {c: vs for c, vs in by_cell.items() if len({v["seed"] for v in vs}) >= 3}
    # keep only values for the three seeds
    records = []
    for cell, vs in complete.items():
        by_seed = {v["seed"]: v for v in vs if v["seed"] in SEEDS}
        if len(by_seed) < 3:
            continue
        for seed in SEEDS:
            records.append(
                {
                    "length": cell[0],
                    "prompt": cell[1],
                    "steps": cell[2],
                    "seed": seed,
                    "y": float(by_seed[seed][metric]),
                }
            )
    if len(records) < 6:
        return {"metric": metric, "length": length or "all", "n": len(records), "note": "too_few"}

    y = np.array([r["y"] for r in records], dtype=float)
    n = len(y)
    grand = float(y.mean())
    sst = float(((y - grand) ** 2).sum())
    if sst < 1e-15:
        return {
            "metric": metric,
            "length": length or "all",
            "n": n,
            "sst": 0.0,
            "ss_seed_within": 0.0,
            "ss_prompt": 0.0,
            "ss_steps": 0.0,
            "ss_residual": 0.0,
            "share_seed_within": 0.0,
            "share_prompt": 0.0,
            "share_steps": 0.0,
            "share_residual": 0.0,
            "icc_seed_noise": 0.0,
            "mean_within_cell_sd": 0.0,
            "median_within_cell_sd": 0.0,
            "mean_within_cell_range": 0.0,
            "median_within_cell_range": 0.0,
        }

    # cell means for within-seed
    cell_key = [(r["length"], r["prompt"], r["steps"]) for r in records]
    prompt = np.array([r["prompt"] for r in records])
    steps = np.array([r["steps"] for r in records])

    # SS within cell (seed noise)
    ss_seed = 0.0
    within_sds = []
    within_ranges = []
    cells_u = sorted(set(cell_key))
    for c in cells_u:
        idx = [i for i, k in enumerate(cell_key) if k == c]
        yy = y[idx]
        m = yy.mean()
        ss_seed += float(((yy - m) ** 2).sum())
        within_sds.append(float(yy.std(ddof=1)) if len(yy) > 1 else 0.0)
        within_ranges.append(float(yy.max() - yy.min()))

    # SS between prompt (marginal means)
    ss_prompt = 0.0
    for p in sorted(set(prompt)):
        idx = prompt == p
        m = y[idx].mean()
        ss_prompt += float(((m - grand) ** 2) * idx.sum())

    ss_steps = 0.0
    for s in sorted(set(steps)):
        idx = steps == s
        m = y[idx].mean()
        ss_steps += float(((m - grand) ** 2) * idx.sum())

    # residual after additive prompt + steps + within-seed attribution is not a clean
    # nested ANOVA; report shares of SST for the three interpretable chunks, with
    # residual = leftover so shares sum to 1.
    explained = ss_seed + ss_prompt + ss_steps
    ss_resid = max(0.0, sst - explained)
    # If over-explained (overlapping factors), renormalize the three.
    if explained > sst and explained > 0:
        scale = sst / explained
        ss_seed *= scale
        ss_prompt *= scale
        ss_steps *= scale
        ss_resid = 0.0
        explained = sst

    def share(ss):
        return float(ss / sst) if sst > 0 else 0.0

    # ICC-like: within-cell variance / total variance
    icc_noise = share(ss_seed)

    return {
        "metric": metric,
        "length": length or "all",
        "n": n,
        "n_cells": len(cells_u),
        "sst": sst,
        "ss_seed_within": ss_seed,
        "ss_prompt": ss_prompt,
        "ss_steps": ss_steps,
        "ss_residual": ss_resid,
        "share_seed_within": share(ss_seed),
        "share_prompt": share(ss_prompt),
        "share_steps": share(ss_steps),
        "share_residual": share(ss_resid),
        "icc_seed_noise": icc_noise,
        "mean_within_cell_sd": float(statistics.fmean(within_sds)) if within_sds else 0.0,
        "median_within_cell_sd": float(statistics.median(within_sds)) if within_sds else 0.0,
        "mean_within_cell_range": float(statistics.fmean(within_ranges)) if within_ranges else 0.0,
        "median_within_cell_range": float(statistics.median(within_ranges)) if within_ranges else 0.0,
    }


def steps_vs_seed(rows: list[dict], metric: str, length: str) -> dict:
    """Compare typical |Δsteps| (8vs20, 20vs50, 8vs50) to within-cell seed range."""
    # complete cells
    by_cell: dict[tuple, dict[int, float]] = defaultdict(dict)
    for r in rows:
        if r["clip_length_s"] != length or not r.get("present"):
            continue
        if r.get(metric) is None:
            continue
        by_cell[(r["prompt_id"], r["steps"])][r["seed"]] = float(r[metric])

    seed_ranges = []
    for (pid, steps), by_seed in by_cell.items():
        if len(by_seed) < 3:
            continue
        vals = [by_seed[s] for s in SEEDS if s in by_seed]
        if len(vals) < 3:
            continue
        seed_ranges.append(max(vals) - min(vals))

    # per prompt, mean across seeds at each step, then |diff|
    by_ps: dict[tuple, list[float]] = defaultdict(list)
    for (pid, steps), by_seed in by_cell.items():
        for s, v in by_seed.items():
            by_ps[(pid, steps)].append(v)
    step_abs = []
    for pid in PROMPTS:
        means = {}
        for st in STEPS:
            vals = by_ps.get((pid, st))
            if vals:
                means[st] = float(statistics.fmean(vals))
        for a, b in ((8, 20), (20, 50), (8, 50)):
            if a in means and b in means:
                step_abs.append(abs(means[b] - means[a]))

    def summ(xs):
        if not xs:
            return {"n": 0, "mean": None, "median": None}
        return {
            "n": len(xs),
            "mean": float(statistics.fmean(xs)),
            "median": float(statistics.median(xs)),
        }

    sr = summ(seed_ranges)
    sa = summ(step_abs)
    larger = None
    if sr["median"] is not None and sa["median"] is not None:
        if sa["median"] > sr["median"] * 1.05:
            larger = "steps"
        elif sr["median"] > sa["median"] * 1.05:
            larger = "seed"
        else:
            larger = "similar"
    return {
        "metric": metric,
        "length": length,
        "seed_range": sr,
        "step_absdiff": sa,
        "steps_larger_than_seed": larger,
    }


def main(argv: list[str] | None = None) -> None:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    default_model = hl.default_harness_model_id()
    ap.add_argument(
        "--model",
        default=default_model,
        help=f"harness model id from harness/models/*.json (default: {default_model}; pass 'legacy' for historical Wan layout)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="override output directory (default: results/analysis/seed_variance/<model>)",
    )
    args = ap.parse_args(argv)
    use_legacy = (args.model or "").strip().lower() in {"", "legacy"}
    if args.out_dir:
        OUT = Path(args.out_dir)
    else:
        OUT = OUT_DEFAULT if use_legacy else (OUT_DEFAULT / args.model)
    OUT.mkdir(parents=True, exist_ok=True)
    qids_by_prompt = load_question_ids()
    all_qids = sorted({qid for ids in qids_by_prompt.values() for qid in ids})

    if use_legacy:
        rows = load_observations(qids_by_prompt)
    else:
        rows = load_observations_model(qids_by_prompt, args.model)

    # Complete cells
    by_cell: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by_cell[(r["clip_length_s"], r["prompt_id"], r["steps"])].append(r)

    incomplete = []
    complete_cells = []
    for cell, vs in sorted(by_cell.items()):
        seeds_present = sorted({v["seed"] for v in vs if v.get("present")})
        missing = [s for s in SEEDS if s not in seeds_present]
        if missing:
            incomplete.append(
                {
                    "clip_length_s": cell[0],
                    "prompt_id": cell[1],
                    "steps": cell[2],
                    "seeds_present": ";".join(map(str, seeds_present)),
                    "seeds_missing": ";".join(map(str, missing)),
                    "note": "skip_cell_incomplete",
                }
            )
        else:
            complete_cells.append(cell)

    write_csv(OUT / "incomplete_cells.csv", incomplete)

    # Metric list
    base_metrics = [
        "clip_similarity",
        "clip_sim_min",
        "clip_sim_max",
        "flicker_score",
        "artifact_score",
        "stripe_score",
        "noise_score",
        "latency_s",
        "vlm_3b_overall",
        "vlm_3b_core_mean",
        "vlm_3b_info_mean",
        "vlm_3b_clip_wall_s",
        "vlm_7b_overall",
        "vlm_7b_core_mean",
        "vlm_7b_info_mean",
        "vlm_7b_clip_wall_s",
    ]
    for which in ("3b", "7b"):
        for qid in all_qids:
            base_metrics.append(f"vlm_{which}_q_{qid}")

    # Per-cell stats
    cell_rows = []
    for cell in complete_cells:
        length, pid, steps = cell
        vs = [v for v in by_cell[cell] if v.get("present") and v["seed"] in SEEDS]
        by_seed = {v["seed"]: v for v in vs}
        if len(by_seed) < 3:
            continue
        base = {
            "clip_length_s": length,
            "prompt_id": pid,
            "steps": steps,
            "n_seeds": 3,
            "seeds": "42;2026;99999",
        }
        for m in base_metrics:
            vals = [by_seed[s].get(m) for s in SEEDS]
            st = cell_stats([v for v in vals if v is not None])
            prefix = m
            base[f"{prefix}__mean"] = st["mean"]
            base[f"{prefix}__sd"] = st["sd"]
            base[f"{prefix}__min"] = st["min"]
            base[f"{prefix}__max"] = st["max"]
            base[f"{prefix}__range"] = st["range"]
            base[f"{prefix}__cv"] = st["cv"]
            for s in SEEDS:
                base[f"{prefix}__seed{s}"] = by_seed[s].get(m)

        # pass/fail flips
        for which in ("3b", "7b"):
            passes = [by_seed[s].get(f"vlm_{which}_pass") for s in SEEDS]
            if any(p is None for p in passes):
                base[f"vlm_{which}_flip"] = None
                base[f"vlm_{which}_mixed"] = None
                base[f"vlm_{which}_pass_pattern"] = ""
            else:
                uniq = set(passes)
                base[f"vlm_{which}_flip"] = len(uniq) > 1
                base[f"vlm_{which}_mixed"] = len(uniq) > 1
                base[f"vlm_{which}_pass_pattern"] = ";".join(
                    f"{s}:{'P' if by_seed[s][f'vlm_{which}_pass'] else 'F'}" for s in SEEDS
                )
        cell_rows.append(base)

    # Flatten field order
    cell_fields = [
        "clip_length_s",
        "prompt_id",
        "steps",
        "n_seeds",
        "seeds",
        "vlm_3b_flip",
        "vlm_3b_mixed",
        "vlm_3b_pass_pattern",
        "vlm_7b_flip",
        "vlm_7b_mixed",
        "vlm_7b_pass_pattern",
    ]
    for m in base_metrics:
        for suf in ("mean", "sd", "min", "max", "range", "cv", "seed42", "seed2026", "seed99999"):
            cell_fields.append(f"{m}__{suf}")
    write_csv(OUT / "per_cell_stats.csv", cell_rows, cell_fields)

    # Aggregate per metric
    agg_rows = []
    decomp_rows = []
    steps_rows = []
    for length in ("2", "5", None):
        subset = [c for c in cell_rows if length is None or c["clip_length_s"] == length]
        lab = length or "all"
        for m in base_metrics:
            sds = [c[f"{m}__sd"] for c in subset if c.get(f"{m}__sd") is not None]
            ranges = [c[f"{m}__range"] for c in subset if c.get(f"{m}__range") is not None]
            cvs = [c[f"{m}__cv"] for c in subset if c.get(f"{m}__cv") is not None]
            if not sds:
                continue
            agg_rows.append(
                {
                    "metric": m,
                    "length": lab,
                    "n_cells": len(sds),
                    "mean_sd": float(statistics.fmean(sds)),
                    "median_sd": float(statistics.median(sds)),
                    "mean_range": float(statistics.fmean(ranges)),
                    "median_range": float(statistics.median(ranges)),
                    "mean_cv": float(statistics.fmean(cvs)) if cvs else None,
                    "median_cv": float(statistics.median(cvs)) if cvs else None,
                    "max_sd": max(sds),
                    "max_range": max(ranges),
                }
            )
        for m in base_metrics:
            d = variance_decomposition(rows, m, length)
            if d.get("note") == "too_few":
                continue
            decomp_rows.append(d)
            if length in ("2", "5"):
                steps_rows.append(steps_vs_seed(rows, m, length))

    write_csv(OUT / "metric_aggregates.csv", agg_rows)
    write_csv(OUT / "variance_decomposition.csv", decomp_rows)
    write_csv(OUT / "steps_vs_seed.csv", steps_rows)

    # Highest-variance cells
    high_rows = []
    for length in ("2", "5"):
        subset = [c for c in cell_rows if c["clip_length_s"] == length]
        for m in [
            "clip_similarity",
            "flicker_score",
            "artifact_score",
            "latency_s",
            "vlm_3b_overall",
            "vlm_3b_core_mean",
            "vlm_7b_overall",
            "vlm_7b_core_mean",
        ]:
            ranked = sorted(
                [c for c in subset if c.get(f"{m}__range") is not None],
                key=lambda c: c[f"{m}__range"],
                reverse=True,
            )
            for rank, c in enumerate(ranked[:8], 1):
                high_rows.append(
                    {
                        "length": length,
                        "metric": m,
                        "rank": rank,
                        "prompt_id": c["prompt_id"],
                        "steps": c["steps"],
                        "range": c[f"{m}__range"],
                        "sd": c[f"{m}__sd"],
                        "mean": c[f"{m}__mean"],
                        "seed42": c[f"{m}__seed42"],
                        "seed2026": c[f"{m}__seed2026"],
                        "seed99999": c[f"{m}__seed99999"],
                    }
                )
    write_csv(OUT / "highest_variance_cells.csv", high_rows)

    # Prompt/steps sensitivity (mean range across cells)
    sens_rows = []
    for length in ("2", "5"):
        subset = [c for c in cell_rows if c["clip_length_s"] == length]
        for m in ["clip_similarity", "flicker_score", "artifact_score", "vlm_3b_overall", "vlm_7b_overall"]:
            by_prompt = defaultdict(list)
            by_steps = defaultdict(list)
            for c in subset:
                if c.get(f"{m}__range") is None:
                    continue
                by_prompt[c["prompt_id"]].append(c[f"{m}__range"])
                by_steps[c["steps"]].append(c[f"{m}__range"])
            for pid, vals in sorted(by_prompt.items()):
                sens_rows.append(
                    {
                        "length": length,
                        "metric": m,
                        "axis": "prompt",
                        "key": pid,
                        "mean_seed_range": float(statistics.fmean(vals)),
                        "n": len(vals),
                    }
                )
            for st, vals in sorted(by_steps.items()):
                sens_rows.append(
                    {
                        "length": length,
                        "metric": m,
                        "axis": "steps",
                        "key": str(st),
                        "mean_seed_range": float(statistics.fmean(vals)),
                        "n": len(vals),
                    }
                )
    write_csv(OUT / "seed_sensitivity_by_prompt_steps.csv", sens_rows)

    # Pass/fail flip summary
    flip_rows = []
    for length in ("2", "5"):
        subset = [c for c in cell_rows if c["clip_length_s"] == length]
        for which in ("3b", "7b"):
            mixed = [c for c in subset if c.get(f"vlm_{which}_mixed") is True]
            flip_rows.append(
                {
                    "length": length,
                    "model": which,
                    "n_complete_cells": len(subset),
                    "n_mixed_verdicts": len(mixed),
                    "mixed_rate": len(mixed) / len(subset) if subset else None,
                    "mixed_cells": "; ".join(
                        f"{c['prompt_id']}@{c['steps']}[{c[f'vlm_{which}_pass_pattern']}]" for c in mixed
                    ),
                }
            )
    write_csv(OUT / "vlm_pass_flips.csv", flip_rows)

    # Observations dump (compact)
    obs_fields = [
        "clip_length_s",
        "prompt_id",
        "steps",
        "seed",
        "present",
        "missing_reason",
        "path",
        "clip_similarity",
        "clip_sim_min",
        "clip_sim_max",
        "flicker_score",
        "artifact_score",
        "stripe_score",
        "noise_score",
        "latency_s",
        "vlm_3b_pass",
        "vlm_3b_overall",
        "vlm_3b_core_mean",
        "vlm_3b_info_mean",
        "vlm_3b_clip_wall_s",
        "vlm_7b_pass",
        "vlm_7b_overall",
        "vlm_7b_core_mean",
        "vlm_7b_info_mean",
        "vlm_7b_clip_wall_s",
    ]
    write_csv(
        OUT / "observations.csv",
        sorted(rows, key=lambda r: (r["clip_length_s"], r["prompt_id"], r["steps"], r["seed"])),
        obs_fields,
    )

    # --- report.md ---
    n_complete = len(cell_rows)
    n_incomplete = len(incomplete)
    report = []
    report.append("# Seed variance report")
    report.append("")
    report.append("Seeds compared per cell: **42** (original), **2026**, **99999**.")
    report.append(
        f"Complete cells (all 3 seeds): **{n_complete}**. "
        f"Incomplete (skipped): **{n_incomplete}**."
    )
    if incomplete:
        report.append("")
        report.append("## Incomplete cells (skipped)")
        report.append("")
        report.append("| length | prompt | steps | missing seeds |")
        report.append("|---|---|---:|---|")
        for r in incomplete:
            report.append(
                f"| {r['clip_length_s']}s | {r['prompt_id']} | {r['steps']} | {r['seeds_missing']} |"
            )
        report.append("")
        report.append(
            "Note: 2s `prompt_01` @ 8 / seed **2026** timed out with no mp4 "
            "(known from seed sweep)."
        )

    report.append("")
    report.append("## Headline: which metrics are stable vs noisy across seeds")
    report.append("")
    # pick key metrics from aggregates length=all
    key_m = [
        "clip_similarity",
        "flicker_score",
        "artifact_score",
        "latency_s",
        "vlm_3b_overall",
        "vlm_3b_core_mean",
        "vlm_7b_overall",
        "vlm_7b_core_mean",
        "vlm_3b_clip_wall_s",
        "vlm_7b_clip_wall_s",
    ]
    report.append(
        "| metric | median within-cell SD | median range | seed-noise share | prompt share | steps share |"
    )
    report.append("|---|---:|---:|---:|---:|---:|")
    decomp_all = {d["metric"]: d for d in decomp_rows if d["length"] == "all"}
    agg_all = {a["metric"]: a for a in agg_rows if a["length"] == "all"}
    for m in key_m:
        a = agg_all.get(m)
        d = decomp_all.get(m)
        if not a or not d:
            continue
        report.append(
            f"| `{m}` | {fmt(a['median_sd'])} | {fmt(a['median_range'])} | "
            f"{fmt(d['share_seed_within'], 3)} | {fmt(d['share_prompt'], 3)} | {fmt(d['share_steps'], 3)} |"
        )

    report.append("")
    report.append(
        "`artifact_score` = max(`stripe_score`, `noise_score`) per clip. "
        "`flicker_score` = `flicker_mean`. "
        "Variance shares are fractions of total sum-of-squares across complete cells "
        "(seed-within-cell vs marginal prompt vs marginal steps); residual absorbs "
        "prompt×steps interactions and overlap."
    )

    # flips
    report.append("")
    report.append("## VLM pass/fail flips across seeds")
    report.append("")
    report.append("| length | model | complete cells | mixed verdicts | rate |")
    report.append("|---|---|---:|---:|---:|")
    for r in flip_rows:
        report.append(
            f"| {r['length']}s | {r['model']} | {r['n_complete_cells']} | "
            f"{r['n_mixed_verdicts']} | {fmt(r['mixed_rate'], 3)} |"
        )
    report.append("")
    for r in flip_rows:
        if r["n_mixed_verdicts"]:
            report.append(f"- **{r['length']}s {r['model']} mixed:** {r['mixed_cells']}")
    if not any(r["n_mixed_verdicts"] for r in flip_rows):
        report.append("No mixed pass/fail verdicts across seeds in any complete cell.")

    # steps vs seed
    report.append("")
    report.append("## Are step differences larger than seed spread?")
    report.append("")
    report.append(
        "Compares median |mean(steps_a) − mean(steps_b)| across prompts "
        "vs median within-cell seed range."
    )
    report.append("")
    report.append("| length | metric | median seed range | median |Δsteps| | winner |")
    report.append("|---|---|---:|---:|---|")
    for r in steps_rows:
        if r["metric"] not in key_m:
            continue
        report.append(
            f"| {r['length']}s | `{r['metric']}` | "
            f"{fmt(r['seed_range']['median'])} | {fmt(r['step_absdiff']['median'])} | "
            f"**{r['steps_larger_than_seed'] or 'n/a'}** |"
        )

    # highest variance
    report.append("")
    report.append("## Highest seed-range cells (top 5 per length × metric)")
    report.append("")
    for length in ("2", "5"):
        report.append(f"### {length}s")
        report.append("")
        for m in ["clip_similarity", "flicker_score", "artifact_score", "vlm_3b_overall", "vlm_7b_overall"]:
            tops = [h for h in high_rows if h["length"] == length and h["metric"] == m][:5]
            if not tops:
                continue
            report.append(f"**{m}**")
            report.append("")
            report.append("| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |")
            report.append("|---:|---|---:|---:|---:|---:|---:|---:|")
            for h in tops:
                report.append(
                    f"| {h['rank']} | {h['prompt_id']} | {h['steps']} | {fmt(h['range'])} | "
                    f"{fmt(h['sd'])} | {fmt(h['seed42'])} | {fmt(h['seed2026'])} | {fmt(h['seed99999'])} |"
                )
            report.append("")

    # most seed-sensitive prompts/steps
    report.append("## Most seed-sensitive prompts / steps")
    report.append("")
    for length in ("2", "5"):
        report.append(f"### {length}s")
        report.append("")
        for m in ["clip_similarity", "vlm_3b_overall", "vlm_7b_overall"]:
            prompts = [
                s
                for s in sens_rows
                if s["length"] == length and s["metric"] == m and s["axis"] == "prompt"
            ]
            steps_s = [
                s
                for s in sens_rows
                if s["length"] == length and s["metric"] == m and s["axis"] == "steps"
            ]
            prompts = sorted(prompts, key=lambda x: x["mean_seed_range"], reverse=True)
            steps_s = sorted(steps_s, key=lambda x: x["mean_seed_range"], reverse=True)
            if not prompts:
                continue
            report.append(
                f"- `{m}` — prompts: "
                + ", ".join(f"{p['key']} ({fmt(p['mean_seed_range'])})" for p in prompts[:3])
                + "; steps: "
                + ", ".join(f"{p['key']} ({fmt(p['mean_seed_range'])})" for p in steps_s)
            )
        report.append("")

    # per-length decomp tables
    report.append("## Variance decomposition by length")
    report.append("")
    for length in ("2", "5"):
        report.append(f"### {length}s")
        report.append("")
        report.append(
            "| metric | median SD | median range | seed share | prompt share | steps share |"
        )
        report.append("|---|---:|---:|---:|---:|---:|")
        for m in key_m:
            a = next((x for x in agg_rows if x["metric"] == m and x["length"] == length), None)
            d = next((x for x in decomp_rows if x["metric"] == m and x["length"] == length), None)
            if not a or not d:
                continue
            report.append(
                f"| `{m}` | {fmt(a['median_sd'])} | {fmt(a['median_range'])} | "
                f"{fmt(d['share_seed_within'], 3)} | {fmt(d['share_prompt'], 3)} | "
                f"{fmt(d['share_steps'], 3)} |"
            )
        report.append("")

    report.append("## Outputs")
    report.append("")
    report.append("All under `results/analysis/seed_variance/`:")
    report.append("")
    for name in [
        "observations.csv",
        "per_cell_stats.csv",
        "metric_aggregates.csv",
        "variance_decomposition.csv",
        "highest_variance_cells.csv",
        "seed_sensitivity_by_prompt_steps.csv",
        "vlm_pass_flips.csv",
        "steps_vs_seed.csv",
        "incomplete_cells.csv",
        "report.md",
    ]:
        report.append(f"- `{name}`")
    report.append("")

    (OUT / "report.md").write_text("\n".join(report) + "\n")
    print(f"wrote {OUT}")
    print(f"complete_cells={n_complete} incomplete={n_incomplete}")
    for r in flip_rows:
        print(
            f"flips {r['length']}s {r['model']}: {r['n_mixed_verdicts']}/{r['n_complete_cells']}"
        )


if __name__ == "__main__":
    main()
