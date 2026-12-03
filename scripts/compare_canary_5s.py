#!/usr/bin/env python3
"""Automatic metrics head-to-head on matching Canary 5s prompts+seeds.

Defaults to the configured compare pair in harness/config.json (matching cells:
prompt_01–09 × seeds {42,2026,99999} × steps=8). Accepts --model-a / --model-b
to compare any two models from harness/models/*.json. Never modifies inputs.
Label: AUTOMATIC METRICS — not human judgment.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import harness_lib as hl  # noqa: E402

OUT_DIR = ROOT / "results" / "analysis"
SEEDS = (42, 2026, 99999)
PROMPTS = [f"prompt_{i:02d}" for i in range(1, 10)]
DEFAULT_STEPS = 8


def _f(x):
    if x is None or str(x).strip() == "":
        return None
    try:
        return float(x)
    except ValueError:
        return None


def _b(x):
    s = str(x or "").strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def _i(x):
    v = _f(x)
    return int(v) if v is not None else None


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_model_canary_5s(model_id: str, steps: int = DEFAULT_STEPS) -> dict[tuple, dict]:
    """Load Canary 5s metrics, VLM, and latency for any model adapter."""
    adapter = hl.load_model(model_id)
    legacy = (adapter.get("paths") or {}).get("legacy") or {}
    out: dict[tuple, dict] = {}

    if not legacy:
        mpath = hl.suite_metrics_csv(adapter, "canary_5s")
        v3, _, _ = hl.suite_vlm_paths(adapter, "canary_5s", "3b")
        v7, _, _ = hl.suite_vlm_paths(adapter, "canary_5s", "7b")
        runs = hl.suite_runs_csv(adapter, "canary_5s")
        for r in read_csv(mpath):
            pid, seed, st = r.get("prompt_id"), _i(r.get("seed")), _i(r.get("steps"))
            if pid not in PROMPTS or seed not in SEEDS or st != steps:
                continue
            out[(pid, seed)] = {
                "clip": _f(r.get("clip_similarity")),
                "flicker_max": _f(r.get("flicker_max")),
                "flicker_mean": _f(r.get("flicker_mean")),
                "frame_cos_min": _f(r.get("frame_cos_min")),
                "path": r.get("path"),
            }
        for which, path in (("3b", v3), ("7b", v7)):
            for r in read_csv(path):
                pid, seed, st = r.get("prompt_id"), _i(r.get("seed")), _i(r.get("steps"))
                if pid not in PROMPTS or seed not in SEEDS or st != steps:
                    continue
                o = out.setdefault((pid, seed), {})
                o[f"vlm_{which}_pass"] = _b(r.get("vlm_pass"))
        for r in read_csv(runs):
            pid, seed, st = r.get("prompt_id"), _i(r.get("seed")), _i(r.get("steps"))
            if pid not in PROMPTS or seed not in SEEDS or st != steps:
                continue
            o = out.setdefault((pid, seed), {})
            o["latency_s"] = _f(r.get("latency_s"))
            o["status"] = (r.get("status") or "").strip()
        return out

    # Legacy adapter layout (seed 42 in metrics_5s + canary_5s_runs; extra seeds in canary_seeds)
    m5 = hl.legacy_path(adapter, "metrics_5s")
    if m5:
        for r in read_csv(m5):
            pid, st = r.get("prompt_id"), _i(r.get("steps"))
            if pid not in PROMPTS or st != steps:
                continue
            out[(pid, 42)] = {
                "clip": _f(r.get("clip_similarity")),
                "flicker_max": _f(r.get("flicker_max")),
                "flicker_mean": _f(r.get("flicker_mean")),
                "frame_cos_min": _f(r.get("frame_cos_min")),
                "path": r.get("path"),
            }
    c5_runs = hl.legacy_path(adapter, "canary_5s_runs_csv")
    if c5_runs:
        for r in read_csv(c5_runs):
            pid, st = r.get("prompt_id"), _i(r.get("steps"))
            seed = _i(r.get("seed")) or 42
            if pid not in PROMPTS or st != steps or seed != 42:
                continue
            o = out.setdefault((pid, 42), {})
            o["latency_s"] = _f(r.get("latency_s"))
            o["status"] = (r.get("status") or "").strip()
    mseeds = hl.legacy_path(adapter, "metrics_seeds")
    if mseeds:
        for r in read_csv(mseeds):
            if str(_i(r.get("clip_length_s")) or "") != "5":
                continue
            pid, seed, st = r.get("prompt_id"), _i(r.get("seed")), _i(r.get("steps"))
            if pid not in PROMPTS or seed not in (2026, 99999) or st != steps:
                continue
            out[(pid, seed)] = {
                "clip": _f(r.get("clip_similarity")),
                "flicker_max": _f(r.get("flicker_max")),
                "flicker_mean": _f(r.get("flicker_mean")),
                "frame_cos_min": _f(r.get("frame_cos_min")),
                "path": r.get("path"),
            }
    sruns = hl.legacy_path(adapter, "canary_5s_seeds_csv")
    if sruns:
        for r in read_csv(sruns):
            pid, seed, st = r.get("prompt_id"), _i(r.get("seed")), _i(r.get("steps"))
            if pid not in PROMPTS or seed not in (2026, 99999) or st != steps:
                continue
            o = out.setdefault((pid, seed), {})
            o["latency_s"] = _f(r.get("latency_s"))
            o["status"] = (r.get("status") or "").strip()

    vlm_7b_id = hl.vlm_id_for_alias("7b")
    vlm_legacy_csv = ROOT / (
        (hl.vlm_config().get("legacy_results") or {}).get("csv") or "results/vlm_results.csv"
    )
    for which, path, src_filter in (
        ("3b", vlm_legacy_csv, "canary_5s"),
        ("7b", ROOT / "results" / "vlm_eval" / vlm_7b_id / "vlm_results.csv", "canary_5s"),
    ):
        for r in read_csv(path):
            if (r.get("source") or "") != src_filter:
                continue
            pid, st = r.get("prompt_id"), _i(r.get("steps"))
            if pid not in PROMPTS or st != steps:
                continue
            o = out.setdefault((pid, 42), {})
            o[f"vlm_{which}_pass"] = _b(r.get("vlm_pass"))

    for which, key in (("3b", "vlm_results_3b"), ("7b", "vlm_results_7b")):
        path = hl.legacy_path(adapter, key)
        if not path:
            continue
        for r in read_csv(path):
            if str(_i(r.get("clip_length_s")) or "") not in ("5",):
                if "5" not in str(r.get("source") or "") and str(r.get("clip_length_s")) != "5":
                    continue
            pid, seed, st = r.get("prompt_id"), _i(r.get("seed")), _i(r.get("steps"))
            if pid not in PROMPTS or seed not in (2026, 99999) or st != steps:
                continue
            if str(_i(r.get("clip_length_s")) or r.get("clip_length_s") or "") not in ("5", "5.0"):
                src = r.get("source") or ""
                if "5s" not in src:
                    continue
            o = out.setdefault((pid, seed), {})
            o[f"vlm_{which}_pass"] = _b(r.get("vlm_pass"))
    return out


def mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def seed_ranges(by_key: dict[tuple, dict], field: str) -> list[float]:
    """Per-prompt range across 3 seeds."""
    by_prompt: dict[str, list[float]] = defaultdict(list)
    for (pid, _seed), o in by_key.items():
        v = o.get(field)
        if v is not None:
            by_prompt[pid].append(v)
    ranges = []
    for _pid, vs in by_prompt.items():
        if len(vs) >= 2:
            ranges.append(max(vs) - min(vs))
    return ranges


def fmt(x, nd=3):
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def main(argv: list[str] | None = None) -> int:
    default_a, default_b = hl.compare_default_pair()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-a", default=default_a, help="First model id (from harness/models/*.json)")
    ap.add_argument("--model-b", default=default_b, help="Second model id (from harness/models/*.json)")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--stem", default="", help="Output filename stem (without extension)")
    args = ap.parse_args(argv)

    is_ltx_wan_pair = (
        args.model_a == "ltx-2.5-mlx-q8"
        and args.model_b == "wan2.2-ti2v-5b-q8"
        and args.steps == DEFAULT_STEPS
    )
    if is_ltx_wan_pair:
        col_a, col_b = "ltx", "wan"
        label_a, label_b = "LTX", "Wan"
        default_stem = "ltx_vs_wan_canary_5s"
    else:
        col_a, col_b = args.model_a, args.model_b
        label_a = hl.model_viewer_meta(hl.load_model(args.model_a))["short_name"]
        label_b = hl.model_viewer_meta(hl.load_model(args.model_b))["short_name"]
        default_stem = f"{args.model_a}_vs_{args.model_b}_canary_5s"
    stem = args.stem or default_stem

    data_a = load_model_canary_5s(args.model_a, args.steps)
    data_b = load_model_canary_5s(args.model_b, args.steps)
    keys = sorted(set(data_a) & set(data_b))
    rows = []
    for k in keys:
        a, b = data_a[k], data_b[k]
        rows.append(
            {
                "prompt_id": k[0],
                "seed": k[1],
                "steps": args.steps,
                f"{col_a}_clip": a.get("clip"),
                f"{col_b}_clip": b.get("clip"),
                f"{col_a}_flicker_max": a.get("flicker_max"),
                f"{col_b}_flicker_max": b.get("flicker_max"),
                f"{col_a}_frame_cos_min": a.get("frame_cos_min"),
                f"{col_b}_frame_cos_min": b.get("frame_cos_min"),
                f"{col_a}_vlm3_pass": a.get("vlm_3b_pass"),
                f"{col_b}_vlm3_pass": b.get("vlm_3b_pass"),
                f"{col_a}_vlm7_pass": a.get("vlm_7b_pass"),
                f"{col_b}_vlm7_pass": b.get("vlm_7b_pass"),
                f"{col_a}_latency_s": a.get("latency_s"),
                f"{col_b}_latency_s": b.get("latency_s"),
            }
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}.csv"
    if rows:
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    def pass_rate(side, which):
        vals = [r[f"{side}_vlm{which}_pass"] for r in rows]
        known = [v for v in vals if v is not None]
        if not known:
            return None, 0, 0
        return sum(1 for v in known if v) / len(known), sum(1 for v in known if v), len(known)

    a_clip = mean([r[f"{col_a}_clip"] for r in rows])
    b_clip = mean([r[f"{col_b}_clip"] for r in rows])
    a_flick = mean([r[f"{col_a}_flicker_max"] for r in rows])
    b_flick = mean([r[f"{col_b}_flicker_max"] for r in rows])
    a_cos = mean([r[f"{col_a}_frame_cos_min"] for r in rows])
    b_cos = mean([r[f"{col_b}_frame_cos_min"] for r in rows])
    a_lat = mean([r[f"{col_a}_latency_s"] for r in rows])
    b_lat = mean([r[f"{col_b}_latency_s"] for r in rows])
    p3a, n3a, d3a = pass_rate(col_a, "3")
    p3b, n3b, d3b = pass_rate(col_b, "3")
    p7a, n7a, d7a = pass_rate(col_a, "7")
    p7b, n7b, d7b = pass_rate(col_b, "7")

    a_clip_ranges = seed_ranges(data_a, "clip")
    b_clip_ranges = seed_ranges(data_b, "clip")
    a_flick_ranges = seed_ranges(data_a, "flicker_max")
    b_flick_ranges = seed_ranges(data_b, "flicker_max")

    try:
        csv_rel = csv_path.relative_to(ROOT)
    except ValueError:
        csv_rel = csv_path

    md = []
    md.append(f"# AUTOMATIC METRICS — {label_a} vs {label_b} Canary 5s")
    md.append("")
    md.append(f"**Not human judgment.** Matched cells: 9 prompts × seeds {{42, 2026, 99999}} × steps={args.steps}.")
    md.append(f"{label_a} (n={len(data_a)} scored) vs {label_b} (n={len(data_b)} scored).")
    md.append(f"Overlap rows used: **{len(rows)}**.")
    md.append("")
    md.append(f"| metric | {label_a} | {label_b} |")
    md.append("|---|---:|---:|")
    md.append(f"| CLIP mean | {fmt(a_clip, 4)} | {fmt(b_clip, 4)} |")
    md.append(f"| flicker_max mean | {fmt(a_flick, 3)} | {fmt(b_flick, 3)} |")
    md.append(f"| frame_cos_min mean (morph proxy) | {fmt(a_cos, 4)} | {fmt(b_cos, 4)} |")
    md.append(
        f"| VLM 3B pass rate | {fmt(p3a, 3)} ({n3a}/{d3a}) | {fmt(p3b, 3)} ({n3b}/{d3b}) |"
    )
    md.append(
        f"| VLM 7B pass rate | {fmt(p7a, 3)} ({n7a}/{d7a}) | {fmt(p7b, 3)} ({n7b}/{d7b}) |"
    )
    md.append(f"| latency mean (s) | {fmt(a_lat, 1)} | {fmt(b_lat, 1)} |")
    md.append("")
    md.append(f"## Seed-to-seed variance (per-prompt range across 3 seeds @ steps={args.steps})")
    md.append("")
    md.append(f"| metric | {label_a} median range | {label_b} median range |")
    md.append("|---|---:|---:|")
    md.append(
        f"| CLIP | {fmt(statistics.median(a_clip_ranges) if a_clip_ranges else None, 4)} | "
        f"{fmt(statistics.median(b_clip_ranges) if b_clip_ranges else None, 4)} |"
    )
    md.append(
        f"| flicker_max | {fmt(statistics.median(a_flick_ranges) if a_flick_ranges else None, 3)} | "
        f"{fmt(statistics.median(b_flick_ranges) if b_flick_ranges else None, 3)} |"
    )
    md.append("")
    md.append(f"CSV: `{csv_rel}`")
    md.append("")
    report = out_dir / f"{stem}.md"
    report.write_text("\n".join(md) + "\n")
    print(report.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
