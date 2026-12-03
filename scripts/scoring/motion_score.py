#!/usr/bin/env python3
"""Batch inventory motion-scoring CLI and report generator.

Delegates per-clip CPU Farneback optical flow (~160px wide) to the canonical
atomic scorer in `scripts/scoring/scorers/motion.py::score_motion`.

Writes ONLY:
  results/motion_scores.csv
  results/analysis/motion_score.md

Never modifies originals, runs.csv, or metrics.csv.

Usage:
  .venv/bin/python -u scripts/scoring/motion_score.py
  .venv/bin/python -u scripts/scoring/motion_score.py --limit 5 --out-csv /tmp/m.csv --out-md /tmp/m.md
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "scripts" / "scoring"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from harness import lib as hl  # noqa: E402

OUT_CSV = ROOT / "results" / "motion_scores.csv"
OUT_MD = ROOT / "results" / "analysis" / "motion_score.md"

TARGET_MODELS = set(hl.list_model_ids())
FLOW_WIDTH = 160
DEFAULT_MODEL_ID = hl.default_model_id()

FIELDS = [
    "model",
    "suite_source",
    "prompt_id",
    "bucket",
    "steps",
    "seed",
    "clip_length_s",
    "path",
    "n_frames",
    "n_pairs",
    "width",
    "height",
    "flow_width",
    "flow_mag_mean",
    "flow_mag_p95",
    "flow_mag_mean_norm",  # / diagonal of flow frame
    "flow_mag_p95_norm",
    "flow_mag_mean_per_s",  # length-normalized (mean over pairs, already per-pair)
    "flow_std_over_time",
    "flow_jerk_mean",  # mean |Δ mag| between consecutive pairs
    "global_mag_mean",  # median-flow magnitude
    "local_mag_mean",  # residual after subtracting median flow
    "global_frac",  # global / (global+local+eps)
    "near_static",  # bool: p95_norm below floor
    "warp_err_mean",
    "warp_err_p95",
    "wall_s",
]


def _f(x):
    if x is None or str(x).strip() == "":
        return None
    try:
        return float(x)
    except ValueError:
        return None


def _i(x):
    v = _f(x)
    return int(v) if v is not None else None


def _candidate_run_csvs() -> list[tuple[str, str, Path]]:
    """Discover (model_id, suite_source, csv_path) from harness/models/*.json."""
    out: list[tuple[str, str, Path]] = []
    for adapter in hl.load_all_models():
        mid = str(adapter["id"])
        legacy = (adapter.get("paths") or {}).get("legacy") or {}
        for item in legacy.get("motion_suite_sources") or []:
            rel = legacy.get(item.get("key", ""))
            if rel:
                out.append((mid, str(item["suite_source"]), ROOT / rel))
        if not legacy:
            for suite in ("full_2s", "canary_2s", "canary_5s", "full_5s"):
                out.append((mid, f"{mid}/{suite}", hl.suite_runs_csv(adapter, suite)))
    return out


def inventory() -> list[dict]:
    """Unique existing mp4s for target models from configured runs CSVs."""
    candidates = _candidate_run_csvs()
    by_path: dict[str, dict] = {}
    for default_mid, src, csv_path in candidates:
        if not csv_path.exists():
            continue
        with csv_path.open(newline="") as f:
            for r in csv.DictReader(f):
                rel = (r.get("output_path") or "").strip()
                if not rel:
                    continue
                fp = ROOT / rel
                if not fp.is_file() or fp.stat().st_size < 1024:
                    continue
                mid = (r.get("model") or "").strip() or default_mid
                if mid not in TARGET_MODELS:
                    continue
                # Prefer first occurrence; paths uniquely identify clips.
                if rel in by_path:
                    continue
                length = _f(r.get("clip_length_s")) or _f(r.get("seconds"))
                by_path[rel] = {
                    "model": mid,
                    "suite_source": src,
                    "prompt_id": r.get("prompt_id") or "",
                    "bucket": r.get("bucket") or "",
                    "steps": _i(r.get("steps")),
                    "seed": _i(r.get("seed")),
                    "clip_length_s": length,
                    "path": rel,
                }
    return sorted(by_path.values(), key=lambda d: (d["model"], d["path"]))


def load_tags_by_path() -> dict[str, dict]:
    """Read-only tag fields keyed by output_path from the same runs CSVs."""
    out: dict[str, dict] = {}
    for _, _, csv_path in _candidate_run_csvs():
        if not csv_path.exists():
            continue
        with csv_path.open(newline="") as f:
            for r in csv.DictReader(f):
                rel = (r.get("output_path") or "").strip()
                if not rel or rel in out:
                    continue
                qt = (r.get("quality_tags") or "").strip()
                outcome = (r.get("outcome") or "").strip()
                notes = (r.get("notes") or "").strip()
                if not (qt or outcome or notes):
                    continue
                out[rel] = {
                    "outcome": outcome,
                    "quality_tags": qt,
                    "notes": notes,
                    "model": r.get("model"),
                    "prompt_id": r.get("prompt_id"),
                    "steps": r.get("steps"),
                }
    return out


def load_metrics_by_path() -> dict[str, dict]:
    """Join flicker_max / frame_cos_min when available (read-only)."""
    out: dict[str, dict] = {}
    candidates = [
        ROOT / "results" / "metrics.csv",
        ROOT / "results" / "metrics_5s.csv",
        ROOT / "results" / "canary_seeds" / "metrics_seeds.csv",
    ]
    results = ROOT / "results"
    if results.is_dir():
        for pat in (
            "*/canary_2s/metrics.csv",
            "*/full_2s/metrics.csv",
            "*/canary_5s/metrics.csv",
            "*/full_5s/metrics.csv",
        ):
            candidates.extend(sorted(results.glob(pat)))
    for csv_path in candidates:
        if not csv_path.exists():
            continue
        with csv_path.open(newline="") as f:
            for r in csv.DictReader(f):
                rel = (r.get("path") or "").strip()
                if not rel or rel in out:
                    continue
                out[rel] = {
                    "flicker_max": _f(r.get("flicker_max")),
                    "frame_cos_min": _f(r.get("frame_cos_min")),
                    "clip_similarity": _f(r.get("clip_similarity")),
                }
    return out


def score_clip(path: Path, *, flow_width: int = FLOW_WIDTH) -> dict:
    """Delegate atomic optical-flow scoring to scripts/scoring/scorers/motion.py."""
    from scorers import score_motion

    res = score_motion(path, flow_width=flow_width)
    res.pop("wall_s", None)
    return res


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    return float(np.percentile(np.asarray(xs, dtype=np.float64), p))


def _mean(xs: list[float]) -> float | None:
    return float(statistics.mean(xs)) if xs else None


def write_report(
    rows: list[dict],
    metrics: dict[str, dict],
    tags: dict[str, dict],
) -> None:
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# Motion score exploration (CPU Farneback ~160px)")
    lines.append("")
    lines.append(
        "**AUTOMATIC METRICS — not human judgment.** Cheap optical-flow "
        "summaries. Motion is not quality: clean moving clips score high; "
        "static failure modes score low."
    )
    lines.append("")
    lines.append(f"Clips scored: **{len(rows)}**. Output: `results/motion_scores.csv`.")
    lines.append("")

    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    lines.append("## Distributions by model (flow_mag_p95_norm)")
    lines.append("")
    lines.append("| model | n | mean | p50 | p95 | near_static frac | warp_err_mean |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mid in sorted(by_model):
        rs = by_model[mid]
        xs = [float(r["flow_mag_p95_norm"]) for r in rs]
        ns = sum(1 for r in rs if str(r["near_static"]).lower() in {"true", "1"})
        we = [float(r["warp_err_mean"]) for r in rs]
        lines.append(
            f"| {mid} | {len(rs)} | {_mean(xs):.4f} | {_pct(xs,50):.4f} | "
            f"{_pct(xs,95):.4f} | {ns/len(rs):.2f} | {_mean(we):.4f} |"
        )
    lines.append("")

    lines.append("## By prompt bucket (all models)")
    lines.append("")
    lines.append("| bucket | n | p95_norm mean | global_frac mean | warp_err mean |")
    lines.append("|---|---:|---:|---:|---:|")
    by_b: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_b[r.get("bucket") or "(none)"].append(r)
    for b in sorted(by_b):
        rs = by_b[b]
        lines.append(
            f"| {b} | {len(rs)} | "
            f"{_mean([float(r['flow_mag_p95_norm']) for r in rs]):.4f} | "
            f"{_mean([float(r['global_frac']) for r in rs]):.3f} | "
            f"{_mean([float(r['warp_err_mean']) for r in rs]):.4f} |"
        )
    lines.append("")

    # Correlate with flicker / frame_cos when present
    lines.append("## Relation to flicker_max and frame_cos_min")
    lines.append("")

    def pearson(a: list[float], b: list[float]) -> float | None:
        if len(a) < 5:
            return None
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
        if aa.std() < 1e-12 or bb.std() < 1e-12:
            return None
        return float(np.corrcoef(aa, bb)[0, 1])

    paired_f = []
    paired_c = []
    for r in rows:
        m = metrics.get(r["path"]) or {}
        if m.get("flicker_max") is not None:
            paired_f.append((float(r["flow_mag_p95_norm"]), float(m["flicker_max"]), float(r["warp_err_mean"])))
        if m.get("frame_cos_min") is not None:
            paired_c.append((float(r["flow_mag_p95_norm"]), float(m["frame_cos_min"]), float(r["warp_err_mean"])))

    if paired_f:
        r_pf = pearson([p[0] for p in paired_f], [p[1] for p in paired_f])
        r_wf = pearson([p[2] for p in paired_f], [p[1] for p in paired_f])
        lines.append(
            f"- vs `flicker_max` (n={len(paired_f)}): "
            f"corr(flow_p95_norm)={r_pf if r_pf is not None else '—'}; "
            f"corr(warp_err)={r_wf if r_wf is not None else '—'}."
        )
    else:
        lines.append("- No flicker_max joins available.")
    if paired_c:
        r_pc = pearson([p[0] for p in paired_c], [p[1] for p in paired_c])
        r_wc = pearson([p[2] for p in paired_c], [p[1] for p in paired_c])
        lines.append(
            f"- vs `frame_cos_min` (n={len(paired_c)}): "
            f"corr(flow_p95_norm)={r_pc if r_pc is not None else '—'}; "
            f"corr(warp_err)={r_wc if r_wc is not None else '—'} "
            f"(expect negative if warp/morph tracks low cosine)."
        )
    else:
        lines.append("- No frame_cos_min joins available.")
    lines.append("")

    # Tagged clips of interest (read-only)
    lines.append("## Tagged / noted clips vs clean (read-only tags)")
    lines.append("")
    lines.append(
        "Uses existing `quality_tags` / `outcome` / `notes` only. "
        "Does not invent tags. NOTES mentions: Wan camera_motion "
        "prompt_04–06 @8 nearly incomprehensible; prompt_13 morphs; apple morph."
    )
    lines.append("")

    interesting: list[tuple[str, dict, dict]] = []
    for path, t in tags.items():
        qt = (t.get("quality_tags") or "").lower()
        notes = (t.get("notes") or "").lower()
        outcome = (t.get("outcome") or "").lower()
        pid = t.get("prompt_id") or ""
        steps = str(t.get("steps") or "")
        flag = False
        reason = []
        if "morph" in qt or "morph" in notes:
            flag = True
            reason.append("morph")
        if outcome == "bad_output":
            flag = True
            reason.append("bad_output")
        if pid in {"prompt_04", "prompt_05", "prompt_06"} and steps == "8":
            flag = True
            reason.append("camera_8_notes")
        if pid == "prompt_13" and ("morph" in qt or "subject_missing" in qt or outcome == "bad_output"):
            flag = True
            reason.append("p13_tagged")
        if flag:
            interesting.append((path, t, {"reasons": ";".join(reason)}))

    # Find motion rows for tagged
    by_path_row = {r["path"]: r for r in rows}
    tagged_scores = []
    for path, t, meta in interesting:
        r = by_path_row.get(path)
        if not r:
            continue
        tagged_scores.append((path, t, meta, r))

    # Clean: tagged outcome=ok with no morph/flicker/artifact tags, or untagged with high frame_cos if available
    clean = []
    for r in rows:
        t = tags.get(r["path"])
        if not t:
            continue
        qt = (t.get("quality_tags") or "").lower()
        if (t.get("outcome") or "").lower() == "ok" and not any(
            x in qt for x in ("morph", "flicker", "artifact", "subject_missing", "bad")
        ):
            clean.append(r)

    lines.append(f"Tagged/interesting clips with motion rows: **{len(tagged_scores)}**.")
    lines.append(f"Clean tagged (outcome=ok, no morph/flicker/artifact): **{len(clean)}**.")
    lines.append("")
    if tagged_scores:
        lines.append("| path | prompt | steps | reasons | p95_norm | warp_err | global_frac |")
        lines.append("|---|---|---:|---|---:|---:|---:|")
        for path, t, meta, r in sorted(tagged_scores, key=lambda x: x[0])[:40]:
            lines.append(
                f"| `{path}` | {t.get('prompt_id')} | {t.get('steps')} | {meta['reasons']} | "
                f"{float(r['flow_mag_p95_norm']):.4f} | {float(r['warp_err_mean']):.4f} | "
                f"{float(r['global_frac']):.3f} |"
            )
        lines.append("")

    if tagged_scores and clean:
        t_p95 = [float(r["flow_mag_p95_norm"]) for _, _, _, r in tagged_scores]
        c_p95 = [float(r["flow_mag_p95_norm"]) for r in clean]
        t_w = [float(r["warp_err_mean"]) for _, _, _, r in tagged_scores]
        c_w = [float(r["warp_err_mean"]) for r in clean]
        lines.append(
            f"- flow_p95_norm mean: tagged/interesting **{_mean(t_p95):.4f}** vs clean-ok **{_mean(c_p95):.4f}**"
        )
        lines.append(
            f"- warp_err_mean mean: tagged/interesting **{_mean(t_w):.4f}** vs clean-ok **{_mean(c_w):.4f}**"
        )
    lines.append("")

    lines.append("## What this cannot do")
    lines.append("")
    lines.append(
        "- **Motion ≠ quality.** A sharp pan scores high; a frozen failure scores low — "
        "that does not mean the pan is better."
    )
    lines.append(
        "- Farneback at 160px misses fine tear/morph detail that CLIP `frame_cos_min` or "
        "human tags catch (especially subject morph without large displacement)."
    )
    lines.append(
        "- Global/local split is a heuristic (median flow); rolling shutter / dual subjects confuse it."
    )
    lines.append(
        "- Near-static floor is absolute on normalized flow; prompts that ask for subtle motion may false-trigger."
    )
    lines.append("")
    lines.append("## Recommendation")
    lines.append("")
    lines.append(
        "_Filled after run._ Prefer keeping `flow_mag_p95_norm`, `global_frac`, "
        "`warp_err_mean`, and `near_static` if they separate known bad camera_motion "
        "or morph tags; otherwise treat as diagnostic only and lean on flicker + "
        "`frame_cos_min` for quality."
    )
    lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    global OUT_CSV, OUT_MD
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--flow-width", type=int, default=FLOW_WIDTH)
    ap.add_argument("--out-csv", default=str(OUT_CSV))
    ap.add_argument("--out-md", default=str(OUT_MD))
    args = ap.parse_args(argv)
    try:
        import scorers
    except ImportError:
        scorers = None
    if scorers is None or scorers.score_motion is None:
        print("motion scorer unavailable: scripts/scoring/scorers/motion.py is not shipped in this repo.", file=sys.stderr)
        return 2
    OUT_CSV = Path(args.out_csv)
    OUT_MD = Path(args.out_md)

    clips = inventory()
    if args.limit:
        clips = clips[: args.limit]
    try:
        csv_rel = OUT_CSV.relative_to(ROOT)
    except ValueError:
        csv_rel = OUT_CSV
    print(f"motion-score n={len(clips)} → {csv_rel}", flush=True)

    metrics = load_metrics_by_path()
    tags = load_tags_by_path()
    print(f"joined metrics_paths={len(metrics)} tagged_paths={len(tags)}", flush=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    t_all = time.perf_counter()
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, clip in enumerate(clips, 1):
            t0 = time.perf_counter()
            path = ROOT / clip["path"]
            try:
                sc = score_clip(path, flow_width=args.flow_width)
                err = ""
            except Exception as exc:  # noqa: BLE001
                sc = {k: "" for k in FIELDS if k not in clip}
                err = str(exc)
                print(f"[{i}/{len(clips)}] FAIL {clip['path']}: {exc}", flush=True)
            wall = time.perf_counter() - t0
            row = {
                **{k: clip.get(k, "") for k in (
                    "model", "suite_source", "prompt_id", "bucket", "steps",
                    "seed", "clip_length_s", "path",
                )},
                **sc,
                "wall_s": round(wall, 3),
            }
            # ensure all fields
            out = {k: row.get(k, "") for k in FIELDS}
            w.writerow(out)
            f.flush()
            rows.append(out)
            if not err:
                print(
                    f"[{i}/{len(clips)}] {clip['model']} {clip['prompt_id']} "
                    f"p95n={float(out['flow_mag_p95_norm']):.4f} "
                    f"warp={float(out['warp_err_mean']):.4f} "
                    f"static={out['near_static']} {wall:.2f}s",
                    flush=True,
                )

    write_report(rows, metrics, tags)

    # Strengthen recommendation section with actual numbers
    md = OUT_MD.read_text()
    # compute simple separation signal
    by_path = {r["path"]: r for r in rows}
    tagged_p13 = []
    tagged_cam8 = []
    for path, t in tags.items():
        r = by_path.get(path)
        if not r:
            continue
        qt = (t.get("quality_tags") or "").lower()
        pid = t.get("prompt_id") or ""
        steps = str(t.get("steps") or "")
        if pid == "prompt_13" and (
            "morph" in qt or "subject_missing" in qt or (t.get("outcome") or "") == "bad_output"
        ):
            tagged_p13.append(float(r["warp_err_mean"]))
        if pid in {"prompt_04", "prompt_05", "prompt_06"} and steps == "8" and t.get("model") in (DEFAULT_MODEL_ID, None, ""):
            if r["model"] == DEFAULT_MODEL_ID:
                tagged_cam8.append(float(r["flow_mag_p95_norm"]))

    baseline_short = hl.model_viewer_meta(hl.load_model(DEFAULT_MODEL_ID))["short_name"]
    rec = []
    rec.append("## Recommendation")
    rec.append("")
    if tagged_cam8:
        all_cam = [
            float(r["flow_mag_p95_norm"])
            for r in rows
            if r.get("bucket") == "camera_motion" and r["model"] == DEFAULT_MODEL_ID
        ]
        rec.append(
            f"- {baseline_short} camera_motion prompt_04–06@8 (n={len(tagged_cam8)}): "
            f"mean p95_norm={statistics.mean(tagged_cam8):.4f}; "
            f"all {baseline_short} camera_motion mean={statistics.mean(all_cam):.4f} (n={len(all_cam)}). "
            "Use as a **motion amount** diagnostic, not a quality score."
        )
    if tagged_p13:
        rec.append(
            f"- Tagged prompt_13 morph/missing (n={len(tagged_p13)}): "
            f"mean warp_err={statistics.mean(tagged_p13):.4f}. "
            "Compare to clean warp_err in the table above — if not higher, "
            "**warping_error at 160px does not replace** `frame_cos_min`/human morph tags."
        )
    rec.append(
        "- **Ship as optional diagnostic columns** (`flow_mag_p95_norm`, `global_frac`, "
        "`near_static`, `warp_err_mean`) beside flicker/CLIP — do **not** auto-tag from "
        "motion alone. Near-static is the only quality-adjacent flag (motion prompts "
        "that barely move)."
    )
    rec.append(
        "- Keep quality judgment on flicker + `frame_cos_min` + VLM/human tags; "
        "motion score answers “how much / what kind of motion,” not “is it good.”"
    )
    rec.append("")
    if "## Recommendation" in md:
        pre = md.split("## Recommendation")[0].rstrip() + "\n\n"
        OUT_MD.write_text(pre + "\n".join(rec))
    else:
        OUT_MD.write_text(md.rstrip() + "\n\n" + "\n".join(rec))

    print(
        f"DONE motion-score n={len(rows)} wall={time.perf_counter()-t_all:.1f}s "
        f"csv={OUT_CSV} md={OUT_MD}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
