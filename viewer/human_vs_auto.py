#!/usr/bin/env python3
"""Read-only comparison of the user's human tags against the automatic checks.

Pure analysis over the clip list that viewer/serve.py builds (human tags, auto metrics,
VLM results) plus results/motion_scores.csv. It never writes tags, CSVs or clips.

Convention: the human label `bad_output` ("human rejected review") is the POSITIVE class and
`ok` ("human accepted") the negative class. Clips with no human outcome are excluded from
every agreement statistic and reported separately.

Optional CLI (writes only new markdown files under results/analysis/):

    python3 viewer/human_vs_auto.py --write-reports
"""
from __future__ import annotations

import csv
import math
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MOTION_CSV = ROOT / "results" / "motion_scores.csv"
# Tracked LTX-only extract of motion_scores.csv (the full file also holds ignored Wan rows).
MOTION_CSV_LTX = ROOT / "results" / "motion_scores_ltx.csv"
ANALYSIS_DIR = ROOT / "results" / "analysis"

REJECT = "bad_output"
ACCEPT = "ok"
SMALL_N = 30
SMALL_POS = 10

VLM3 = "qwen25-vl-3b-4bit"
VLM7 = "qwen25-vl-7b-4bit"

MACHINE_NOTE = re.compile(
    r"^(swap_peak_mib=|min_free_pct=|attempts=\d|skipped existing|reused from|hardlinked from|api_workload_reject)"
)

SCOPE_DEFS = [
    ("all", "All models", lambda m: True),
    ("ltx", "LTX (2.3 + 2.5)", lambda m: "ltx" in m),
    ("ltx-2.3-mlx-q8", "LTX-2.3", lambda m: m == "ltx-2.3-mlx-q8"),
    ("ltx-2.5-mlx-q8", "LTX-2.5", lambda m: m == "ltx-2.5-mlx-q8"),
    ("wan", "Wan", lambda m: "wan" in m),
]


def _num(v):
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def _bool(v):
    if isinstance(v, bool):
        return v
    if v is None or v == "":
        return None
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def wilson(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def auc_score(pos: list[float], neg: list[float]):
    """P(random positive scores higher than random negative); ties count 0.5."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg], key=lambda t: t[0])
    ranks_sum = 0.0
    i = 0
    n = len(allv)
    while i < n:
        j = i
        while j < n and allv[j][0] == allv[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks_sum += avg_rank * sum(1 for t in allv[i:j] if t[1] == 1)
        i = j
    npos, nneg = len(pos), len(neg)
    u = ranks_sum - npos * (npos + 1) / 2.0
    return u / (npos * nneg)


def auc_ci(auc: float, npos: int, nneg: int):
    """Hanley-McNeil 95% interval; rough for small n."""
    if auc is None or npos < 2 or nneg < 2:
        return None
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (npos - 1) * (q1 - auc * auc) + (nneg - 1) * (q2 - auc * auc)) / (npos * nneg)
    se = math.sqrt(max(var, 0.0))
    return [round(max(0.0, auc - 1.96 * se), 3), round(min(1.0, auc + 1.96 * se), 3)]


def best_threshold(pos: list[float], neg: list[float]):
    """Best accuracy over thresholds on an oriented score (predict reject if score >= t). In-sample."""
    if not pos or not neg:
        return None
    vals = sorted(set(pos) | set(neg))
    cands = [vals[0] - 1.0] + [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [vals[-1] + 1.0]
    best = None
    n = len(pos) + len(neg)
    for t in cands:
        tp = sum(1 for v in pos if v >= t)
        fp = sum(1 for v in neg if v >= t)
        acc = (tp + (len(neg) - fp)) / n
        if best is None or acc > best[0] + 1e-12:
            best = (acc, t, tp, fp)
    acc, t, tp, fp = best
    return {"accuracy": acc, "thr": t, "tp": tp, "fp": fp, "fn": len(pos) - tp, "tn": len(neg) - fp}


def _rate(k, n):
    return None if not n else k / n


def _r(x, nd=3):
    return None if x is None else round(x, nd)


def load_motion(path: Path | None = None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in ([path] if path else [MOTION_CSV, MOTION_CSV_LTX]):
        if not p.is_file():
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("path"):
                    out.setdefault(r["path"], r)
    return out


# ---------------------------------------------------------------------------
# signal catalogue (direction is fixed a priori, never fitted to the data)

def _auto_m(c):
    a = c.get("auto")
    return (a or {}).get("metrics") if a else None


def _flag_fn(*keys):
    def fn(ctx):
        m = _auto_m(ctx["clip"])
        if m is None:
            return None
        for k in keys:
            if k in m and m.get(k) not in (None, ""):
                return _bool(m.get(k))
        return None
    return fn


def _any_flag(ctx):
    a = ctx["clip"].get("auto")
    return None if not a else len(a.get("flags") or []) > 0


def _near_static(ctx):
    mo = ctx["motion"]
    return None if not mo else _bool(mo.get("near_static"))


def _vlm_fail(vid):
    def fn(ctx):
        v = (ctx["clip"].get("vlm_by_model") or {}).get(vid)
        if not v or not v.get("status"):
            return None
        return v["status"] != "pass"
    return fn


def _either_vlm(ctx):
    a, b = _vlm_fail(VLM3)(ctx), _vlm_fail(VLM7)(ctx)
    if a is None or b is None:
        return None
    return a or b


def _both_vlm(ctx):
    a, b = _vlm_fail(VLM3)(ctx), _vlm_fail(VLM7)(ctx)
    if a is None or b is None:
        return None
    return a and b


BINARY_SIGNALS = [
    # id, label, group, description, fn
    ("any_auto_flag", "Any auto flag (viewer AUTO badges)", "Auto flags", "flicker / artifact / file bad output badge shown in the viewer", _any_flag),
    ("file_integrity", "File integrity (metrics file_bad)", "Auto flags", "empty, corrupt or unplayable file (file_bad, legacy CSV alias bad_output); NOT the human bad_output tag", _flag_fn("file_bad", "bad_output")),
    ("flicker_flag", "Flicker flag", "Auto flags", "frame-to-frame brightness jumps (metrics.csv flicker_flag)", _flag_fn("flicker_flag")),
    ("artifact_flag", "Artifact flag", "Auto flags", "stripe / noise / chroma-block detector", _flag_fn("artifact_flag")),
    ("stripe_flag", "  stripe check", "Artifact sub-checks", "", _flag_fn("stripe_flag")),
    ("noise_flag", "  noise check", "Artifact sub-checks", "", _flag_fn("noise_flag")),
    ("chroma_default_flag", "  chroma (default)", "Artifact sub-checks", "", _flag_fn("chroma_default_flag")),
    ("chroma_strict_flag", "  chroma (strict)", "Artifact sub-checks", "", _flag_fn("chroma_strict_flag")),
    ("near_static", "Motion: near static", "Motion", "optical-flow near_static (motion_scores.csv)", _near_static),
    ("vlm_3b_fail", "VLM 3B fails", "VLM", "Qwen2.5-VL-3B gate: any status other than pass", _vlm_fail(VLM3)),
    ("vlm_7b_fail", "VLM 7B fails", "VLM", "Qwen2.5-VL-7B gate: any status other than pass", _vlm_fail(VLM7)),
    ("vlm_either_fail", "VLM 3B or 7B fails", "VLM", "either gate fails", _either_vlm),
    ("vlm_both_fail", "VLM 3B and 7B both fail", "VLM", "both gates fail", _both_vlm),
]
BINARY_BY_ID = {s[0]: s for s in BINARY_SIGNALS}

# Signals used to rank disagreements (independent detectors, no composites).
CONSENSUS = ["file_integrity", "flicker_flag", "artifact_flag", "near_static", "vlm_3b_fail", "vlm_7b_fail"]


def _met(key):
    def fn(ctx):
        m = _auto_m(ctx["clip"])
        return None if m is None else _num(m.get(key))
    return fn


def _mo(key):
    def fn(ctx):
        mo = ctx["motion"]
        return None if not mo else _num(mo.get(key))
    return fn


def _vlm_num(vid, key):
    def fn(ctx):
        v = (ctx["clip"].get("vlm_by_model") or {}).get(vid)
        return None if not v else _num(v.get(key))
    return fn


# id, label, group, direction ("low" = lower value predicts human reject), fn
CONTINUOUS_SIGNALS = [
    ("clip_similarity", "CLIP prompt similarity (mean)", "CLIP", "low", _met("clip_similarity")),
    ("clip_sim_min", "CLIP similarity (worst frame)", "CLIP", "low", _met("clip_sim_min")),
    ("frame_cos_min", "Frame-to-frame cosine (min)", "CLIP", "low", _met("frame_cos_min")),
    ("flicker_mean", "Flicker (mean)", "Flicker / chroma", "high", _met("flicker_mean")),
    ("flicker_max", "Flicker (max)", "Flicker / chroma", "high", _met("flicker_max")),
    ("flicker_mad_z", "Flicker (MAD z-score)", "Flicker / chroma", "high", _met("flicker_mad_z")),
    ("stripe_score", "Stripe score", "Flicker / chroma", "high", _met("stripe_score")),
    ("noise_score", "Noise score", "Flicker / chroma", "high", _met("noise_score")),
    ("chroma_strict_max", "Chroma blocks (strict, max)", "Flicker / chroma", "high", _met("chroma_strict_max")),
    ("flow_mag_mean_norm", "Motion: mean flow (normalised)", "Motion", "low", _mo("flow_mag_mean_norm")),
    ("warp_err_mean", "Motion: warp error (mean)", "Motion", "high", _mo("warp_err_mean")),
    ("flow_jerk_mean", "Motion: flow jerk (mean)", "Motion", "high", _mo("flow_jerk_mean")),
    ("vlm_3b_overall", "VLM 3B overall yes-rate", "VLM", "low", _vlm_num(VLM3, "overall")),
    ("vlm_3b_core", "VLM 3B core yes-rate", "VLM", "low", _vlm_num(VLM3, "core_mean")),
    ("vlm_3b_info", "VLM 3B info yes-rate", "VLM", "low", _vlm_num(VLM3, "info_mean")),
    ("vlm_7b_overall", "VLM 7B overall yes-rate", "VLM", "low", _vlm_num(VLM7, "overall")),
    ("vlm_7b_core", "VLM 7B core yes-rate", "VLM", "low", _vlm_num(VLM7, "core_mean")),
    ("vlm_7b_info", "VLM 7B info yes-rate", "VLM", "low", _vlm_num(VLM7, "info_mean")),
]


# ---------------------------------------------------------------------------

def _human_label(tags: dict) -> str:
    o = (tags.get("outcome") or "").strip()
    qt = tags.get("quality_tags") or []
    sb = (tags.get("safety_behavior") or "").strip()
    note = (tags.get("notes") or "").strip()
    human_note = bool(note) and not MACHINE_NOTE.match(note)
    if o == ACCEPT:
        return "ok"
    if o == REJECT:
        return "reject"
    if o:
        return "other"
    if qt or sb or human_note:
        return "tagged_no_outcome"
    return "untagged"


def _prep(clips: list[dict], motion: dict[str, dict]) -> list[dict]:
    rows = []
    for c in clips:
        if not c.get("taggable"):
            continue
        path = (c.get("file") or {}).get("path")
        ctx = {"clip": c, "motion": motion.get(path or "")}
        label = _human_label(c.get("tags") or {})
        bins = {s[0]: s[4](ctx) for s in BINARY_SIGNALS}
        conts = {s[0]: s[4](ctx) for s in CONTINUOUS_SIGNALS}
        rows.append({"clip": c, "ctx": ctx, "label": label, "bin": bins, "cont": conts})
    return rows


def _counts(rows: list[dict]) -> dict:
    def tally(rs):
        t = {"n": len(rs), "ok": 0, "reject": 0, "other": 0, "tagged_no_outcome": 0, "untagged": 0}
        for r in rs:
            t[r["label"]] += 1
        lab = t["ok"] + t["reject"]
        t["labelled"] = lab
        t["reject_rate"] = _r(_rate(t["reject"], lab))
        t["reject_ci"] = wilson(t["reject"], lab)
        return t

    models = sorted({r["clip"]["model"] for r in rows})
    lens = sorted({r["clip"].get("clip_length_s") for r in rows if r["clip"].get("clip_length_s") is not None})
    by_model = [{"model": m, **tally([r for r in rows if r["clip"]["model"] == m])} for m in models]
    by_length = [{"length_s": L, **tally([r for r in rows if r["clip"].get("clip_length_s") == L])} for L in lens]
    by_model_length = [
        {"model": m, "length_s": L, **tally([r for r in rows if r["clip"]["model"] == m and r["clip"].get("clip_length_s") == L])}
        for m in models for L in lens
        if any(r["clip"]["model"] == m and r["clip"].get("clip_length_s") == L for r in rows)
    ]
    ok_with_tags = sum(1 for r in rows if r["label"] == "ok" and (r["clip"]["tags"].get("quality_tags")))
    reject_no_tags = sum(1 for r in rows if r["label"] == "reject" and not r["clip"]["tags"].get("quality_tags"))
    return {
        "total": tally(rows),
        "by_model": by_model,
        "by_length": by_length,
        "by_model_length": by_model_length,
        "ok_with_quality_tags": ok_with_tags,
        "reject_without_quality_tags": reject_no_tags,
    }


def _tag_dist(rows: list[dict]) -> list[dict]:
    names: dict[str, dict] = {}
    for r in rows:
        for t in r["clip"]["tags"].get("quality_tags") or []:
            d = names.setdefault(t, {"tag": t, "n": 0, "in_reject": 0, "in_ok": 0, "in_other": 0, "by_model": {}})
            d["n"] += 1
            if r["label"] == "reject":
                d["in_reject"] += 1
            elif r["label"] == "ok":
                d["in_ok"] += 1
            else:
                d["in_other"] += 1
            d["by_model"][r["clip"]["model"]] = d["by_model"].get(r["clip"]["model"], 0) + 1
    return sorted(names.values(), key=lambda d: -d["n"])


def _binary_stats(rows: list[dict]) -> list[dict]:
    lab = [r for r in rows if r["label"] in ("ok", "reject")]
    n_pos_all = sum(1 for r in lab if r["label"] == "reject")
    out = []
    for sid, label, group, desc, _ in BINARY_SIGNALS:
        ev = [r for r in lab if r["bin"][sid] is not None]
        tp = sum(1 for r in ev if r["bin"][sid] and r["label"] == "reject")
        fp = sum(1 for r in ev if r["bin"][sid] and r["label"] == "ok")
        fn = sum(1 for r in ev if not r["bin"][sid] and r["label"] == "reject")
        tn = sum(1 for r in ev if not r["bin"][sid] and r["label"] == "ok")
        n = tp + fp + fn + tn
        pos, neg = tp + fn, fp + tn
        d = {
            "id": sid, "label": label.strip(), "group": group, "desc": desc,
            "n_eval": n, "n_missing": len(lab) - n, "fired": tp + fp,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "agreement": _r(_rate(tp + tn, n)),
            "agreement_ci": wilson(tp + tn, n),
            "precision": _r(_rate(tp, tp + fp)),
            "precision_ci": wilson(tp, tp + fp),
            "recall": _r(_rate(tp, tp + fn)),
            "recall_ci": wilson(tp, tp + fn),
            "specificity": _r(_rate(tn, tn + fp)),
            "baseline_agreement": _r(_rate(max(pos, neg), n)),
            "small_n": n < SMALL_N or pos < SMALL_POS or neg < SMALL_POS,
        }
        d["lift"] = _r(None if d["agreement"] is None or d["baseline_agreement"] is None else d["agreement"] - d["baseline_agreement"])
        out.append(d)
    return out


def _continuous_stats(rows: list[dict]) -> list[dict]:
    lab = [r for r in rows if r["label"] in ("ok", "reject")]
    out = []
    for sid, label, group, direction, _ in CONTINUOUS_SIGNALS:
        okv = [r["cont"][sid] for r in lab if r["label"] == "ok" and r["cont"][sid] is not None]
        bad = [r["cont"][sid] for r in lab if r["label"] == "reject" and r["cont"][sid] is not None]
        sign = -1.0 if direction == "low" else 1.0
        p = [sign * v for v in bad]
        n_ = [sign * v for v in okv]
        auc = auc_score(p, n_)
        bt = best_threshold(p, n_)
        n = len(okv) + len(bad)
        base = _rate(max(len(okv), len(bad)), n)
        d = {
            "id": sid, "label": label, "group": group, "direction": direction,
            "n_ok": len(okv), "n_reject": len(bad), "n_eval": n, "n_missing": len(lab) - n,
            "ok_mean": _r(statistics.fmean(okv), 4) if okv else None,
            "ok_median": _r(statistics.median(okv), 4) if okv else None,
            "reject_mean": _r(statistics.fmean(bad), 4) if bad else None,
            "reject_median": _r(statistics.median(bad), 4) if bad else None,
            "auc": _r(auc), "auc_ci": auc_ci(auc, len(bad), len(okv)),
            "small_n": n < SMALL_N or len(bad) < SMALL_POS or len(okv) < SMALL_POS,
            "baseline_agreement": _r(base),
        }
        if bt:
            thr = sign * bt["thr"]
            d.update({
                "best_acc": _r(bt["accuracy"]), "best_thr": round(thr, 4),
                "best_rule": ("reject if <= " if direction == "low" else "reject if >= ") + f"{thr:.4g}",
                "best_tp": bt["tp"], "best_fp": bt["fp"], "best_fn": bt["fn"], "best_tn": bt["tn"],
            })
        out.append(d)
    return out


def _tag_recall(rows: list[dict]) -> dict:
    tags = _tag_dist(rows)
    sig_ids = [s[0] for s in BINARY_SIGNALS if not s[2].startswith("Artifact sub")]
    out = []
    for t in tags:
        rs = [r for r in rows if t["tag"] in (r["clip"]["tags"].get("quality_tags") or [])]
        per = {}
        for sid in sig_ids:
            av = [r for r in rs if r["bin"][sid] is not None]
            f = sum(1 for r in av if r["bin"][sid])
            per[sid] = {"fired": f, "n": len(av), "recall": _r(_rate(f, len(av)))}
        out.append({"tag": t["tag"], "n": len(rs), "small_n": len(rs) < 10, "signals": per})
    rej = [r for r in rows if r["label"] == "reject"]
    per = {}
    for sid in sig_ids:
        av = [r for r in rej if r["bin"][sid] is not None]
        f = sum(1 for r in av if r["bin"][sid])
        per[sid] = {"fired": f, "n": len(av), "recall": _r(_rate(f, len(av)))}
    return {"signals": sig_ids, "tags": out, "all_rejects": {"n": len(rej), "signals": per}}


def _clip_summary(r: dict) -> dict:
    c = r["clip"]
    fired = [s for s in CONSENSUS if r["bin"].get(s)]
    avail = [s for s in CONSENSUS if r["bin"].get(s) is not None]
    return {
        "id": c["id"], "model": c["model"], "prompt_id": c["prompt_id"], "seed": c.get("seed"),
        "steps": c.get("steps"), "length_s": c.get("clip_length_s"), "source": c.get("source"),
        "human": c["tags"].get("outcome") or "", "quality_tags": c["tags"].get("quality_tags") or [],
        "human_note": c["tags"].get("notes") or "",
        "fired": fired, "n_fired": len(fired), "n_available": len(avail),
        "vlm_3b_overall": _r(r["cont"].get("vlm_3b_overall")),
        "vlm_7b_overall": _r(r["cont"].get("vlm_7b_overall")),
        "clip_similarity": _r(r["cont"].get("clip_similarity"), 4),
    }


def _disagreements(rows: list[dict], limit: int = 10) -> dict:
    lab = [r for r in rows if r["label"] in ("ok", "reject")]

    def conf_fine(r):
        vs = [r["cont"].get("vlm_3b_overall"), r["cont"].get("vlm_7b_overall")]
        vs = [v for v in vs if v is not None]
        return statistics.fmean(vs) if vs else 0.0

    fn_rows = [r for r in lab if r["label"] == "reject" and sum(1 for s in CONSENSUS if r["bin"].get(s)) == 0
               and any(r["bin"].get(s) is not None for s in CONSENSUS)]
    fn_rows.sort(key=lambda r: (-conf_fine(r), -(r["cont"].get("clip_similarity") or 0)))
    fp_rows = [r for r in lab if r["label"] == "ok" and sum(1 for s in CONSENSUS if r["bin"].get(s)) > 0]
    fp_rows.sort(key=lambda r: (-sum(1 for s in CONSENSUS if r["bin"].get(s)), conf_fine(r)))
    return {
        "false_negatives": [_clip_summary(r) for r in fn_rows[:limit]],
        "false_negatives_total": len(fn_rows),
        "false_positives": [_clip_summary(r) for r in fp_rows[:limit]],
        "false_positives_total": len(fp_rows),
        "rejects_total": sum(1 for r in lab if r["label"] == "reject"),
        "oks_total": sum(1 for r in lab if r["label"] == "ok"),
        "consensus_signals": CONSENSUS,
    }


def _question_stats(rows: list[dict], min_each: int = 3) -> dict:
    lab = [r for r in rows if r["label"] in ("ok", "reject")]
    out = {}
    for vid, short in ((VLM3, "3B"), (VLM7, "7B")):
        per: dict[str, dict] = {}
        for r in lab:
            v = (r["clip"].get("vlm_by_model") or {}).get(vid)
            if not v:
                continue
            kinds = {}
            for k in ("core_yes_rates", "info_yes_rates"):
                for q in v.get(k) or []:
                    kinds[q["id"]] = "core" if k == "core_yes_rates" else "info"
            for q in v.get("per_question_yes_rates") or []:
                if q.get("rate") is None:
                    continue
                d = per.setdefault(q["id"], {"id": q["id"], "kind": kinds.get(q["id"], ""), "ok": [], "bad": [], "prompts": set()})
                d["ok" if r["label"] == "ok" else "bad"].append(q["rate"])
                d["prompts"].add(r["clip"]["prompt_id"])
        res = []
        for d in per.values():
            no, nb = len(d["ok"]), len(d["bad"])
            auc = auc_score([-v for v in d["bad"]], [-v for v in d["ok"]]) if no >= min_each and nb >= min_each else None
            res.append({
                "id": d["id"], "kind": d["kind"], "n_ok": no, "n_reject": nb, "prompts": len(d["prompts"]),
                "ok_mean": _r(statistics.fmean(d["ok"])) if no else None,
                "reject_mean": _r(statistics.fmean(d["bad"])) if nb else None,
                "auc": _r(auc), "eligible": auc is not None,
            })
        elig = sorted([x for x in res if x["eligible"]], key=lambda x: -(x["auc"] if x["auc"] is not None else 0))
        out[short] = {"rows": elig, "n_questions": len(res), "n_ineligible": len(res) - len(elig), "min_each": min_each}
    return out


def _fmt_pct(x):
    return "n/a" if x is None else f"{round(x * 100)}%"


def _takeaways(scope_label: str, counts: dict, binary: list[dict], cont: list[dict], dis: dict, tagrec: dict, tags: list[dict]) -> list[str]:
    t = counts["total"]
    out = []
    lab = t["ok"] + t["reject"]
    if not lab:
        return [f"No human ok/bad_output labels in {scope_label}."]
    out.append(
        f"{lab} clips carry a human ok/bad_output label in {scope_label}: {t['reject']} rejected ({_fmt_pct(t['reject_rate'])}), {t['ok']} accepted."
        + (f" Excluded from agreement stats: {t['untagged']} untagged" if t["untagged"] else " No untagged clips")
        + (f", {t['other']} with another outcome, {t['tagged_no_outcome']} tagged without an outcome." if (t["other"] or t["tagged_no_outcome"]) else ".")
    )
    ms = [m for m in counts["by_model"] if m["labelled"]]
    if len(ms) >= 2:
        ms2 = sorted(ms, key=lambda m: -(m["reject_rate"] or 0))
        a, b = ms2[0], ms2[-1]
        ca, cb = a["reject_ci"], b["reject_ci"]
        overlap = ca and cb and ca[0] <= cb[1] and cb[0] <= ca[1]
        out.append(
            f"Reject rate by model: " + ", ".join(f"{m.get('model_label', m['model'])} {m['reject']}/{m['labelled']} ({_fmt_pct(m['reject_rate'])})" for m in ms2)
            + ("; the gap is within sampling noise (95% intervals overlap)." if overlap else "; the intervals do not overlap.")
        )
    elig = [b for b in binary if b["n_eval"] >= 10 and b["fired"] > 0 and not b["group"].startswith("Artifact sub")]
    if elig:
        best = max(elig, key=lambda b: (b["agreement"] or 0))
        out.append(
            f"Best binary signal by agreement: {best['label']} ({_fmt_pct(best['agreement'])} agreement vs {_fmt_pct(best['baseline_agreement'])} for always guessing the majority; "
            f"precision {_fmt_pct(best['precision'])}, recall {_fmt_pct(best['recall'])}, n={best['n_eval']})."
            + (" Small sample; treat as indicative." if best["small_n"] else "")
        )
        beat = [b for b in elig if (b["lift"] or 0) > 0.02]
        if not beat:
            out.append("No binary signal beats the majority-class baseline by more than 2 points, so none is a reliable stand-in for the human reject label.")
    never = [b["label"] for b in binary if b["n_eval"] and b["fired"] == 0 and not b["group"].startswith("Artifact sub")]
    if never:
        out.append("Never fired on labelled clips: " + ", ".join(never) + ".")
    ce = [c for c in cont if c["auc"] is not None and c["n_eval"] >= 10]
    if ce:
        bestc = max(ce, key=lambda c: c["auc"])
        ci = bestc["auc_ci"]
        sep = ci and ci[0] > 0.5
        out.append(
            f"Strongest continuous separator: {bestc['label']} (AUC {bestc['auc']:.2f}"
            + (f", 95% interval {ci[0]:.2f}-{ci[1]:.2f}" if ci else "")
            + f"; best single threshold accuracy {_fmt_pct(bestc.get('best_acc'))} in-sample vs {_fmt_pct(bestc['baseline_agreement'])} majority baseline). "
            + ("The interval excludes 0.5, so it separates ok from bad_output better than chance." if sep else "The interval includes 0.5, so separation is not clearly better than chance.")
        )
        worst = [c for c in ce if c["auc"] < 0.5 and c["auc_ci"] and c["auc_ci"][1] < 0.5]
        if worst:
            out.append("Wrong-direction metrics (AUC reliably below 0.5, i.e. the hypothesised direction does not hold): " + ", ".join(c["label"] for c in worst) + ".")
    if dis["rejects_total"]:
        out.append(
            f"{dis['false_negatives_total']} of {dis['rejects_total']} human rejects had none of the 6 independent auto detectors firing "
            f"({_fmt_pct(dis['false_negatives_total'] / dis['rejects_total'])} blind spot); {dis['false_positives_total']} of {dis['oks_total']} accepted clips had at least one of them firing (a weak criterion: motion and VLM checks fire often)."
        )
    if tagrec["tags"]:
        sig_ids = [s for s in tagrec["signals"] if s not in ("any_auto_flag", "vlm_either_fail", "vlm_both_fail")]
        fpr = {b["id"]: (None if b["specificity"] is None else 1 - b["specificity"]) for b in binary}
        rows = []
        for tg in tagrec["tags"]:
            if tg["n"] < 5:
                continue
            bs = max(sig_ids, key=lambda s: (tg["signals"][s]["recall"] or 0))
            rows.append((tg["tag"], tg["n"], bs, tg["signals"][bs]["recall"]))
        if rows:
            rows.sort(key=lambda x: -(x[3] or 0))
            out.append(
                "Best single-signal recall per human tag (tags with n>=5): "
                + "; ".join(f"{tg} (n={n}) {BINARY_BY_ID[s][1].strip()} {_fmt_pct(r)} (fires on {_fmt_pct(fpr.get(s))} of ok clips)" for tg, n, s, r in rows)
                + "."
            )
    return out


def analyse(clips: list[dict], motion: dict[str, dict], model_labels: dict[str, str] | None = None) -> dict:
    model_labels = model_labels or {}
    all_rows = _prep(clips, motion)
    scopes = []
    by_scope = {}
    for sid, label, pred in SCOPE_DEFS:
        rows = [r for r in all_rows if pred(r["clip"]["model"])]
        if not rows:
            continue
        counts = _counts(rows)
        for m in counts["by_model"] + counts["by_model_length"]:
            m["model_label"] = model_labels.get(m["model"], m["model"])
        binary = _binary_stats(rows)
        cont = _continuous_stats(rows)
        tagrec = _tag_recall(rows)
        dis = _disagreements(rows)
        tags = _tag_dist(rows)
        scopes.append({"id": sid, "label": label, "n_clips": len(rows), "n_labelled": counts["total"]["labelled"]})
        by_scope[sid] = {
            "id": sid, "label": label,
            "counts": counts, "tag_dist": tags,
            "binary": binary, "continuous": cont,
            "tag_recall": tagrec,
            "disagreements": dis,
            "questions": _question_stats(rows),
            "takeaways": _takeaways(label, counts, binary, cont, dis, tagrec, tags),
        }
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "positive_class": "human bad_output (rejected review)",
        "scopes": scopes,
        "by_scope": by_scope,
        "model_labels": model_labels,
        "motion_matched": sum(1 for r in all_rows if r["ctx"]["motion"]),
        "n_clips": len(all_rows),
        "thresholds": {"small_n": SMALL_N, "small_pos": SMALL_POS},
        "notes": [
            "Positive class = human bad_output. Human ok = negative. Untagged / other / no-outcome clips are excluded from all agreement stats.",
            "Signal directions are fixed in advance (e.g. lower CLIP similarity predicts a reject); AUC below 0.5 means the direction does not hold.",
            "Best-threshold accuracy is in-sample (threshold chosen on the same clips), so it overstates what a held-out threshold would give.",
            "Clips share prompts and seeds across models and lengths, so they are not independent samples; intervals are optimistic.",
            "Human labels are one rater, one pass: ok-with-quality-tags and reject-without-tags rows hint at label ambiguity.",
        ],
    }


# ---------------------------------------------------------------------------
# markdown reports

def _md_pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _md_label(c: dict) -> str:
    return f"{c['model']} {c['prompt_id']} seed {c['seed']} {c['steps']} steps {c['length_s']:g}s"


def render_markdown(result: dict, scope_ids: list[str], title: str, intro: str) -> str:
    L = [f"# {title}", "", intro, "", f"Generated {result['generated_at']} by `viewer/human_vs_auto.py` (read-only; no tags, clips or CSVs were changed).", ""]
    L += ["Convention: human `bad_output` (rejected review) is the positive class; human `ok` is the negative class. Untagged clips are excluded from agreement stats.", ""]
    for sid in scope_ids:
        s = result["by_scope"].get(sid)
        if not s:
            continue
        c = s["counts"]
        t = c["total"]
        L += [f"## {s['label']}", ""]
        L += ["### Human labels", "", "| group | clips | ok | bad_output | other outcome | tagged, no outcome | untagged | reject rate (95% CI) |", "|---|---|---|---|---|---|---|---|"]
        rows = [("all", t)] + [(m["model_label"], m) for m in c["by_model"]] + [(f"{m['model_label']} {m['length_s']:g}s", m) for m in c["by_model_length"]]
        for name, m in rows:
            ci = m["reject_ci"]
            L.append(f"| {name} | {m['n']} | {m['ok']} | {m['reject']} | {m['other']} | {m['tagged_no_outcome']} | {m['untagged']} | {_md_pct(m['reject_rate'])}" + (f" ({ci[0] * 100:.0f}-{ci[1] * 100:.0f}%)" if ci else "") + " |")
        L += ["", "Quality tags (count of clips; split by human label):", "", "| tag | clips | in bad_output | in ok |", "|---|---|---|---|"]
        for d in s["tag_dist"]:
            L.append(f"| {d['tag']} | {d['n']} | {d['in_reject']} | {d['in_ok']} |")
        L += ["", f"Label ambiguity: {c['ok_with_quality_tags']} clips are human `ok` but carry quality tags; {c['reject_without_quality_tags']} are `bad_output` with no quality tag.", ""]
        L += ["### Binary auto signals vs human reject", "", "Fired = signal predicts reject. Baseline = accuracy of always guessing the majority human label.", "",
              "| signal | n | fired | TP | FP | FN | TN | agreement | baseline | precision | recall | small n |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in s["binary"]:
            if b["group"].startswith("Artifact sub") and not b["fired"]:
                continue
            L.append(f"| {b['label']} | {b['n_eval']} | {b['fired']} | {b['tp']} | {b['fp']} | {b['fn']} | {b['tn']} | {_md_pct(b['agreement'])} | {_md_pct(b['baseline_agreement'])} | {_md_pct(b['precision'])} | {_md_pct(b['recall'])} | {'yes' if b['small_n'] else ''} |")
        L += ["", "### Continuous auto metrics", "", "Direction is fixed in advance (low = lower value predicts reject). AUC is P(rejected clip looks worse than accepted clip); 0.5 = chance.", "",
              "| metric | dir | n ok / reject | ok mean (median) | reject mean (median) | AUC (95% CI) | best threshold rule | in-sample acc | baseline |", "|---|---|---|---|---|---|---|---|---|"]
        for m in s["continuous"]:
            if m["auc"] is None:
                continue
            ci = m["auc_ci"]
            L.append(f"| {m['label']} | {m['direction']} | {m['n_ok']} / {m['n_reject']} | {m['ok_mean']} ({m['ok_median']}) | {m['reject_mean']} ({m['reject_median']}) | {m['auc']:.2f}" + (f" ({ci[0]:.2f}-{ci[1]:.2f})" if ci else "") + f" | {m.get('best_rule', '')} | {_md_pct(m.get('best_acc'))} | {_md_pct(m['baseline_agreement'])} |")
        tr = s["tag_recall"]
        sigs = [x for x in tr["signals"] if x in ("flicker_flag", "artifact_flag", "near_static", "vlm_3b_fail", "vlm_7b_fail", "any_auto_flag")]
        L += ["", "### Per human tag: how often each signal fired (recall)", "", "| tag | n | " + " | ".join(BINARY_BY_ID[x][1].strip() for x in sigs) + " |", "|---|---|" + "---|" * len(sigs)]
        for row in [{"tag": "(all bad_output)", "n": tr["all_rejects"]["n"], "signals": tr["all_rejects"]["signals"]}] + tr["tags"]:
            L.append(f"| {row['tag']}{' (small n)' if row.get('small_n') else ''} | {row['n']} | " + " | ".join(f"{row['signals'][x]['fired']}/{row['signals'][x]['n']}" for x in sigs) + " |")
        d = s["disagreements"]
        L += ["", "### Largest human vs auto disagreements", "",
              f"Independent detectors used: {', '.join(d['consensus_signals'])}.", "",
              f"Human rejected, no detector fired ({d['false_negatives_total']} of {d['rejects_total']}); top by how confident the VLMs were that the clip was fine:", ""]
        for c_ in d["false_negatives"]:
            L.append(f"- {_md_label(c_)}: tags {', '.join(c_['quality_tags']) or '(none)'}; VLM 3B {c_['vlm_3b_overall']}, 7B {c_['vlm_7b_overall']}, CLIP {c_['clip_similarity']}")
        L += ["", f"Human accepted, but detectors fired ({d['false_positives_total']} of {d['oks_total']}); top by detectors firing:", ""]
        for c_ in d["false_positives"]:
            L.append(f"- {_md_label(c_)}: fired {', '.join(c_['fired'])}; VLM 3B {c_['vlm_3b_overall']}, 7B {c_['vlm_7b_overall']}")
        L += ["", "### Takeaways (generated from the numbers)", ""] + [f"- {x}" for x in s["takeaways"]] + [""]
    L += ["## Caveats", ""] + [f"- {x}" for x in result["notes"]] + [""]
    return "\n".join(L)


def write_reports(result: dict) -> list[Path]:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    p = ANALYSIS_DIR / "human_vs_auto_ltx.md"
    p.write_text(render_markdown(result, ["ltx", "ltx-2.3-mlx-q8", "ltx-2.5-mlx-q8"], "Human tags vs automatic checks (LTX)",
                                 "Compares the human review tags on the LTX-2.3 and LTX-2.5 clips with the automatic signals: CLIP similarity, flicker/chroma, motion, file integrity, viewer auto flags and the 3B/7B VLM gates."))
    out.append(p)
    p = ANALYSIS_DIR / "human_vs_auto_all_models.md"
    p.write_text(render_markdown(result, ["all", "wan", "ltx"], "Human tags vs automatic checks (all models)",
                                 "Same analysis including the Wan clips. Local only (gitignored)."))
    out.append(p)
    return out


def main() -> int:
    sys.path.insert(0, str(HERE))
    import serve  # noqa: WPS433

    clips = serve.build_data()["clips"]
    labels = {k: v.get("short_name", k) for k, v in serve.hl.viewer_models_payload().get("models", {}).items()}
    result = analyse(clips, load_motion(), labels)
    if "--write-reports" in sys.argv:
        for p in write_reports(result):
            print("wrote", p.relative_to(ROOT))
    else:
        for sid in ("all", "ltx"):
            s = result["by_scope"].get(sid)
            if s:
                print(sid, s["counts"]["total"])
                for t in s["takeaways"]:
                    print(" -", t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
