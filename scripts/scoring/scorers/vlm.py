"""Atomic two-stage VLM yes/no pass scorer via mlx-vlm (zero run/suite state).

Takes only a video file, prompt text (and/or explicit yes/no questions), and config.
Has zero knowledge of generator models, suites, seeds, run directories, or runs.csv.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    REPO_ROOT,
    current_rss_mib,
    peak_rss_mib,
    resolve_vlm_model_spec,
    scorer_config,
)
from .frames import evenly_spaced_indices, extract_frames_to_dir, video_frame_count


def parse_yes_no(text: str) -> str:
    t = (text or "").strip().lower()
    t = re.sub(r"[^a-z\s]", " ", t)
    toks = t.split()
    if not toks:
        return "unknown"
    first = toks[0]
    if first.startswith("yes"):
        return "yes"
    if first.startswith("no"):
        return "no"
    if "yes" in toks[:3]:
        return "yes"
    if "no" in toks[:3]:
        return "no"
    return "unknown"


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def load_question_bank(path: Path | str | None = None, *, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a yes/no question bank JSON file (returns {'preamble', 'by_id', 'by_text'})."""
    cfg = scorer_config("vlm", config)
    default_preamble = str(
        cfg.get("default_preamble")
        or "Answer with only Yes or No. No punctuation, no explanation, no extra words."
    )
    if path is None:
        rel = cfg.get("questions_path") or "prompts/vlm_questions.json"
        qpath = Path(rel)
        if not qpath.is_absolute():
            qpath = REPO_ROOT / qpath
    else:
        qpath = Path(path)

    if not qpath.is_file():
        return {"preamble": default_preamble, "by_id": {}, "by_text": {}}

    data = json.loads(qpath.read_text())
    preamble = (data.get("_meta") or {}).get("preamble") or default_preamble
    by_id: dict[str, dict[str, Any]] = {}
    by_text: dict[str, dict[str, Any]] = {}
    for k, v in data.items():
        if k.startswith("_") or not isinstance(v, dict):
            continue
        by_id[k] = v
        txt = _norm_prompt(str(v.get("text") or ""))
        if txt:
            by_text[txt] = v
    return {"preamble": preamble, "by_id": by_id, "by_text": by_text}


def generic_questions_for_prompt(prompt: str) -> list[dict[str, str]]:
    """Synthesize a clean two-stage yes/no check for any arbitrary prompt text."""
    clean = re.sub(r"\s+", " ", (prompt or "").strip())
    if not clean:
        raise ValueError("score_vlm requires either explicit `questions` or a non-empty `prompt`")
    return [
        {
            "id": "prompt_match",
            "text": f'Does this image clearly show "{clean}"?',
            "kind": "core",
        },
        {
            "id": "not_deformed",
            "text": "Does the main subject look intact and not melted, fused, or badly deformed?",
            "kind": "info",
        },
        {
            "id": "clear_frame",
            "text": "Is the image clear, coherent, and free of severe visual glitches or corruption?",
            "kind": "info",
        },
    ]


def resolve_questions(
    prompt: str | None = None,
    *,
    questions: list[dict[str, Any]] | None = None,
    question_bank: dict[str, Any] | None = None,
    questions_path: Path | str | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], str, str]:
    """Resolve (questions_list, preamble, question_source) from explicit args, bank, or prompt.

    Matching is strictly by explicit `questions` or exact normalized prompt text
    against the question bank; falls back to generic yes/no questions for arbitrary prompts.
    """
    cfg = scorer_config("vlm", config)
    default_preamble = str(
        cfg.get("default_preamble")
        or "Answer with only Yes or No. No punctuation, no explanation, no extra words."
    )
    if questions:
        preamble = (question_bank or {}).get("preamble") or default_preamble
        return list(questions), str(preamble), "explicit"

    bank = question_bank
    if bank is None:
        bank = load_question_bank(questions_path, config=cfg)
    preamble = str(bank.get("preamble") or default_preamble)

    norm = _norm_prompt(prompt or "")
    if norm and norm in (bank.get("by_text") or {}):
        entry = bank["by_text"][norm]
        return list(entry.get("questions") or []), preamble, "question_bank"

    return generic_questions_for_prompt(prompt or ""), preamble, "generic"


@dataclass
class VlmEngine:
    """Reusable mlx-vlm handle loaded from config model spec."""

    model: Any
    processor: Any
    config: Any
    model_id: str
    preamble: str
    max_tokens: int = 4
    temperature: float = 0.0

    @classmethod
    def load(
        cls,
        model_ref: str = "vlm3b",
        *,
        preamble: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> "VlmEngine":
        from mlx_vlm import load as vlm_load

        cfg = scorer_config("vlm", config)
        spec = resolve_vlm_model_spec(model_ref, config=cfg)
        hf_id = spec["hf_id"]
        use_preamble = preamble or str(
            cfg.get("default_preamble")
            or "Answer with only Yes or No. No punctuation, no explanation, no extra words."
        )
        max_tokens = int(cfg.get("max_tokens") or 4)
        temperature = float(cfg.get("temperature") or 0.0)
        t0 = time.time()
        model, processor = vlm_load(hf_id)
        dt = time.time() - t0
        print(
            f"[vlm] loaded {hf_id} in {dt:.1f}s (peak_rss={peak_rss_mib():.0f} MiB)",
            flush=True,
        )
        return cls(
            model=model,
            processor=processor,
            config=model.config,
            model_id=hf_id,
            preamble=use_preamble,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def ask(
        self,
        image_path: Path | str,
        question: str,
        *,
        max_tokens: int | None = None,
        preamble: str | None = None,
    ) -> tuple[str, float]:
        from mlx_vlm import apply_chat_template, generate

        pre = preamble if preamble is not None else self.preamble
        prompt = f"{pre}\n{question}"
        formatted = apply_chat_template(
            self.processor, self.config, prompt, num_images=1
        )
        t0 = time.time()
        result = generate(
            self.model,
            self.processor,
            formatted,
            image=str(image_path),
            temperature=self.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            verbose=False,
        )
        dt = time.time() - t0
        text = getattr(result, "text", None)
        if text is None:
            text = str(result)
        return text, dt


def _rates_by_question(rows: list[dict[str, Any]], qids: list[str]) -> dict[str, float]:
    rates: dict[str, float] = {}
    for qid in qids:
        sub = [r for r in rows if r["question_id"] == qid]
        rates[qid] = (
            sum(1 for r in sub if r["parsed"] == "yes") / len(sub)
            if sub
            else float("nan")
        )
    return rates


def score_vlm(
    video_path: Path | str,
    prompt: str | None = None,
    *,
    model_ref: str = "vlm3b",
    questions: list[dict[str, Any]] | None = None,
    question_bank: dict[str, Any] | None = None,
    questions_path: Path | str | None = None,
    repeats: int | None = None,
    n_frames: int | None = None,
    frame_dir: Path | None = None,
    config: dict[str, Any] | None = None,
    engine: VlmEngine | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the two-stage VLM yes/no pass gate on a single video file.

    Stage 1 asks all `core` questions over `n_frames × repeats`. If any core question
    has Yes-rate < core_yes_rate_threshold, stage 2 (`info`) is skipped and `vlm_pass=False`.
    Otherwise stage 2 runs all `info` questions, and `vlm_pass = (overall >= overall_pass_threshold)`.
    """
    path = Path(video_path)
    cfg = scorer_config("vlm", config)
    use_n_frames = int(n_frames if n_frames is not None else (cfg.get("n_frames") or 5))
    use_repeats = int(repeats if repeats is not None else (cfg.get("repeats") or 2))
    core_thresh = float(cfg.get("core_yes_rate_threshold") or 0.6)
    overall_thresh = float(cfg.get("overall_pass_threshold") or 0.6)

    q_list, preamble, q_source = resolve_questions(
        prompt,
        questions=questions,
        question_bank=question_bank,
        questions_path=questions_path,
        config=cfg,
    )
    core_qs = [q for q in q_list if (q.get("kind") or "info") == "core"]
    info_qs = [q for q in q_list if (q.get("kind") or "info") != "core"]

    eng = (
        engine
        if engine is not None
        else VlmEngine.load(model_ref, preamble=preamble, config=cfg)
    )

    n_total = video_frame_count(path)
    indices = evenly_spaced_indices(n_total, use_n_frames)

    tmp_ctx = None
    if frame_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="vlm_frames_")
        use_frame_dir = Path(tmp_ctx.name)
    else:
        use_frame_dir = Path(frame_dir)

    try:
        frame_paths = extract_frames_to_dir(path, indices, use_frame_dir)
        t0 = time.time()

        def ask_set(qs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for q in qs:
                kind = q.get("kind") or "info"
                for frame_idx, fpath in zip(indices, frame_paths):
                    for run_i in range(1, use_repeats + 1):
                        raw, dt = eng.ask(fpath, q["text"], preamble=preamble)
                        parsed = parse_yes_no(raw)
                        rows.append(
                            {
                                "frame_index": frame_idx,
                                "frame_path": str(fpath),
                                "question_id": q["id"],
                                "question": q["text"],
                                "kind": kind,
                                "run": run_i,
                                "raw_answer": raw.replace("\n", " ").strip(),
                                "parsed": parsed,
                                "seconds": round(dt, 4),
                                "rss_mib_after": round(current_rss_mib() or 0.0, 1),
                                "peak_rss_mib": round(peak_rss_mib(), 1),
                                "model": eng.model_id,
                            }
                        )
                        if verbose:
                            print(
                                f"  [{kind}] f{frame_idx:02d} {q['id']} r{run_i}: "
                                f"{parsed!r} ({dt:.2f}s)",
                                flush=True,
                            )
            return rows

        core_ans = ask_set(core_qs)
        core_rates = _rates_by_question(core_ans, [q["id"] for q in core_qs])
        failed_core = [
            qid for qid, rate in core_rates.items() if rate < core_thresh
        ]

        all_ans = list(core_ans)
        info_rates: dict[str, float] = {}
        overall: float | str = ""
        if failed_core:
            stage = "core_fail"
            vlm_pass = False
        else:
            if verbose and info_qs:
                print("  -- stage 2: info (all core passed) --", flush=True)
            info_ans = ask_set(info_qs)
            all_ans.extend(info_ans)
            info_rates = _rates_by_question(info_ans, [q["id"] for q in info_qs])
            all_rates = {**core_rates, **info_rates}
            overall_f = (
                sum(all_rates.values()) / len(all_rates)
                if all_rates
                else float("nan")
            )
            overall = round(overall_f, 6)
            stage = "overall"
            vlm_pass = bool(overall_f >= overall_thresh)

        per_q_parts = [f"{k}={v:.4f}" for k, v in core_rates.items()]
        for q in info_qs:
            if q["id"] in info_rates:
                per_q_parts.append(f"{q['id']}={info_rates[q['id']]:.4f}")
            else:
                per_q_parts.append(f"{q['id']}=")

        core_mean: float | str = (
            round(sum(core_rates.values()) / len(core_rates), 6) if core_rates else ""
        )
        info_mean: float | str = (
            round(sum(info_rates.values()) / len(info_rates), 6) if info_rates else ""
        )

        return {
            "per_question_yes_rates": ";".join(per_q_parts),
            "vlm_stage": stage,
            "failed_core_ids": ";".join(failed_core),
            "core_yes_rates": ";".join(f"{k}={v:.4f}" for k, v in core_rates.items()),
            "info_yes_rates": (
                ";".join(f"{k}={v:.4f}" for k, v in info_rates.items())
                if info_rates
                else ""
            ),
            "core_mean": core_mean,
            "info_mean": info_mean,
            "overall": overall,
            "vlm_pass": vlm_pass,
            "n_asks": len(all_ans),
            "clip_wall_s": round(time.time() - t0, 2),
            "peak_rss_mib": round(peak_rss_mib(), 1),
            "model": eng.model_id,
            "question_source": q_source,
            "frame_indices": ",".join(str(i) for i in indices),
            "n_frames_video": n_total,
            "answers": all_ans,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
