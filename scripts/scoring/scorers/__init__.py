"""Config-driven atomic scorer registry.

Every scorer is a pure unit taking (video_path, prompt=None, config=None, ...)
and returning a result dict, with no knowledge of generator models, suites,
run directories, seeds, or runs.csv.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .clip import ClipEngine, score_clip, score_clip_adherence
from .config import load_harness_config, resolve_vlm_model_spec, scorer_config
from .flicker import apply_flicker_calibration, score_flicker
from .frames import (
    evenly_spaced_indices,
    extract_frames_to_dir,
    ffprobe_ok,
    file_content_hash,
    file_stat_key,
    read_all_frames,
    read_indexed_frames,
    video_frame_count,
)
try:  # motion.py is not tracked in git; a fresh clone runs without the motion scorer.
    from .motion import score_motion
except ImportError:
    score_motion = None
from .vlm import VlmEngine, load_question_bank, parse_yes_no, resolve_questions, score_vlm


@dataclass(frozen=True)
class ScorerSpec:
    name: str
    kind: str  # "clip" | "flicker" | "motion" | "vlm"
    description: str
    requires_prompt: bool
    heavy_memory: bool  # True for MLX VLM models (one at a time on 24GB)
    fn: Callable[..., dict[str, Any]]
    default_kwargs: dict[str, Any]


def _make_vlm_fn(model_ref: str) -> Callable[..., dict[str, Any]]:
    def _run(
        video_path: Path | str,
        prompt: str | None = None,
        *,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return score_vlm(
            video_path,
            prompt,
            model_ref=model_ref,
            config=config,
            **kwargs,
        )

    return _run


def build_registry(config_path: Path | None = None) -> dict[str, ScorerSpec]:
    """Build the scorer registry from harness/config.json."""
    raw = load_harness_config(config_path)
    scorers_cfg = raw.get("scorers") or {}
    vlm_cfg = scorers_cfg.get("vlm") or {}
    vlm_models = vlm_cfg.get("models") or {
        "vlm3b": {"alias": "3b", "registry_id": "qwen25-vl-3b-4bit"},
        "vlm7b": {"alias": "7b", "registry_id": "qwen25-vl-7b-4bit"},
    }

    reg: dict[str, ScorerSpec] = {
        "clip": ScorerSpec(
            name="clip",
            kind="clip",
            description="CLIP prompt-frame cosine similarity + inter-frame frame_cos",
            requires_prompt=False,
            heavy_memory=False,
            fn=score_clip,
            default_kwargs={},
        ),
        "flicker": ScorerSpec(
            name="flicker",
            kind="flicker",
            description="Readability, brightness flicker mean/max, chroma blobs, stripe, noise",
            requires_prompt=False,
            heavy_memory=False,
            fn=score_flicker,
            default_kwargs={},
        ),
    }
    if score_motion is not None:
        reg["motion"] = ScorerSpec(
            name="motion",
            kind="motion",
            description="CPU Farneback optical flow magnitude, global/local split, jerk, warp error",
            requires_prompt=False,
            heavy_memory=False,
            fn=score_motion,
            default_kwargs={},
        )

    for key in vlm_models:
        try:
            spec = resolve_vlm_model_spec(key, config_path=config_path)
            desc = f"Two-stage VLM yes/no pass gate ({spec['hf_id']})"
        except KeyError:
            desc = f"Two-stage VLM yes/no pass gate ({key})"
        reg[key] = ScorerSpec(
            name=key,
            kind="vlm",
            description=desc,
            requires_prompt=True,
            heavy_memory=True,
            fn=_make_vlm_fn(key),
            default_kwargs={"model_ref": key},
        )

    configured_order = scorers_cfg.get("registry")
    if isinstance(configured_order, list) and configured_order:
        ordered: dict[str, ScorerSpec] = {}
        for k in configured_order:
            if k in reg:
                ordered[k] = reg[k]
        for k, v in reg.items():
            if k not in ordered:
                ordered[k] = v
        return ordered
    return reg


def list_checks(config_path: Path | None = None) -> list[str]:
    return list(build_registry(config_path).keys())


def get_scorer(name: str, config_path: Path | None = None) -> ScorerSpec:
    reg = build_registry(config_path)
    key = name.strip().lower()
    if key not in reg:
        if key == "motion" and score_motion is None:
            raise KeyError("Scorer 'motion' is unavailable: scripts/scoring/scorers/motion.py is not shipped in this repo.")
        raise KeyError(f"Unknown scorer {name!r}. Available: {list(reg.keys())}")
    return reg[key]


def score_video(
    check: str,
    video_path: Path | str,
    prompt: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    config_path: Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run one registered atomic check on any single video file."""
    spec = get_scorer(check, config_path=config_path)
    return spec.fn(video_path, prompt, config=config, **kwargs)


__all__ = [
    "ClipEngine",
    "ScorerSpec",
    "VlmEngine",
    "apply_flicker_calibration",
    "build_registry",
    "evenly_spaced_indices",
    "extract_frames_to_dir",
    "ffprobe_ok",
    "file_content_hash",
    "file_stat_key",
    "get_scorer",
    "list_checks",
    "load_question_bank",
    "parse_yes_no",
    "read_all_frames",
    "read_indexed_frames",
    "resolve_questions",
    "resolve_vlm_model_spec",
    "score_clip",
    "score_clip_adherence",
    "score_flicker",
    "score_motion",
    "score_video",
    "score_vlm",
    "scorer_config",
    "video_frame_count",
]
