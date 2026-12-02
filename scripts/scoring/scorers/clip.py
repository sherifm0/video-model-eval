"""Atomic CLIP video scorer (prompt–frame cosine similarity + frame_cos).

Takes only a video file, optional prompt text, and config. Has zero knowledge
of generator models, suites, seeds, run directories, or runs.csv.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

from .config import scorer_config, swap_used_mib
from .frames import evenly_spaced_indices, read_indexed_frames, video_frame_count


def _abort_if_swap_high(where: str, swap_abort_mib: float | None) -> None:
    if not swap_abort_mib or swap_abort_mib <= 0:
        return
    used = swap_used_mib()
    if used is not None and used >= float(swap_abort_mib):
        raise SystemExit(
            f"ABORT: swap used {used:.0f} MiB >= {swap_abort_mib:.0f} MiB at {where}."
        )


def pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def token_stats(tokenizer: Any, text: str, context_length: int = 77) -> tuple[int, bool]:
    """Return (n_tokens_with_special_before_pad, truncated?)."""
    raw = tokenizer.encode(text)
    with_special = len(raw) + 2
    return with_special, with_special > context_length


@torch.inference_mode()
def encode_text(model: Any, tokenizer: Any, text: str, device: torch.device) -> torch.Tensor:
    tokens = tokenizer([text]).to(device)
    feats = model.encode_text(tokens)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats


@torch.inference_mode()
def encode_image_one(
    model: Any,
    preprocess: Any,
    bgr: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    batch = preprocess(image).unsqueeze(0).to(device)
    feats = model.encode_image(batch)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats


@dataclass
class ClipEngine:
    """Reusable open_clip model handle loaded from harness/config.json."""

    model: Any
    preprocess: Any
    tokenizer: Any
    device: torch.device
    arch: str
    pretrained: str
    context_length: int = 77

    @property
    def label(self) -> str:
        return f"open_clip:{self.arch}:{self.pretrained}"

    @classmethod
    def load(
        cls,
        *,
        config: dict[str, Any] | None = None,
        arch: str | None = None,
        pretrained: str | None = None,
        device: str | None = None,
        threads: int | None = None,
    ) -> "ClipEngine":
        cfg = scorer_config("clip", config)
        use_arch = arch or str(cfg.get("arch") or "ViT-B-32-quickgelu")
        use_pre = pretrained or str(cfg.get("pretrained") or "openai")
        use_dev_str = device if device is not None else str(cfg.get("device") or "cpu")
        use_dev = torch.device(use_dev_str)
        use_threads = threads if threads is not None else int(cfg.get("threads") or 2)
        if use_dev.type == "cpu" and use_threads > 0:
            torch.set_num_threads(use_threads)
        ctx_len = int(cfg.get("context_length") or 77)
        model, _, preprocess = open_clip.create_model_and_transforms(
            use_arch,
            pretrained=use_pre,
            device=use_dev,
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer(use_arch)
        return cls(
            model=model,
            preprocess=preprocess,
            tokenizer=tokenizer,
            device=use_dev,
            arch=use_arch,
            pretrained=use_pre,
            context_length=ctx_len,
        )


def score_clip(
    video_path: Path | str,
    prompt: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    engine: ClipEngine | None = None,
    frames: list[np.ndarray] | None = None,
    check_swap: bool = False,
) -> dict[str, Any]:
    """Score one video with CLIP: prompt–frame cosine similarity + consecutive frame_cos.

    Args:
      video_path: path to any readable video file.
      prompt: optional text prompt (if omitted/empty, frame_cos is still computed).
      config: optional overrides merged onto harness/config.json['scorers']['clip'].
      engine: optional pre-loaded ClipEngine to avoid reloading weights across clips.
      frames: optional already-decoded full BGR frame list (avoids double decode).
      check_swap: enforce swap_abort_mib guard before each frame if True.
    """
    path = Path(video_path)
    cfg = scorer_config("clip", config)
    n_sample = int(cfg.get("n_frames") or 5)
    swap_abort = float(cfg.get("swap_abort_mib") or 30720.0) if check_swap else None
    eng = engine if engine is not None else ClipEngine.load(config=cfg)

    if frames is not None:
        n_total = len(frames)
        if n_total <= 0:
            raise OSError(f"empty_video: {path}")
        indices = evenly_spaced_indices(n_total, n_sample)
        sampled = [frames[i] for i in indices]
    else:
        n_total = video_frame_count(path)
        indices = evenly_spaced_indices(n_total, n_sample)
        sampled = read_indexed_frames(path, indices)

    prompt_text = (prompt or "").strip()
    ntok, trunc = token_stats(eng.tokenizer, prompt_text, eng.context_length)

    img_feat_list: list[torch.Tensor] = []
    for bi, (idx, frame) in enumerate(zip(indices, sampled)):
        _abort_if_swap_high(f"before_frame_{bi}_idx{idx}", swap_abort)
        img_feat_list.append(
            encode_image_one(eng.model, eng.preprocess, frame, eng.device)
        )
        if eng.device.type == "mps":
            torch.mps.empty_cache()

    frame_cos_min: float | None = None
    frame_cos_mean: float | None = None
    if len(img_feat_list) >= 2:
        cons = [
            float((a @ b.T).squeeze().item())
            for a, b in zip(img_feat_list, img_feat_list[1:])
        ]
        carr = np.asarray(cons, dtype=np.float64)
        frame_cos_min = float(carr.min())
        frame_cos_mean = float(carr.mean())

    out: dict[str, Any] = {
        "clip_similarity": None,
        "clip_sim_min": None,
        "clip_sim_max": None,
        "clip_sim_f1": None,
        "clip_sim_f2": None,
        "clip_sim_f3": None,
        "clip_sim_f4": None,
        "clip_sim_f5": None,
        "frame_cos_min": frame_cos_min,
        "frame_cos_mean": frame_cos_mean,
        "clip_model": eng.label,
        "clip_frame_indices": ",".join(str(i) for i in indices),
        "clip_prompt_tokens": ntok,
        "clip_prompt_truncated": bool(trunc),
        "n_frames_video": n_total,
    }

    if prompt_text:
        text_feats = encode_text(eng.model, eng.tokenizer, prompt_text, eng.device)
        sims = [
            float((feat @ text_feats.T).squeeze().item())
            for feat in img_feat_list
        ]
        arr = np.asarray(sims, dtype=np.float64)
        out["clip_similarity"] = float(arr.mean())
        out["clip_sim_min"] = float(arr.min())
        out["clip_sim_max"] = float(arr.max())
        for i, v in enumerate(arr, 1):
            if i <= 5:
                out[f"clip_sim_f{i}"] = float(v)

    return out


def score_clip_adherence(
    video_path: Path | str,
    prompt: str,
    *,
    stride: int | None = None,
    device: str | None = None,
    config: dict[str, Any] | None = None,
    engine: ClipEngine | None = None,
) -> dict[str, Any]:
    """Strided CLIP prompt-adherence scorer (library helper; originally archive/scripts/scoring/clip_prompt_adherence.py)."""
    path = Path(video_path)
    cfg = scorer_config("clip", config)
    use_stride = int(stride if stride is not None else (cfg.get("adherence_stride") or 8))
    if use_stride < 1:
        raise ValueError("stride must be >= 1")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Could not open video: {path}")

    try:
        if engine is not None:
            eng = engine
        else:
            dev = pick_device(device)
            eng = ClipEngine.load(
                config=cfg,
                arch=str(cfg.get("adherence_arch") or "ViT-B-32"),
                pretrained=str(cfg.get("adherence_pretrained") or "openai"),
                device=str(dev),
            )
        text_feats = encode_text(eng.model, eng.tokenizer, prompt, eng.device)

        frame_index = 0
        scores: list[float] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % use_stride != 0:
                frame_index += 1
                continue
            img_feats = encode_image_one(eng.model, eng.preprocess, frame, eng.device)
            sim = float((img_feats @ text_feats.T).squeeze().item())
            scores.append(sim)
            frame_index += 1
    finally:
        cap.release()

    if not scores:
        raise OSError(f"No frames decoded from: {path}")

    arr = np.asarray(scores, dtype=np.float64)
    return {
        "video": str(path),
        "prompt": prompt,
        "model": f"open-clip:{eng.arch}:{eng.pretrained}",
        "device": str(eng.device),
        "stride": use_stride,
        "frames_sampled": len(scores),
        "frames_total_seen": frame_index,
        "mean_similarity": float(arr.mean()),
        "min_similarity": float(arr.min()),
        "max_similarity": float(arr.max()),
        "per_frame_similarity": [float(x) for x in arr],
    }
