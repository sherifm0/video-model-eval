#!/usr/bin/env python3
"""Model-agnostic evaluation harness helpers.

One shared generation/scoring path; per-model knobs live in harness/models/<id>.json.
Never modifies originals or results/runs.csv — callers write new per-model paths.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "harness" / "models"
EVAL_CONFIG_PATH = ROOT / "harness" / "config.json"


def load_eval_config() -> dict[str, Any]:
    """Load shared harness/config.json (model defaults, CLIP/VLM/viewer config)."""
    if not EVAL_CONFIG_PATH.exists():
        return {}
    return json.loads(EVAL_CONFIG_PATH.read_text())


def default_model_id() -> str:
    """Return the configured default/baseline video model id."""
    cfg = load_eval_config()
    if cfg.get("default_model"):
        return str(cfg["default_model"])
    legacy_cfg = ROOT / "config.json"
    if legacy_cfg.exists():
        raw = json.loads(legacy_cfg.read_text())
        if raw.get("model"):
            return str(raw["model"])
    ids = list_model_ids()
    if ids:
        return ids[0]
    raise RuntimeError("no default_model in harness/config.json and no harness/models/*.json")


def default_harness_model_id() -> str:
    """Return the configured default non-legacy harness model id."""
    cfg = load_eval_config()
    if cfg.get("default_harness_model"):
        return str(cfg["default_harness_model"])
    return default_model_id()


def compare_default_pair() -> tuple[str, str]:
    """Return the default (model_a, model_b) comparison pair from config."""
    cfg = load_eval_config()
    pair = cfg.get("compare_default_pair")
    if isinstance(pair, list) and len(pair) >= 2:
        return str(pair[0]), str(pair[1])
    ids = list_model_ids()
    if len(ids) >= 2:
        return ids[0], ids[1]
    raise RuntimeError("compare_default_pair not configured and <2 model adapters found")


def clip_config(kind: str = "default") -> tuple[str, str]:
    """Return (arch, pretrained) for CLIP scoring from harness/config.json."""
    clip = load_eval_config().get("clip") or {}
    if kind == "adherence":
        return (
            str(clip.get("adherence_arch") or "ViT-B-32"),
            str(clip.get("adherence_pretrained") or "openai"),
        )
    return (
        str(clip.get("arch") or "ViT-B-32-quickgelu"),
        str(clip.get("pretrained") or "openai"),
    )


def calibration_config(name: str) -> dict[str, Any]:
    """Return a named calibration block from harness/config.json."""
    cal = load_eval_config().get("calibration") or {}
    block = cal.get(name)
    if not isinstance(block, dict):
        raise KeyError(f"missing calibration.{name} in {EVAL_CONFIG_PATH}")
    return dict(block)


def vlm_config() -> dict[str, Any]:
    return dict(load_eval_config().get("vlm") or {})


def vlm_aliases() -> dict[str, str]:
    """Return short-alias -> VLM registry id mapping (e.g. {'3b': 'qwen25-vl-3b-4bit'})."""
    return {str(k): str(v) for k, v in (vlm_config().get("aliases") or {}).items()}


def vlm_id_for_alias(alias: str) -> str:
    aliases = vlm_aliases()
    key = alias.lower()
    if key in aliases:
        return aliases[key]
    raise KeyError(f"unknown VLM alias {alias!r}; known: {sorted(aliases)}")


def vlm_short_label(model_id: str) -> str:
    labels = vlm_config().get("short_labels") or {}
    if model_id in labels:
        return str(labels[model_id])
    return model_id


def vlm_default_pair() -> tuple[str, str]:
    vc = vlm_config()
    pair = vc.get("default_pair") or []
    aliases = vlm_aliases()
    if len(pair) >= 2:
        a, b = str(pair[0]), str(pair[1])
        return aliases.get(a, a), aliases.get(b, b)
    ids = list(aliases.values())
    if len(ids) >= 2:
        return ids[0], ids[1]
    raise RuntimeError("vlm.default_pair not configured in harness/config.json")


def config_vlm_registry() -> list[dict[str, Any]]:
    """VLM registry derived from harness/config.json alone (aliases + scorers.vlm.models).

    Used when results/vlm_eval/models.json is absent (it lives in a gitignored directory, so a
    fresh clone does not have it). Order follows vlm.aliases.
    """
    cfg = load_eval_config()
    scorer_models = [e for e in (((cfg.get("scorers") or {}).get("vlm") or {}).get("models") or {}).values() if isinstance(e, dict)]
    out: list[dict[str, Any]] = []
    for alias, mid in vlm_aliases().items():
        entry = next((e for e in scorer_models if e.get("registry_id") == mid or e.get("alias") == alias), {})
        out.append({"id": mid, "hf_id": entry.get("hf_id"), "notes": "from harness/config.json (no results/vlm_eval/models.json)"})
    return out


def load_vlm_registry() -> list[dict[str, Any]]:
    vc = vlm_config()
    rel = vc.get("registry_path") or "results/vlm_eval/models.json"
    path = ROOT / rel
    if not path.exists():
        return config_vlm_registry()
    raw = json.loads(path.read_text())
    return list(raw.get("models") or []) or config_vlm_registry()


def default_vlm_hf_id() -> str:
    """Return the HuggingFace model id of the default VLM gate model."""
    cfg = load_eval_config()
    vc = vlm_config()
    default_alias = str(vc.get("default_alias") or "3b")
    target_id = vlm_aliases().get(default_alias, default_alias)
    scorer_models = ((cfg.get("scorers") or {}).get("vlm") or {}).get("models") or {}
    for entry in scorer_models.values():
        if not isinstance(entry, dict) or not entry.get("hf_id"):
            continue
        if entry.get("registry_id") == target_id or entry.get("alias") == default_alias:
            return str(entry["hf_id"])
    for entry in load_vlm_registry():
        if entry.get("id") == target_id and entry.get("hf_id"):
            return str(entry["hf_id"])
    for entry in scorer_models.values():
        if isinstance(entry, dict) and entry.get("hf_id"):
            return str(entry["hf_id"])
    reg = load_vlm_registry()
    if reg and reg[0].get("hf_id"):
        return str(reg[0]["hf_id"])
    raise RuntimeError("unable to resolve default VLM hf_id from harness/config.json and models.json")


def list_model_ids() -> list[str]:
    return sorted(p.stem for p in MODELS_DIR.glob("*.json"))


def load_all_models() -> list[dict[str, Any]]:
    """Load all adapter configs ordered by viewer.order then id."""
    models = [load_model(mid) for mid in list_model_ids()]
    models.sort(
        key=lambda m: (
            int((m.get("viewer") or {}).get("order", 999)),
            str(m.get("id") or ""),
        )
    )
    return models


def viewer_config() -> dict[str, Any]:
    return dict(load_eval_config().get("viewer") or {})


def model_viewer_meta(adapter: dict[str, Any]) -> dict[str, Any]:
    """Normalized viewer display metadata for one model adapter."""
    v = adapter.get("viewer") or {}
    mid = str(adapter["id"])
    steps_vals = ((adapter.get("generation") or {}).get("steps") or {}).get("values") or [8]
    default_steps = int(v.get("compare_default_steps", steps_vals[0]))
    return {
        "id": mid,
        "order": int(v.get("order", 999)),
        "label": str(v.get("label") or adapter.get("display_name") or mid),
        "short_name": str(v.get("short_name") or adapter.get("display_name") or mid),
        "badge_name": str(v.get("badge_name") or mid),
        "color": str(v.get("color") or ""),
        "compare_default_steps": default_steps,
    }


def viewer_compare_models() -> list[dict[str, Any]]:
    """Return compare.models list in configured order from harness/models/*.json."""
    out: list[dict[str, Any]] = []
    for adapter in load_all_models():
        meta = model_viewer_meta(adapter)
        out.append(
            {
                "id": meta["id"],
                "label": meta["label"],
                "steps": meta["compare_default_steps"],
            }
        )
    return out


def viewer_models_payload() -> dict[str, Any]:
    """Payload served by viewer /api/models so index.html hardcodes no model metadata."""
    vcfg = viewer_config()
    palette = list(
        vcfg.get("fallback_palette")
        or ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2"]
    )
    models_map: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for idx, adapter in enumerate(load_all_models()):
        meta = model_viewer_meta(adapter)
        if not meta["color"]:
            meta["color"] = palette[idx % len(palette)]
        models_map[meta["id"]] = meta
        ordered.append(meta)
    vc = vlm_config()
    vlm_shorts = []
    for entry in load_vlm_registry():
        mid = str(entry.get("id") or "")
        if not mid:
            continue
        vlm_shorts.append({"id": mid, "short": vlm_short_label(mid)})
    default_results_alias = str(vc.get("default_results_alias") or "7b")
    default_results_id = vlm_aliases().get(default_results_alias, "")
    default_results_short = (
        vlm_short_label(default_results_id)
        if default_results_id
        else (vlm_shorts[-1]["short"] if vlm_shorts else "7B")
    )
    return {
        "models": models_map,
        "ordered": ordered,
        "compare_models": viewer_compare_models(),
        "palette": palette,
        "vlm_models": vlm_shorts,
        "default_results_vlm": default_results_short,
    }


def load_model(model_id: str) -> dict[str, Any]:
    path = MODELS_DIR / f"{model_id}.json"
    if not path.exists():
        known = ", ".join(list_model_ids()) or "(none)"
        raise FileNotFoundError(
            f"unknown model {model_id!r}; add harness/models/{model_id}.json "
            f"(known: {known})"
        )
    raw = json.loads(path.read_text())
    if raw.get("id") != model_id:
        raise ValueError(f"{path}: id {raw.get('id')!r} != filename stem {model_id!r}")
    return raw


def _fmt(template: str, **kw: Any) -> str:
    return template.format(**kw)


def outputs_root(adapter: dict[str, Any]) -> Path:
    tpl = (adapter.get("paths") or {}).get("outputs_root") or "outputs/{id}"
    return ROOT / _fmt(tpl, id=adapter["id"], alias=adapter.get("alias", adapter["id"]))


def results_root(adapter: dict[str, Any]) -> Path:
    tpl = (adapter.get("paths") or {}).get("results_root") or "results/{id}"
    return ROOT / _fmt(tpl, id=adapter["id"], alias=adapter.get("alias", adapter["id"]))


SUITE_2S = ("canary_2s", "full_2s")
SUITE_5S = ("canary_5s", "full_5s")
SUITES = ("canary_2s", "full_2s", "canary_5s", "full_5s")


def suite_plan(adapter: dict[str, Any], suite: str) -> dict[str, Any]:
    """Return a suite block (canary_2s / full_2s / canary_5s / full_5s) from the adapter."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; expected one of {SUITES}")
    block = adapter.get(suite)
    if not isinstance(block, dict):
        # full_2s may inherit canary_2s knobs with prompt_set overridden
        if suite == "full_2s" and isinstance(adapter.get("canary_2s"), dict):
            block = dict(adapter["canary_2s"])
            block.setdefault("prompt_set", "all")
            block.setdefault("reuse_suite", "canary_2s")
        elif suite == "full_5s" and isinstance(adapter.get("canary_5s"), dict):
            block = dict(adapter["canary_5s"])
            block.setdefault("prompt_set", "all")
            block.setdefault("reuse_suite", "canary_5s")
            # Main 5s is seed 42 only (canary_5s also sweeps 2026/99999).
            block["seeds"] = [int(block.get("seed", 42))]
        else:
            raise KeyError(f"{adapter['id']}: missing suite block {suite!r}")
    return block


def suite_clip_path(
    adapter: dict[str, Any],
    suite: str,
    *,
    steps: int,
    seed: int,
    prompt_id: str,
    seconds: int | None = None,
) -> Path:
    plan = suite_plan(adapter, suite)
    seconds = int(seconds if seconds is not None else plan.get("seconds", 2))
    naming = (adapter.get("output_naming") or {}).get(suite) or (
        f"{suite}/{{steps}}_{{seconds}}s_seed{{seed}}/{{prompt_id}}.mp4"
    )
    rel = _fmt(
        naming,
        steps=steps,
        seconds=seconds,
        seed=seed,
        prompt_id=prompt_id,
        id=adapter["id"],
    )
    return outputs_root(adapter) / rel


def suite_runs_csv(adapter: dict[str, Any], suite: str) -> Path:
    return results_root(adapter) / suite / "runs.csv"


def suite_metrics_csv(adapter: dict[str, Any], suite: str) -> Path:
    return results_root(adapter) / suite / "metrics.csv"


def suite_vlm_paths(
    adapter: dict[str, Any], suite: str, which: str
) -> tuple[Path, Path, Path]:
    root = results_root(adapter) / suite
    return (
        root / f"vlm_results_{which}.csv",
        root / f"vlm_answers_{which}.csv",
        root / f"vlm_frames_{which}",
    )


# Back-compat aliases
suite_2s_clip_path = suite_clip_path
suite_2s_runs_csv = suite_runs_csv
suite_2s_metrics_csv = suite_metrics_csv
suite_2s_vlm_paths = suite_vlm_paths


def canary_2s_clip_path(
    adapter: dict[str, Any],
    *,
    steps: int,
    seed: int,
    prompt_id: str,
    seconds: int | None = None,
) -> Path:
    return suite_2s_clip_path(
        adapter,
        "canary_2s",
        steps=steps,
        seed=seed,
        prompt_id=prompt_id,
        seconds=seconds,
    )


def canary_2s_runs_csv(adapter: dict[str, Any]) -> Path:
    return suite_2s_runs_csv(adapter, "canary_2s")


def canary_2s_metrics_csv(adapter: dict[str, Any]) -> Path:
    return suite_2s_metrics_csv(adapter, "canary_2s")


def canary_2s_vlm_paths(adapter: dict[str, Any], which: str) -> tuple[Path, Path, Path]:
    return suite_2s_vlm_paths(adapter, "canary_2s", which)


def legacy_path(adapter: dict[str, Any], key: str) -> Path | None:
    legacy = (adapter.get("paths") or {}).get("legacy")
    if not legacy:
        return None
    rel = legacy.get(key)
    return ROOT / rel if rel else None


def apply_adapter_to_cfg(
    cfg: dict[str, Any],
    adapter: dict[str, Any],
    *,
    suite: str = "canary_2s",
) -> dict[str, Any]:
    """Return a shallow-copied config.json overlay for this model + suite."""
    out = dict(cfg)
    out["model"] = adapter["alias"]
    plan = suite_plan(adapter, suite) if suite in SUITES else (adapter.get(suite) or {})
    gen = adapter.get("generation") or {}
    if plan.get("size"):
        out["size"] = plan["size"]
    elif gen.get("default_size"):
        out["size"] = gen["default_size"]
    if "guidance_scale" in gen:
        out["guidance_scale"] = gen["guidance_scale"]
    steps_cfg = gen.get("steps") or {}
    if plan.get("steps"):
        out["steps"] = list(plan["steps"])
    elif steps_cfg.get("values"):
        out["steps"] = list(steps_cfg["values"])
    if plan.get("seed") is not None:
        out["seed"] = int(plan["seed"])
    if plan.get("seconds") is not None:
        out["seconds"] = int(plan["seconds"])
    serve = adapter.get("serve") or {}
    if serve.get("boot_timeout_s"):
        out["server_boot_timeout_s"] = int(serve["boot_timeout_s"])
    # Attach adapter metadata for ServeManager / driver callers.
    out["_model_adapter"] = adapter
    # Per-model serve log (do not overwrite Wan overnight log).
    paths = dict(out.get("paths") or {})
    paths["serve_log"] = str(
        (results_root(adapter) / "serve.log").relative_to(ROOT)
    )
    out["paths"] = paths
    return out


def pixel_frames(width: int, height: int, frames: int) -> int:
    return width * height * frames


def parse_size(size: str) -> tuple[int, int]:
    w, h = size.lower().split("x", 1)
    return int(w), int(h)


def check_suite_feasible(adapter: dict[str, Any], suite: str = "canary_2s") -> list[str]:
    """Return human-readable caveats. Raises on hard reject."""
    plan = suite_plan(adapter, suite)
    gen = adapter.get("generation") or {}
    size = str(plan.get("size") or gen.get("default_size") or "640x384")
    w, h = parse_size(size)
    frames = int(plan.get("frames") or 49)
    mult = int(gen.get("size_multiple_of") or 32)
    caveats: list[str] = []
    if w % mult or h % mult:
        raise ValueError(
            f"{adapter['id']}: size {size} not multiple of {mult}"
        )
    wl = gen.get("workload") or {}
    maximum = int(wl.get("maximum") or 0)
    pf = pixel_frames(w, h, frames)
    if maximum and pf > maximum:
        raise ValueError(
            f"{adapter['id']}: pixel_frames {pf} > workload max {maximum} "
            f"at {size}×{frames}"
        )
    caveats.append(
        f"suite={suite} size={size} frames={frames} pixel_frames={pf}"
        + (f" (max {maximum})" if maximum else "")
    )
    steps = gen.get("steps") or {}
    if steps.get("notes"):
        caveats.append(str(steps["notes"]))
    if plan.get("size_note"):
        caveats.append(str(plan["size_note"]))
    if gen.get("guidance_scale") is None:
        caveats.append("guidance_scale omitted (unsupported / distilled)")
    return caveats


def check_canary_2s_feasible(adapter: dict[str, Any]) -> list[str]:
    return check_suite_feasible(adapter, "canary_2s")


def serve_env_for_setting(adapter: dict[str, Any], setting: int) -> dict[str, str]:
    """Env vars to inject when starting serve for a steps/setting value."""
    serve = adapter.get("serve") or {}
    env = {str(k): str(v) for k, v in (serve.get("env") or {}).items()}
    key = serve.get("setting_env_key")
    if key:
        env[str(key)] = str(setting)
    return env


def is_cli_backend(adapter: dict[str, Any]) -> bool:
    return str(adapter.get("backend") or "serve").lower() == "cli"


def cli_config(adapter: dict[str, Any]) -> dict[str, Any]:
    cli = adapter.get("cli")
    if not isinstance(cli, dict) or not cli.get("bin"):
        raise KeyError(f"{adapter.get('id')}: backend=cli requires cli.bin")
    return cli


def _expand_bin_path(raw: str) -> Path:
    p = Path(os.path.expandvars(raw)).expanduser()
    if not p.is_absolute():
        p = (ROOT / p).resolve()
    return p


def resolve_cli_bin(adapter: dict[str, Any]) -> tuple[str, str]:
    """Resolve adapter cli.bin generically (no model-specific branching).

    Precedence:
      1. Env var named by ``cli.bin_env`` (if set & non-empty).
      2. Explicit path in ``cli.bin`` (contains path separator or ``~``).
      3. ``PATH`` lookup via ``shutil.which(cli.bin)``.
      4. Repo-relative ``cli.bin_candidates`` (in order, first existing file).
      5. Repo-local ``.venv/bin/<cli.bin>`` (if it exists).
      6. Unresolved raw ``cli.bin`` string (caller checks existence).
    """
    cli = cli_config(adapter)
    bin_env = cli.get("bin_env")
    if bin_env:
        env_val = os.environ.get(str(bin_env), "").strip()
        if env_val:
            if os.sep in env_val or "/" in env_val or env_val.startswith("~"):
                return str(_expand_bin_path(env_val)), f"env:{bin_env}"
            which_env = shutil.which(env_val)
            return (which_env or env_val), f"env:{bin_env}"

    raw_bin = str(cli["bin"]).strip()
    if os.sep in raw_bin or "/" in raw_bin or raw_bin.startswith("~"):
        return str(_expand_bin_path(raw_bin)), "config:bin"

    found = shutil.which(raw_bin)
    if found:
        return found, "PATH"

    for cand in cli.get("bin_candidates") or []:
        cand_path = _expand_bin_path(str(cand))
        if cand_path.is_file():
            return str(cand_path), f"candidate:{cand}"

    repo_venv = ROOT / ".venv" / "bin" / raw_bin
    if repo_venv.is_file():
        return str(repo_venv), "repo:.venv"

    return raw_bin, "unresolved"


def build_cli_argv(
    adapter: dict[str, Any],
    *,
    prompt: str,
    output: Path | str,
    width: int,
    height: int,
    frames: int,
    seed: int,
    fps: int | float | None = None,
) -> list[str]:
    """Expand adapter cli.argv_template into a concrete argv (bin + args)."""
    cli = cli_config(adapter)
    gen = adapter.get("generation") or {}
    fps_i = int(fps if fps is not None else gen.get("fps") or 24)
    mapping = {
        "model": str(cli.get("model") or adapter.get("alias") or adapter["id"]),
        "prompt": prompt,
        "output": str(output),
        "width": str(width),
        "height": str(height),
        "frames": str(frames),
        "seed": str(seed),
        "fps": str(fps_i),
    }
    tmpl = list(cli.get("argv_template") or [])
    if not tmpl:
        raise KeyError(f"{adapter['id']}: cli.argv_template missing")
    args = [_fmt(str(part), **mapping) for part in tmpl]
    bin_cmd, _ = resolve_cli_bin(adapter)
    return [bin_cmd, *args]


def config_check_model(model_id: str, suite: str = "canary_2s") -> dict[str, Any]:
    """Load adapter, feasibility, and (for cli) resolve argv; no generation."""
    adapter = load_model(model_id)
    caveats = check_suite_feasible(adapter, suite)
    plan = suite_plan(adapter, suite)
    w, h = parse_size(str(plan.get("size") or "640x384"))
    out: dict[str, Any] = {
        "id": adapter["id"],
        "backend": adapter.get("backend") or "serve",
        "suite": suite,
        "caveats": caveats,
        "clip_path": str(
            suite_clip_path(
                adapter,
                suite,
                steps=int((plan.get("steps") or [8])[0]),
                seed=int(plan.get("seed") or 42),
                prompt_id="prompt_01",
            )
        ),
        "runs_csv": str(suite_runs_csv(adapter, suite)),
    }
    if is_cli_backend(adapter):
        bin_cmd, bin_src = resolve_cli_bin(adapter)
        bin_path = Path(bin_cmd)
        argv = build_cli_argv(
            adapter,
            prompt="CONFIG_CHECK",
            output=out["clip_path"],
            width=w,
            height=h,
            frames=int(plan.get("frames") or 49),
            seed=int(plan.get("seed") or 42),
        )
        out["cli_bin"] = bin_cmd
        out["cli_bin_source"] = bin_src
        out["cli_bin_exists"] = bin_path.is_file()
        out["cli_argv_sample"] = argv
        if not bin_path.is_file():
            env_hint = cli_config(adapter).get("bin_env")
            extra = f" (set {env_hint} or install on PATH)" if env_hint else ""
            raise FileNotFoundError(f"cli.bin not found: {bin_cmd}{extra}")
    return out


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Inspect video-model-eval harness model adapters.")
    ap.add_argument("--list-models", action="store_true", help="list configured model adapter ids")
    ap.add_argument("--config-check", metavar="MODEL_ID", default=None, help="validate one model adapter")
    ap.add_argument("--suite", default="canary_2s", help="suite name for --config-check")
    args = ap.parse_args(argv)
    if args.config_check:
        print(json.dumps(config_check_model(args.config_check, suite=args.suite), indent=2))
        return 0
    for mid in list_model_ids():
        print(mid)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
