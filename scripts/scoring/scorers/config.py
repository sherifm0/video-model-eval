"""Scorer configuration reader (reads harness/config.json; zero run/suite state)."""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "harness" / "config.json"


def load_harness_config(config_path: Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def scorer_config(
    name: str,
    overrides: dict[str, Any] | None = None,
    *,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Return merged config dict for one atomic scorer section ('clip', 'flicker', 'motion', 'vlm')."""
    raw = load_harness_config(config_path)
    scorers = raw.get("scorers") or {}
    base = deepcopy(scorers.get(name) or {})

    # Back-compat fallback if legacy top-level keys exist.
    if name == "clip" and not base:
        base = deepcopy(raw.get("clip") or {})
    elif name == "vlm":
        vlm_top = raw.get("vlm") or {}
        if "registry_path" not in base and vlm_top.get("registry_path"):
            base["registry_path"] = vlm_top["registry_path"]
        if "aliases" not in base and vlm_top.get("aliases"):
            base["aliases"] = deepcopy(vlm_top["aliases"])
    elif name == "flicker":
        cal = raw.get("calibration") or {}
        if "calibration" not in base and cal:
            base["calibration"] = deepcopy(cal)

    if overrides:
        base.update(overrides)
    return base


def resolve_vlm_model_spec(
    check_or_model: str,
    *,
    config: dict[str, Any] | None = None,
    config_path: Path | None = None,
) -> dict[str, str]:
    """Resolve a check key ('vlm3b', 'vlm7b'), alias ('3b', '7b'), registry id, or raw HF id.

    Returns {'check_name', 'registry_id', 'hf_id'}.
    """
    cfg = scorer_config("vlm", config, config_path=config_path)
    models_cfg = cfg.get("models") or {}
    aliases = cfg.get("aliases") or {}

    registry_path = cfg.get("registry_path") or "results/vlm_eval/models.json"
    reg_file = Path(registry_path)
    if not reg_file.is_absolute():
        reg_file = REPO_ROOT / reg_file
    reg_entries: dict[str, dict[str, Any]] = {}
    if reg_file.is_file():
        reg_data = json.loads(reg_file.read_text())
        for entry in reg_data.get("models") or []:
            if entry.get("id"):
                reg_entries[str(entry["id"])] = entry

    key = str(check_or_model).strip()
    reg_id = ""
    if key in models_cfg:
        entry = models_cfg[key]
        reg_id = str(entry.get("registry_id") or "")
        if not reg_id and entry.get("alias"):
            reg_id = str(aliases.get(str(entry["alias"])) or "")
        if entry.get("hf_id"):
            return {
                "check_name": key,
                "registry_id": reg_id or key,
                "hf_id": str(entry["hf_id"]),
            }
    elif key in aliases:
        reg_id = str(aliases[key])
    elif key in reg_entries:
        reg_id = key
    else:
        # Direct HuggingFace repo id or local path (e.g. mlx-community/...)
        for rid, entry in reg_entries.items():
            if entry.get("hf_id") == key:
                return {"check_name": key, "registry_id": rid, "hf_id": key}
        return {"check_name": key, "registry_id": key, "hf_id": key}

    if reg_id in reg_entries and reg_entries[reg_id].get("hf_id"):
        return {
            "check_name": key,
            "registry_id": reg_id,
            "hf_id": str(reg_entries[reg_id]["hf_id"]),
        }
    raise KeyError(
        f"Cannot resolve VLM model {check_or_model!r} (registry_id={reg_id!r}, registry={reg_file})"
    )


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def current_rss_mib() -> float | None:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True
        ).strip()
        return float(out) / 1024.0
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return None


def swap_used_mib() -> float | None:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else None


def port_listening(port: int) -> bool:
    try:
        out = subprocess.check_output(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return "LISTEN" in out
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
