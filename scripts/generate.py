#!/usr/bin/env python3
"""Unified video generation launcher for video-model-eval.

Replaces all per-run scripts with ONE config-driven CLI backed by:
  - harness/models/<id>.json   (model backend, serve env, workload limits)
  - harness/suites/<name>.json (prompts, steps, seeds, length, resolution, layout)

Examples:
  .venv/bin/python scripts/generate.py --list-suites
  .venv/bin/python scripts/generate.py --model ltx-2.5-mlx-q8 --suite canary_5s --dry-run
  .venv/bin/python scripts/generate.py --model ltx-2.3-mlx-q8 --suite full_5s --detached
  .venv/bin/python scripts/generate.py --model wan2.2-ti2v-5b-q8 --suite canary_seeds_5s --dry-run
  .venv/bin/python scripts/generate.py --model wan2.2-ti2v-5b-q8 --suite probe --prompt-ids prompt_01 --seconds 5 --steps 20 --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import harness_lib as hl  # noqa: E402
from harness import gen_driver as gd  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="generate.py",
        description="Unified config-driven video generation launcher.",
    )
    ap.add_argument(
        "--list-suites",
        action="store_true",
        help="list available suites in harness/suites/*.json and exit",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="model adapter id in harness/models/<id>.json (defaults to suite default_model)",
    )
    ap.add_argument(
        "--suite",
        default=None,
        help="suite name in harness/suites/<name>.json or path to a suite JSON config",
    )
    ap.add_argument(
        "--config",
        default=None,
        help="alias for --suite when pointing at a custom JSON run config file",
    )

    # Grid & prompt overrides
    ap.add_argument("--prompt-set", choices=("basic", "main", "all"), default=None)
    ap.add_argument("--prompt-ids", default=None, help="comma-separated prompt ids override")
    ap.add_argument("--steps", default=None, help="comma-separated step counts (e.g. 8,20,50)")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds (e.g. 42,2026,99999)")
    ap.add_argument("--seconds", default=None, help="comma-separated clip lengths in seconds")
    ap.add_argument("--frames", type=int, default=None, help="explicit frame count override")
    ap.add_argument("--resolution", default=None, help="WxH override (e.g. 640x384 or 1280x704)")
    ap.add_argument("--repeats", type=int, default=None, help="repeats per clip (>=1)")
    ap.add_argument("--no-repeats", action="store_true", help="skip suite repeats_config block")
    ap.add_argument("--no-reuse", action="store_true", help="disable reuse_suite row reuse")
    ap.add_argument("--limit", type=int, default=0, help="max pending clips to generate (0=all)")

    # Output / path overrides
    ap.add_argument("--output-template", default=None, help="clip output path template")
    ap.add_argument("--csv", default=None, help="runs.csv destination path")
    ap.add_argument("--log", default=None, help="run log path")
    ap.add_argument("--pidfile", default=None, help="pidfile path")

    # Safety & resource gate overrides
    ap.add_argument("--timeout-s", type=float, default=None, help="per-clip timeout in seconds")
    ap.add_argument("--max-retries", type=int, default=None, help="max retries on clip failure")
    ap.add_argument("--first-clip-max-s", type=float, default=None, help="abort if 1st clip exceeds Ns")
    ap.add_argument("--no-first-clip-gate", action="store_true", help="disable first-clip abort gate")
    ap.add_argument("--min-free-gib", type=float, default=None, help="min free disk GiB gate")
    ap.add_argument("--min-free-pct", type=float, default=None, help="pre-clip memory_pressure free%% gate (0=off)")
    ap.add_argument("--max-swap-mib", type=float, default=None, help="pre-clip swap used MiB gate (0=off)")
    ap.add_argument("--swap-limit-mib", type=float, default=None, help="in-clip watchdog kill threshold MiB (0=off)")
    ap.add_argument("--mem-gate-max-wait-s", type=float, default=None, help="max backoff wait for memory headroom")
    ap.add_argument("--allow-exceed-workload", action="store_true", help="permit pixel_frames above model max")

    # Execution mode
    ap.add_argument("--dry-run", action="store_true", help="print full resolved plan and exit without launching")
    ap.add_argument("--json", action="store_true", help="with --dry-run, emit JSON plan")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--detached", "-d", action="store_true", help="launch detached in background with pidfile")
    mode.add_argument("--foreground", action="store_true", help="run in foreground (overrides suite detached)")
    caff = ap.add_mutually_exclusive_group()
    caff.add_argument("--caffeinate", dest="caffeinate", action="store_true", default=None, help="wrap detached run in caffeinate -i")
    caff.add_argument("--no-caffeinate", dest="caffeinate", action="store_false", help="do not use caffeinate")
    return ap


def _print_suites() -> None:
    models = hl.list_model_ids()
    print(f"Models ({len(models)}): {', '.join(models)}")
    print("Suites (harness/suites/*.json):")
    for name in gd.list_suite_names():
        raw, _ = gd.load_suite(name)
        desc = raw.get("description") or ""
        print(f"  {name:20s} {desc}")


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    args = ap.parse_args(raw_argv)

    if args.list_suites:
        _print_suites()
        return 0

    suite_arg = args.suite or args.config
    if not suite_arg:
        ap.error("one of --suite, --config, or --list-suites is required")

    overrides: dict[str, Any] = {
        "prompt_set": args.prompt_set,
        "prompt_ids": args.prompt_ids,
        "steps": args.steps,
        "seeds": args.seeds,
        "seconds": args.seconds,
        "frames": args.frames,
        "resolution": args.resolution,
        "repeats": args.repeats,
        "no_repeats": args.no_repeats,
        "no_reuse": args.no_reuse,
        "limit": args.limit,
        "output_template": args.output_template,
        "csv": args.csv,
        "log": args.log,
        "pidfile": args.pidfile,
        "timeout_s": args.timeout_s,
        "max_retries": args.max_retries,
        "first_clip_max_s": args.first_clip_max_s,
        "no_first_clip_gate": args.no_first_clip_gate,
        "min_free_gib": args.min_free_gib,
        "min_free_pct": args.min_free_pct,
        "max_swap_mib": args.max_swap_mib,
        "swap_limit_mib": args.swap_limit_mib,
        "mem_gate_max_wait_s": args.mem_gate_max_wait_s,
        "allow_exceed_workload": args.allow_exceed_workload,
        "caffeinate": args.caffeinate,
        "detached": True if args.detached else (False if args.foreground else None),
    }

    plan = gd.resolve_plan(
        suite_name_or_path=suite_arg,
        model_id=args.model,
        overrides=overrides,
    )

    if args.dry_run:
        gd.print_dry_run(plan, as_json=args.json)
        return 0

    if plan.detached:
        return gd.launch_detached(plan, raw_argv)

    return gd.execute_plan(plan)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        raise SystemExit(130)
