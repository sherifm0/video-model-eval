#!/usr/bin/env python3
"""Generic standalone CLI to score any video file, directory, or runs.csv.

Works on clips from ANY source — including non-harness videos — by calling the
atomic, run-agnostic scorers in `scripts/scoring/scorers/`.

Examples:
  # Score one arbitrary video with CLIP similarity + frame_cos
  python scripts/scoring/score.py --check clip --video /path/to/any.mp4 --prompt "a red apple on a table"

  # Score one arbitrary video with VLM 3B or 7B two-stage pass gate
  python scripts/scoring/score.py --check vlm3b --video /path/to/any.mp4 --prompt "a dog running on a beach"

  # Score a directory of mp4s with flicker and persistent content-hash cache
  python scripts/scoring/score.py --check flicker --dir /tmp/clips --cache /tmp/cache.jsonl --out /tmp/scores.csv

  # Score clips discovered from any runs.csv without touching original outputs
  python scripts/scoring/score.py --check clip,flicker --runs-csv results/ltx-2.5-mlx-q8/canary_2s/runs.csv --limit 3 --out /tmp/sample.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts" / "scoring", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from orchestrator import (  # noqa: E402
    ClipTarget,
    ScoreCache,
    discover_from_dir,
    discover_from_runs_csv,
    load_prompt_map,
    load_prompts_json,
    run_checks,
    write_records,
)
from scorers import build_registry, list_checks  # noqa: E402


def _parse_checks(raw_checks: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    available = list_checks()
    for item in raw_checks:
        for part in item.split(","):
            name = part.strip().lower()
            if not name:
                continue
            if name == "motion" and name not in available:
                raise SystemExit(
                    "Check 'motion' is unavailable: scripts/scoring/scorers/motion.py is not shipped in this repo. "
                    f"Available checks: {', '.join(available)}"
                )
            if name not in available:
                raise SystemExit(
                    f"Unknown check {name!r}. Available checks: {', '.join(available)}"
                )
            if name not in seen:
                seen.add(name)
                out.append(name)
    return out


def build_parser() -> argparse.ArgumentParser:
    checks_avail = ", ".join(list_checks())
    p = argparse.ArgumentParser(
        description="Run atomic video quality checks on any video, directory, or runs.csv.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--list-checks",
        action="store_true",
        help="List all registered atomic scorers from harness/config.json and exit.",
    )
    p.add_argument(
        "--check",
        action="append",
        default=[],
        help=f"Check(s) to run (repeatable or comma-separated). Available: {checks_avail}",
    )

    src = p.add_mutually_exclusive_group()
    src.add_argument("--video", type=Path, help="Single video file to score.")
    src.add_argument("--dir", type=Path, help="Directory of video files to score.")
    src.add_argument("--runs-csv", type=Path, help="Discover videos + prompts from a runs.csv.")

    p.add_argument("--prompt", default="", help="Prompt text for --video (or default for --dir).")
    p.add_argument(
        "--prompt-id",
        default="",
        help="Optional prompt_id to look up prompt text / locked VLM questions.",
    )
    p.add_argument(
        "--prompts-json",
        type=Path,
        default=None,
        help="JSON mapping filename/stem/prompt_id -> prompt text for --dir mode.",
    )
    p.add_argument(
        "--glob",
        default="*.mp4",
        help="Filename glob for --dir mode (default: *.mp4).",
    )
    p.add_argument(
        "--recursive",
        action="store_true",
        help="Search subdirectories in --dir mode.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Score at most N clips (0 = all).",
    )
    p.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Optional custom VLM yes/no question bank JSON.",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Override VLM asks per frame per question (default from harness/config.json).",
    )
    p.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Optional JSONL score cache file.",
    )
    p.add_argument(
        "--cache-mode",
        choices=("hash", "mtime", "off"),
        default="hash",
        help="Cache key strategy: SHA-256 content hash (default), path+mtime, or off.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write results to .json or .csv file.",
    )
    p.add_argument(
        "--format",
        choices=("json", "csv"),
        default=None,
        help="Output format override when writing --out.",
    )
    p.add_argument(
        "--include-answers",
        action="store_true",
        help="Include raw per-frame VLM answer rows in JSON output.",
    )
    p.add_argument(
        "--allow-video-serve",
        action="store_true",
        help="Allow VLM checks even if video serve is listening on :8000/:8001 (24GB caution).",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress logs (stdout prints clean JSON).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_checks:
        reg = build_registry()
        for name, spec in reg.items():
            mem_tag = " [VLM/heavy]" if spec.heavy_memory else ""
            print(f"{name:10s}  {spec.description}{mem_tag}")
        return 0

    if not args.check:
        parser.error("Provide at least one --check (or --list-checks).")
    checks = _parse_checks(args.check)

    if not (args.video or args.dir or args.runs_csv):
        parser.error("Provide one of --video, --dir, or --runs-csv.")

    targets: list[ClipTarget] = []
    if args.video:
        if not args.video.is_file():
            raise SystemExit(f"Video file not found: {args.video}")
        prompt_text = args.prompt
        pid = args.prompt_id
        if not prompt_text and pid:
            pmap = load_prompt_map()
            prompt_text = (pmap.get(pid) or {}).get("text") or ""
        targets = [
            ClipTarget(
                video_path=args.video,
                prompt=prompt_text,
                prompt_id=pid,
                metadata={"source": "video"},
            )
        ]
    elif args.dir:
        pmap_str: dict[str, str] = {}
        if args.prompts_json:
            pmap_str = load_prompts_json(args.prompts_json)
        targets = discover_from_dir(
            args.dir,
            prompt=args.prompt,
            prompts_by_id=pmap_str,
            pattern=args.glob,
            recursive=args.recursive,
        )
    elif args.runs_csv:
        targets = discover_from_runs_csv(args.runs_csv)

    if args.limit and args.limit > 0:
        targets = targets[: args.limit]
    if not targets:
        print("No video clips found to score.", file=sys.stderr)
        return 1

    cache = None
    if args.cache and args.cache_mode != "off":
        cache = ScoreCache(args.cache, mode=args.cache_mode)

    try:
        records = run_checks(
            targets,
            checks,
            cache=cache,
            repeats=args.repeats,
            questions_path=args.questions,
            allow_video_serve=args.allow_video_serve,
            include_answers=args.include_answers,
            verbose=not args.quiet,
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.out:
        written = write_records(records, checks, args.out, fmt=args.format)
        if not args.quiet:
            print(f"Wrote {len(records)} record(s) to {written}", flush=True)
    else:
        payload = records[0] if (args.video and len(records) == 1) else records
        print(json.dumps(payload, indent=2, default=str))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
