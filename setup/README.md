# setup/

Everything for getting models onto this Mac and Rapid-MLX ready. Nothing here generates or scores clips (see `scripts/` and `scripts/scoring/`).

| Path | What it is |
|------|------------|
| `ltx_pull_forced.sh` | Download-only helper: `rapid-mlx pull ltx-2.5-mlx-q8 --force-disk-check` under `caffeinate`, with a 3 GiB free-space guard that stops the pull. Run from anywhere: `bash setup/ltx_pull_forced.sh`. Expects `results/ltx_pull/start_meta.json` (written before launch) and logs to `results/ltx_pull/`. Used once on 2026-11-29. |
| `preflight-logs/` | Early (2026-11-20) Rapid-MLX probe outputs: `doctor.txt`, `*-check.{txt,json}` (pull `--check` verdicts), `wan-pull-attempt.txt`, `wan-pull.log`. Historical local evidence only (gitignored). |

Other setup logs stay under `results/` (`ltx-*-pull*.log`, `ltx_pull/`, `ltx-2-mlx-uv-sync.log`) and are gitignored.

Normal pull for any harness model: `.venv/bin/rapid-mlx pull <alias>` (see the top-level `README.md`, "Add a new model").

## CLI-backed adapters (`cli.bin` resolution)

Adapters with `"backend": "cli"` (such as `harness/models/ltx-2.3-mlx-q8.json`) resolve their binary in order via `scripts/harness_lib.py::resolve_cli_bin`:

1. Env var specified by `cli.bin_env` — for LTX-2.3, set `LTX_2_MLX_BIN=/path/to/ltx-2-mlx`.
2. `PATH` lookup (`shutil.which(cli.bin)`).
3. Repo-relative `cli.bin_candidates` (e.g. `.venv/bin/ltx-2-mlx`, `../ltx-2-mlx/.venv/bin/ltx-2-mlx`).
4. Repo-local `.venv/bin/<cli.bin>`.

Verify resolution without generating anything: `.venv/bin/python scripts/generate.py --model ltx-2.3-mlx-q8 --suite canary_2s --dry-run`.
