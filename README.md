# video-model-eval

Local Rapid-MLX video generation eval (Wan 2.2, LTX-2.5, …): generate → score → view.

**Rules:** never modify original clips or result CSVs; write new files. Local ops log (gitignored): `archive/NOTES.md`.

## Model-agnostic harness

Per-model knobs live in `harness/models/<id>.json` (alias, backend `serve`/`cli`, serve env / restart rules, steps mode, size/fps/frames, guidance, audio, workload limits, output naming). Suite/run definitions live in `harness/suites/<name>.json` (prompts, steps, seeds, length, resolution, repeats, gates, output/CSV layout). Shared drivers:

| Action | Command |
|--------|---------|
| List generation suites & models | `.venv/bin/python scripts/generate.py --list-suites` |
| Dry-run any suite (no server/clips) | `.venv/bin/python scripts/generate.py --model <id> --suite <name> --dry-run` |
| Generate Canary 2s | `.venv/bin/python scripts/generate.py --model <id> --suite canary_2s` |
| Generate Full 2s (20 prompts) | `.venv/bin/python scripts/generate.py --model <id> --suite full_2s` |
| Generate Canary 5s (detached + caffeinate) | `.venv/bin/python scripts/generate.py --model <id> --suite canary_5s --detached` |
| Custom probe / overrides | `.venv/bin/python scripts/generate.py --model <id> --suite probe --prompt-ids prompt_01 --seconds 5 --steps 8 --seeds 42 --dry-run` |
| Score any clip / dir / runs.csv | `.venv/bin/python scripts/scoring/score.py --check clip\|flicker\|motion\|vlm3b\|vlm7b --video <path> --prompt "<text>"` (or `--runs-csv <csv>`) |
| Score full-inventory motion | `.venv/bin/python scripts/scoring/motion_score.py` |
| Compare two models / seed variance | `.venv/bin/python scripts/compare_ltx_wan_canary_5s.py --model-a <id> --model-b <id>` / `.venv/bin/python scripts/seed_variance.py --model <id>` |
| View | `viewer/start.sh` (or `python viewer/serve.py`) → http://127.0.0.1:8765 |

Outputs: `outputs/<id>/…`, results: `results/<id>/<suite>/{runs,metrics,vlm_*}.csv`.

Wan legacy paths (`results/runs.csv`, `results/canary_5s_runs.csv`, `results/canary_seeds/…`, `results/length_test*_runs.csv`) are declared as `model_overrides` inside `harness/suites/*.json` so re-running any legacy Wan suite with `scripts/generate.py --model wan2.2-ti2v-5b-q8 --suite <name>` reproduces the exact historical layout and skips already-recorded clips.

### Add a new model

1. Copy `harness/models/ltx-2.5-mlx-q8.json` → `harness/models/<id>.json`.
2. Set `id` / `alias`, `serve.env` + `setting_env_key` (or `restart_per_setting: false` for fixed/distilled), `generation.steps`, size/fps/frames, workload max, `canary_2s` plan.
3. Pull weights (`rapid-mlx pull <alias>`; download/setup helpers live in `setup/`, e.g. `bash setup/ltx_pull_forced.sh` for the guarded LTX-2.5 q8 pull), then run generate / score / view with `--model <id>`.
4. For CLI-backed adapters (e.g. `ltx-2.3-mlx-q8`), set the adapter's `cli.bin_env` env var (`LTX_2_MLX_BIN=/path/to/ltx-2-mlx`), install the binary on `PATH`, or place it in `.venv/bin/` or `../ltx-2-mlx/.venv/bin/` (see `setup/README.md`).

### Viewer: Main grid (2s)
Wan + LTX 2s clips share the **Main grid (2s)** source filter (`source_view`); distinguish with the model filter/badge. LTX tags save under `results/<model>/full_2s/runs.csv` (Wan `results/runs.csv` untouched). LTX has one distilled setting (no Wan-equivalent 20/50 steps).

### Viewer: tags vs generation status
- The card's `generated` / `gen failed` badge is the harness result (`status` in runs.csv). The `✓ <outcome>` badge is a **human tag** only; clips with no tag show `○ untagged` and need review. The `AUTO` badges (metrics.csv) and the `3B`/`7B` VLM badges are automated checks, never tags.
- `bad_output` (tag) = human rejected review. See `docs/failure-tags.md`.
- The harness writes its generation result to `gen_outcome`, never to the human `outcome` tag column.

### Legacy scripts & backups

Retired Phase 4 scorers, superseded per-run scoring/generation scripts, one-off migrations, and prior cleanup snapshots are preserved under `archive/` (see `archive/README.md`).
