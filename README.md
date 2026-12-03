# video-model-eval

Local Apple Silicon evaluation harness comparing open-weight video generation models on short creator clips — generate clips, run automatic quality checks (CLIP, flicker/chroma, Qwen2.5-VL 3B/7B gates; optical-flow motion results are included, but the motion scorer is not tracked), review blind in a local web viewer, and measure how well automatic judges match human judgment.

---

## 1. Question

Which local video generation model is best to ship for short (2–5 s) creator clips under a fixed consumer hardware budget (**Apple Silicon Mac, 24 GB unified memory, no cloud GPU**)?

## 2. Headline Finding

Across **116 deduplicated labeled LTX clips** (58 LTX-2.3 q8, 58 LTX-2.5 q8; 20-prompt 2 s & 5 s grids plus 27-clip 3-seed 5 s canaries at `640×384`, 24 fps, distilled 8 steps), **LTX-2.3 q8 is ~28% faster on 5 s clips** (`139.5 s` vs `193.5 s` on `canary_5s`; `137.9 s` vs `169.3 s` on `full_5s`) with **2.5× lower brightness flicker** (`flicker_max` `0.78` vs `1.99`) and lower seed-to-seed variance, while **LTX-2.5 q8 had a slightly lower human rejection rate** (`40%`, 23/58 vs `48%`, 28/58 — gap within 95% CI sampling noise).

Across all 116 clips, **automatic checks alone are not safe to ship as a standalone pass/fail gate**: the strongest binary judge (**Qwen2.5-VL 7B fails**) reached **66% agreement** with human labels vs a **56% majority-class baseline** (69% precision, 39% recall; `core` yes-rate ROC-AUC `0.69`, 95% CI `0.59–0.79`), and **27% of human-rejected clips (14/51) triggered none of the 6 independent automatic detectors**. See [`results/SUMMARY.md`](results/SUMMARY.md) for the full headline tables.

**Viewer** (local review UI, `viewer/`):

![Viewer grid](docs/screenshots/viewer-grid.jpg)
*Grid tab: blind tagging grid with AUTO, VLM 3B and VLM 7B badges.*

![Clip detail](docs/screenshots/viewer-clip-detail.jpg)
*Clip detail: VLM gate answers and the raw JSON for one clip.*

![Results tab](docs/screenshots/viewer-results.png)
*Results tab: latency p50/p90 chart and table.*

---

## 3. What's in the Repo

- `prompts/` — Fixed 20-prompt evaluation bank (`basicPrompts.json` for `prompt_01`–`09`, `prompts.json` for `prompt_10`–`20`) and the locked per-prompt VLM checklist (`vlm_questions.json`).
- `harness/` — Shared config (`config.json`), model adapters (`models/*.json` for LTX-2.3, LTX-2.5, Wan 2.2), 5 core suites (`suites/*.json`, see [`harness/suites/README.md`](harness/suites/README.md)), `lib.py`, and generation driver/backends.
- `scripts/` — Unified generation CLI (`generate.py`), cross-model comparison (`compare_canary_5s.py`), seed-variance analysis (`seed_variance.py`), and `scoring/` (`score.py` + atomic CLIP, flicker/chroma, and VLM checks). The optical-flow motion scorer (`scorers/motion.py`) is gitignored for now, so `--check motion` and `motion_score.py` report it as unavailable on a fresh clone.
- `viewer/` — Zero-dependency local web UI (`serve.py`, `index.html`, `human_vs_auto.py`) for blind human review, failure tagging, and live human-vs-auto agreement analysis at `http://127.0.0.1:8765`.
- `results/` — Headline summary ([`SUMMARY.md`](results/SUMMARY.md)), consolidated 116-clip human gold labels ([`human_labels.csv`](results/human_labels.csv)), tracked LTX-2.3 & LTX-2.5 runs/metrics/VLM CSVs, and detailed reports under `results/analysis/`.
- `outputs/`, `docs/`, `setup/` — Tracked LTX-2.3 and LTX-2.5 `.mp4` clips, failure-tag and VLM ground-truth specs (`docs/`), and model setup notes (`setup/`).

---

## 4. How to Run

**Requirements:** macOS on Apple Silicon (tested on **macOS 26.5**, `arm64`, 24 GB unified memory), **Python 3.12** (`3.12.10`), `ffmpeg`/`ffprobe`, **Rapid-MLX `1.0.5`** for serve-backed models (`ltx-2.5-mlx-q8`, `wan2.2-ti2v-5b-q8`), and optional **`ltx-2-mlx` `0.18.0`** (set `LTX_2_MLX_BIN` or install on `PATH`; see [`setup/README.md`](setup/README.md)) for CLI-backed `ltx-2.3-mlx-q8`.

```bash
# 1. Create environment and install pinned dependencies
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Browse existing clips, tags, and the Human-vs-Auto Results tab (no model weights required)
bash viewer/start.sh   # opens on http://127.0.0.1:8765 (stop with: bash viewer/stop.sh)
# VLM 3B/7B badges come from the tracked per-suite results/<model>/<suite>/vlm_results_{3b,7b}.csv; the viewer's VLM registry
# is taken from harness/config.json, so no local-only results/vlm_eval/ files are needed.
# Motion signals (human-vs-auto) read the tracked LTX results in results/motion_scores_ltx.csv; the scorer that produced them is not shipped.

# 3. List configured models & suites, or dry-run any sweep (no server started, no clips written)
.venv/bin/python scripts/generate.py --list-suites
.venv/bin/python scripts/generate.py --model ltx-2.5-mlx-q8 --suite canary_5s --dry-run
.venv/bin/python scripts/generate.py --model ltx-2.3-mlx-q8 --suite canary_5s --dry-run

# 4. Run generation (requires pulling weights first via `rapid-mlx pull <alias>`)
.venv/bin/python scripts/generate.py --model ltx-2.5-mlx-q8 --suite canary_2s

# 5. Run atomic automatic checks on any clip, folder, or runs.csv
.venv/bin/python scripts/scoring/score.py --list-checks
.venv/bin/python scripts/scoring/score.py --check clip,flicker --runs-csv results/ltx-2.5-mlx-q8/canary_2s/runs.csv --limit 3
.venv/bin/python scripts/scoring/score.py --check vlm3b,vlm7b --video outputs/ltx-2.5-mlx-q8/canary_2s/8_2s_seed42/prompt_01.mp4 --prompt "<prompt text>"

# 6. Reproduce cross-model Canary 5s comparison and seed-variance reports (defaults to LTX-2.5 vs LTX-2.3)
.venv/bin/python scripts/compare_canary_5s.py
.venv/bin/python scripts/seed_variance.py --model ltx-2.5-mlx-q8
```

---

## 5. Method

1. **Fixed 20-prompt set (`prompts/`):**
   - `prompts/basicPrompts.json` (`prompt_01`–`09`): 9-prompt canary set (static scenes, camera motion, simple actions).
   - `prompts/prompts.json` (`prompt_10`–`20`): 11 harder prompts (two-subject interactions, fine motion, text rendering, complex scenes).
2. **Standardized evaluation grids:** `640×384`, 24 fps — 2 s (49 frames) and 5 s (121 frames), single distilled setting (8 steps) for LTX-2.3 and LTX-2.5, plus 3-seed stability sweeps (`seeds = {42, 2026, 99999}`) on the 9-prompt canary set (`canary_5s`).
3. **Automatic checks (`scripts/scoring/score.py`):**
   - **File integrity & visual/temporal artifacts (`flicker`):** `ffprobe`/OpenCV readability (`file_bad`, read-time alias for legacy `bad_output` headers), luma jumps (`flicker_mean`/`flicker_max`), chroma blobs, FFT stripes, and high-frequency noise.
   - **Optical-flow motion (results only; scorer not tracked):** CPU Farneback flow at 160 px wide, global/local split, temporal jerk, `near_static` flag, and warp photometric error.
   - **Prompt alignment & temporal stability (`clip`):** OpenCLIP `ViT-B-32-quickgelu` (`openai`) cosine similarity across 5 sampled frames plus inter-frame `frame_cos_min` (morphing proxy).
   - **Two-stage VLM judge (`vlm3b`, `vlm7b`):** `Qwen2.5-VL-3B-Instruct-4bit` and `Qwen2.5-VL-7B-Instruct-4bit` via `mlx-vlm` answering locked yes/no per-prompt checklists (`prompts/vlm_questions.json`; 5 frames × 2 asks; stage-1 `core` gate ≥ 0.6, stage-2 `overall` ≥ 0.6).
4. **Human review (`viewer/` & `results/human_labels.csv`):** Blind review applying structured outcomes (`ok` vs `bad_output`) and failure tags (`prompt_miss`, `morphing`, `subject_missing`, `identity_drift`, `low_detail`, `bad_anatomy`, `text_garbled`, `flicker`, `artifact`). Harness generation `status`/`gen_outcome` is kept separate from human `outcome` (see [`docs/failure-tags.md`](docs/failure-tags.md)).

---

## 6. Where Automatic Metrics Disagreed With Human Judgment

All figures below come from [`results/analysis/human_vs_auto_ltx.md`](results/analysis/human_vs_auto_ltx.md) across the 116 deduplicated labeled LTX clips (**51 human rejects [44%]**, **65 human accepts [56%]**; majority baseline = **56%**):

| Signal | Agreement (vs 56% base) | Precision | Recall | Continuous AUC (95% CI) |
|---|---:|---:|---:|---:|
| **VLM 7B fails** / `core` yes-rate | **66%** | 69% | 39% | **0.69 (0.59–0.79)** |
| VLM 3B fails / `core` yes-rate | 60% | 58% | 29% | 0.60 (0.50–0.71) |
| Flicker flag / `flicker_mean` | 58% | 67% | 8% | 0.67 (0.57–0.77) |
| Noise score | 54% | 25% | 2% | 0.67 (0.57–0.77) |
| Motion: `near_static` / `warp_err_mean` | 45% | 40% | 51% | 0.65 (0.54–0.75) |
| CLIP prompt similarity (mean) | — | — | — | 0.56 (0.46–0.67) |
| Stripe score *(inverted direction)* | 53% | 33% | 6% | 0.37 (0.27–0.47) |

- **What automatic judges caught:** VLM 7B reliably caught `subject_missing` (`7/8 = 88%` recall while firing on only `14%` of accepted clips). `flicker_mean` (`AUC 0.67`), `noise_score` (`AUC 0.67`), and optical-flow `warp_err_mean` (`AUC 0.65`) separated bad clips modestly better than chance.
- **What automatic judges missed (27% blind spot):** **14 of 51** human-rejected clips triggered **none** of the 6 independent automatic detectors — including obvious `bad_anatomy`, `text_garbled`, `prompt_miss`, and `identity_drift`/`morphing` failures that scored `0.90–1.00` on VLM 3B and 7B and `>0.31` on CLIP. Across all rejects, VLM 7B caught only `4/14` `prompt_miss`, `4/11` `morphing`, `1/4` `bad_anatomy`, and `0/2` `text_garbled`.
- **Where automatic judges over-fired:** **49 of 65** human-accepted clips triggered at least one detector — largely because `near_static` fired on `60%` of accepted clips (including calm/slow-motion scenes) and VLM checklist phrasing penalized clean clips on `prompt_06` and `prompt_20`.
- **Practical takeaway:** Use VLM 7B `core` yes-rate + flicker/warp scores to **triage and prioritize** human review, not to replace it.

---

## 7. Limitations

- **Short clips & fixed resolution:** All evaluated clips are 2 s or 5 s at `640×384` (24 fps) to fit inside 24 GB unified memory without heavy swap thrashing.
- **Small sample size:** 20 prompts (9 prompts × 3 seeds for multi-seed stability) and 116 deduplicated labeled LTX clips; confidence intervals on model reject rates and AUC are wide, and clips share prompts/seeds across models.
- **VLM question bank tuned on pilot runs before locking:** `prompts/vlm_questions.json` was tuned after viewing early pilot results (including demoting frame-containment questions to `info`) and frozen on **2026-11-27** (see [`docs/vlm-question-ground-truth.md`](docs/vlm-question-ground-truth.md)). Treat VLM agreement as calibrated rather than zero-shot out-of-distribution.
- **Wan 2.2 baseline runs not included:** The harness supports `wan2.2-ti2v-5b-q8` (`harness/models/wan2.2-ti2v-5b-q8.json`), and historical Wan-era suites are archived locally, but only LTX-2.3 and LTX-2.5 clips and results are published in this repository.
- **Single reviewer & pre-separation legacy `ok` rows:** Labels reflect one human rater in a single pass; early harness runs prior to separating `status`/`gen_outcome` from human `outcome` wrote `ok` into `outcome` (see [`docs/failure-tags.md`](docs/failure-tags.md)).

---

## 8. Further Explorations & Docs

- [`results/SUMMARY.md`](results/SUMMARY.md) — Consolidated headline metrics, latency, and human-vs-auto summary tables.
- [`results/human_labels.csv`](results/human_labels.csv) — Consolidated 116-clip human gold set (verdict, quality tags, notes).
- [`results/analysis/human_vs_auto_ltx.md`](results/analysis/human_vs_auto_ltx.md) — Full overall + per-model human-vs-auto agreement tables, per-tag recall, and top disagreements.
- [`results/analysis/ltx_2.3_vs_2.5_canary_5s.md`](results/analysis/ltx_2.3_vs_2.5_canary_5s.md) — Matched 27-clip Canary 5s automatic metrics & seed-variance comparison.
- [`results/analysis/seed_variance/ltx-2.3-mlx-q8/report.md`](results/analysis/seed_variance/ltx-2.3-mlx-q8/report.md) & [`results/analysis/seed_variance/ltx-2.5-mlx-q8/report.md`](results/analysis/seed_variance/ltx-2.5-mlx-q8/report.md) — Seed-to-seed variance reports.
- [`docs/failure-tags.md`](docs/failure-tags.md) — Failure tag taxonomy and review rules.
- [`docs/vlm-question-ground-truth.md`](docs/vlm-question-ground-truth.md) — Rules for the locked yes/no VLM checklist and two-stage pass/fail thresholds.
- [`harness/suites/README.md`](harness/suites/README.md) & [`setup/README.md`](setup/README.md) — Suite descriptions and local CLI adapter (`LTX_2_MLX_BIN`) setup.

### Model Weights & Licenses

No model weights are redistributed in this repository. Weights are pulled directly from Hugging Face under their respective upstream licenses:
- **LTX-2.3 / LTX-2.5** (`dgrauet/ltx-2.3-mlx-q8`, `MrMofer/ltx-2.5-mlx-q8`) — Lightricks LTX Video Community License (see upstream Hugging Face model cards for terms).
- **Qwen2.5-VL 3B / 7B 4-bit** (`mlx-community/Qwen2.5-VL-3B-Instruct-4bit`, `mlx-community/Qwen2.5-VL-7B-Instruct-4bit`) — Qwen / Apache-2.0.
- **OpenCLIP `ViT-B-32`** (`openai`) — MIT.
- **Wan 2.2 TI2V-5B** (supported adapter, weights/runs not included) — Apache-2.0.
