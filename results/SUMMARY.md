# Results Summary

Consolidated headline numbers for the published LTX evaluation runs (`ltx-2.3-mlx-q8` and `ltx-2.5-mlx-q8`) on Apple Silicon (macOS 26.5, `arm64`, 24 GB unified memory, `640×384`, 24 fps, distilled 8 steps).

All values below are copied directly from existing tracked CSVs (`results/ltx-2.3-mlx-q8/`, `results/ltx-2.5-mlx-q8/`), `results/analysis/ltx_2.3_vs_2.5_canary_5s.md`, and `results/analysis/human_vs_auto_ltx.md` (116 deduplicated labeled LTX clips: 58 LTX-2.3 + 58 LTX-2.5; see `results/human_labels.csv`). Nothing was recomputed.

---

## 1. Models Compared — Human Pass Rate, Automatic Pass Rate & Latency

| Model | Suite / Slice | Clips (n) | Human Accept (`ok`) | Human Reject (`bad_output`, 95% CI) | Mean Latency | CLIP Mean | `flicker_max` Mean | VLM 3B Pass | VLM 7B Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LTX-2.3 q8** | All labeled (2s + 5s) | 58 | 52% (30/58) | 48% (28/58; 36–61%) | — | — | — | — | — |
| **LTX-2.3 q8** | `full_2s` (20 prompts, seed 42) | 20 | 55% (11/20) | 45% (9/20; 26–66%) | 81.7 s | 0.2981 | 2.11 | 80% (16/20) | 70% (14/20) |
| **LTX-2.3 q8** | `canary_5s` (9 prompts × 3 seeds) | 27 | — | — | 139.5 s | 0.2965 | 0.78 | 81.5% (22/27) | 81.5% (22/27) |
| **LTX-2.3 q8** | `full_5s` (20 prompts, seed 42) | 20 | — | — | 137.9 s | 0.3006 | 0.81 | 75% (15/20) | 75% (15/20) |
| **LTX-2.3 q8** | All 5s deduplicated | 38 | 50% (19/38) | 50% (19/38; 35–65%) | — | — | — | — | — |
| **LTX-2.5 q8** | All labeled (2s + 5s) | 58 | 60% (35/58) | 40% (23/58; 28–52%) | — | — | — | — | — |
| **LTX-2.5 q8** | `full_2s` (20 prompts, seed 42) | 20 | 55% (11/20) | 45% (9/20; 26–66%) | 86.0 s | 0.2993 | 0.61 | 80% (16/20) | 70% (14/20) |
| **LTX-2.5 q8** | `canary_5s` (9 prompts × 3 seeds) | 27 | — | — | 193.5 s | 0.2949 | 1.99 | 81.5% (22/27) | 81.5% (22/27) |
| **LTX-2.5 q8** | `full_5s` (20 prompts, seed 42) | 20 | — | — | 169.3 s | 0.3036 | 1.91 | 70% (14/20) | 75% (15/20) |
| **LTX-2.5 q8** | All 5s deduplicated | 38 | 63% (24/38) | 37% (14/38; 23–53%) | — | — | — | — | — |

**Key takeaway:** On 5 s clips, LTX-2.3 q8 is ~28% faster (`139.5 s` vs `193.5 s` on `canary_5s`; `137.9 s` vs `169.3 s` on `full_5s`) with 2.5× lower `flicker_max` (`0.78` vs `1.99`) and lower seed-to-seed variance, while LTX-2.5 q8 has a slightly lower human rejection rate on 5 s (`37%` vs `50%`, overall `40%` vs `48%` — overlapping 95% confidence intervals).

---

## 2. Automatic Judge Agreement With Human Labels (`n = 116` LTX clips)

Convention from `results/analysis/human_vs_auto_ltx.md`: human `bad_output` (rejected review, 51/116 = 44%) is the positive class; human `ok` (65/116 = 56%) is the negative class. Majority-class baseline accuracy = **56%**.

### Binary Signals

| Automatic Signal | Agreement | Baseline | Precision | Recall | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---|
| **VLM 7B fails** *(best binary signal)* | **66%** | 56% | 69% | 39% | 20 / 9 / 31 / 56 |
| VLM 3B and 7B both fail | 63% | 56% | 68% | 29% | 15 / 7 / 36 / 58 |
| VLM 3B or 7B fails | 62% | 56% | 61% | 39% | 20 / 13 / 31 / 52 |
| VLM 3B fails | 60% | 56% | 58% | 29% | 15 / 11 / 36 / 54 |
| Flicker flag | 58% | 56% | 67% | 8% | 4 / 2 / 47 / 63 |
| Chroma (default) | 58% | 56% | 100% | 4% | 2 / 0 / 49 / 65 |
| File integrity (`file_bad` / legacy `bad_output`) | 56% | 56% | n/a | 0% | 0 / 0 / 51 / 65 |
| Any viewer AUTO badge | 52% | 56% | 41% | 24% | 12 / 17 / 39 / 48 |
| Artifact flag | 49% | 56% | 35% | 18% | 9 / 17 / 42 / 48 |
| Motion: near static | 45% | 56% | 40% | 51% | 26 / 39 / 25 / 26 |

### Top Continuous Separators (ROC-AUC vs Human Reject)

| Continuous Metric | Direction | AUC (95% CI) | Best In-Sample Acc | Baseline |
|---|---|---:|---:|---:|
| **VLM 7B core yes-rate** *(strongest)* | low → reject | **0.69 (0.59–0.79)** | 70% | 56% |
| Flicker (mean) | high → reject | 0.67 (0.57–0.77) | 65% | 56% |
| Noise score | high → reject | 0.67 (0.57–0.77) | 70% | 56% |
| Motion: warp error (mean) | high → reject | 0.65 (0.54–0.75) | 65% | 56% |
| Flicker (max) | high → reject | 0.62 (0.52–0.72) | 62% | 56% |
| VLM 3B core yes-rate | low → reject | 0.60 (0.50–0.71) | 62% | 56% |
| Frame-to-frame cosine (min) | low → reject | 0.59 (0.48–0.71) | 64% | 56% |
| CLIP prompt similarity (mean) | low → reject | 0.56 (0.46–0.67) | 57% | 56% |
| Stripe score *(wrong direction)* | high → reject | 0.37 (0.27–0.47) | 56% | 56% |

### Blind Spots & Failure Modes

- **27% auto blind spot:** **14 of 51** human-rejected clips triggered **none** of the 6 independent automatic detectors (`file_integrity`, `flicker_flag`, `artifact_flag`, `near_static`, `vlm_3b_fail`, `vlm_7b_fail`).
- **High false-alarm rate across combined detectors:** **49 of 65** human-accepted clips triggered at least one of those 6 detectors (mainly `near_static` and VLM checks).
- **Most common human failure tags** (all 100% inside `bad_output`, 0 inside `ok`): `prompt_miss` (14), `morphing` (11), `subject_missing` (8), `identity_drift` (6), `low_detail` (4), `bad_anatomy` (4), `text_garbled` (2), `flicker` (2), `artifact` (1).
- **What VLM 7B catches vs misses:** High recall on `subject_missing` (`7/8 = 88%` at 14% FPR on `ok` clips), weak recall on `prompt_miss` (`4/14 = 29%`), `morphing` (`4/11 = 36%`), `bad_anatomy` (`1/4 = 25%`), and `text_garbled` (`0/2`).

---

## Source Artifacts

- Consolidated human gold labels (116 deduplicated LTX clips): `results/human_labels.csv`
- Full human-vs-auto breakdown (overall + per-model): `results/analysis/human_vs_auto_ltx.md`
- Matched 27-clip LTX-2.3 vs LTX-2.5 Canary 5s comparison: `results/analysis/ltx_2.3_vs_2.5_canary_5s.md`
- Per-model seed variance reports: `results/analysis/seed_variance/ltx-2.3-mlx-q8/report.md`, `results/analysis/seed_variance/ltx-2.5-mlx-q8/report.md`
