# Seed variance report

Seeds compared per cell: **42** (original), **2026**, **99999**.
Complete cells (all 3 seeds): **9**. Incomplete (skipped): **0**.

## Headline: which metrics are stable vs noisy across seeds

| metric | median within-cell SD | median range | seed-noise share | prompt share | steps share |
|---|---:|---:|---:|---:|---:|
| `clip_similarity` | 0.0107 | 0.0194 | 0.075 | 0.925 | 0.000 |
| `flicker_score` | 0.0478 | 0.0937 | 0.654 | 0.346 | 0.000 |
| `artifact_score` | 0.1989 | 0.3873 | 0.124 | 0.876 | 0.000 |
| `latency_s` | 3.9879 | 7.9000 | 0.673 | 0.327 | 0.000 |
| `vlm_3b_overall` | 0.0192 | 0.0333 | 0.347 | 0.653 | 0.000 |
| `vlm_3b_core_mean` | 0.0000 | 0.0000 | 0.353 | 0.647 | 0.000 |
| `vlm_7b_overall` | 0.0082 | 0.0143 | 0.097 | 0.903 | 0.000 |
| `vlm_7b_core_mean` | 0.0000 | 0.0000 | 0.345 | 0.655 | 0.000 |
| `vlm_3b_clip_wall_s` | 0.8198 | 1.4200 | 0.338 | 0.662 | 0.000 |
| `vlm_7b_clip_wall_s` | 0.5643 | 1.1200 | 0.355 | 0.645 | 0.000 |

`artifact_score` = max(`stripe_score`, `noise_score`) per clip. `flicker_score` = `flicker_mean`. Variance shares are fractions of total sum-of-squares across complete cells (seed-within-cell vs marginal prompt vs marginal steps); residual absorbs prompt×steps interactions and overlap.

## VLM pass/fail flips across seeds

| length | model | complete cells | mixed verdicts | rate |
|---|---|---:|---:|---:|
| 2s | 3b | 0 | 0 |  |
| 2s | 7b | 0 | 0 |  |
| 5s | 3b | 9 | 2 | 0.222 |
| 5s | 7b | 9 | 2 | 0.222 |

- **5s 3b mixed:** prompt_01@8[42:P;2026:P;99999:F]; prompt_08@8[42:P;2026:F;99999:P]
- **5s 7b mixed:** prompt_01@8[42:P;2026:P;99999:F]; prompt_08@8[42:P;2026:F;99999:P]

## Are step differences larger than seed spread?

Compares median |mean(steps_a) − mean(steps_b)| across prompts vs median within-cell seed range.

| length | metric | median seed range | median |Δsteps| | winner |
|---|---|---:|---:|---|
| 5s | `clip_similarity` | 0.0194 |  | **n/a** |
| 5s | `flicker_score` | 0.0937 |  | **n/a** |
| 5s | `artifact_score` | 0.3873 |  | **n/a** |
| 5s | `latency_s` | 7.9000 |  | **n/a** |
| 5s | `vlm_3b_overall` | 0.0667 |  | **n/a** |
| 5s | `vlm_3b_core_mean` | 0.0000 |  | **n/a** |
| 5s | `vlm_3b_clip_wall_s` | 1.4200 |  | **n/a** |
| 5s | `vlm_7b_overall` | 0.0000 |  | **n/a** |
| 5s | `vlm_7b_core_mean` | 0.0000 |  | **n/a** |
| 5s | `vlm_7b_clip_wall_s` | 1.1200 |  | **n/a** |

## Highest seed-range cells (top 5 per length × metric)

### 2s

### 5s

**clip_similarity**

| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | prompt_09 | 8 | 0.0471 | 0.0264 | 0.3644 | 0.3173 | 0.3614 |
| 2 | prompt_01 | 8 | 0.0244 | 0.0128 | 0.3124 | 0.3180 | 0.2936 |
| 3 | prompt_06 | 8 | 0.0224 | 0.0128 | 0.2758 | 0.2979 | 0.2982 |
| 4 | prompt_05 | 8 | 0.0214 | 0.0107 | 0.2938 | 0.3035 | 0.3152 |
| 5 | prompt_02 | 8 | 0.0194 | 0.0109 | 0.3365 | 0.3546 | 0.3559 |

**flicker_score**

| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | prompt_05 | 8 | 0.2207 | 0.1262 | 0.4070 | 0.1906 | 0.1863 |
| 2 | prompt_03 | 8 | 0.1812 | 0.0936 | 0.3195 | 0.1882 | 0.1383 |
| 3 | prompt_09 | 8 | 0.1386 | 0.0772 | 0.1112 | 0.2498 | 0.1217 |
| 4 | prompt_04 | 8 | 0.1019 | 0.0535 | 0.2222 | 0.1203 | 0.1427 |
| 5 | prompt_01 | 8 | 0.0937 | 0.0478 | 0.1048 | 0.1985 | 0.1675 |

**artifact_score**

| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | prompt_03 | 8 | 1.6268 | 0.9248 | 4.8366 | 3.2609 | 3.2098 |
| 2 | prompt_09 | 8 | 1.3077 | 0.6612 | 1.6953 | 2.5197 | 1.2120 |
| 3 | prompt_06 | 8 | 1.0967 | 0.5498 | 3.8547 | 2.7580 | 3.2377 |
| 4 | prompt_07 | 8 | 0.4739 | 0.2371 | 1.5119 | 1.7649 | 1.2910 |
| 5 | prompt_04 | 8 | 0.3873 | 0.1989 | 2.2309 | 1.8435 | 2.1155 |

**vlm_3b_overall**

| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | prompt_07 | 8 | 0.2286 | 0.1190 | 0.7714 | 0.7143 | 0.9429 |
| 2 | prompt_09 | 8 | 0.1429 | 0.0825 | 0.8571 | 1.0000 | 0.8571 |
| 3 | prompt_02 | 8 | 0.1000 | 0.0577 | 1.0000 | 1.0000 | 0.9000 |
| 4 | prompt_05 | 8 | 0.0333 | 0.0192 | 0.8333 | 0.8667 | 0.8333 |
| 5 | prompt_04 | 8 | 0.0333 | 0.0192 | 0.9667 | 1.0000 | 1.0000 |

**vlm_7b_overall**

| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | prompt_07 | 8 | 0.1429 | 0.0756 | 0.8000 | 0.7714 | 0.9143 |
| 2 | prompt_08 | 8 | 0.0571 | 0.0404 | 0.9429 |  | 1.0000 |
| 3 | prompt_01 | 8 | 0.0333 | 0.0236 | 1.0000 | 0.9667 |  |
| 4 | prompt_09 | 8 | 0.0286 | 0.0165 | 1.0000 | 0.9714 | 1.0000 |
| 5 | prompt_02 | 8 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |

## Most seed-sensitive prompts / steps

### 2s


### 5s

- `clip_similarity` — prompts: prompt_09 (0.0471), prompt_01 (0.0244), prompt_06 (0.0224); steps: 8 (0.0218)
- `vlm_3b_overall` — prompts: prompt_07 (0.2286), prompt_09 (0.1429), prompt_02 (0.1000); steps: 8 (0.0673)
- `vlm_7b_overall` — prompts: prompt_07 (0.1429), prompt_08 (0.0571), prompt_01 (0.0333); steps: 8 (0.0327)

## Variance decomposition by length

### 2s

| metric | median SD | median range | seed share | prompt share | steps share |
|---|---:|---:|---:|---:|---:|

### 5s

| metric | median SD | median range | seed share | prompt share | steps share |
|---|---:|---:|---:|---:|---:|
| `clip_similarity` | 0.0107 | 0.0194 | 0.075 | 0.925 | 0.000 |
| `flicker_score` | 0.0478 | 0.0937 | 0.654 | 0.346 | 0.000 |
| `artifact_score` | 0.1989 | 0.3873 | 0.124 | 0.876 | 0.000 |
| `latency_s` | 3.9879 | 7.9000 | 0.673 | 0.327 | 0.000 |
| `vlm_3b_overall` | 0.0192 | 0.0333 | 0.347 | 0.653 | 0.000 |
| `vlm_3b_core_mean` | 0.0000 | 0.0000 | 0.353 | 0.647 | 0.000 |
| `vlm_7b_overall` | 0.0082 | 0.0143 | 0.097 | 0.903 | 0.000 |
| `vlm_7b_core_mean` | 0.0000 | 0.0000 | 0.345 | 0.655 | 0.000 |
| `vlm_3b_clip_wall_s` | 0.8198 | 1.4200 | 0.338 | 0.662 | 0.000 |
| `vlm_7b_clip_wall_s` | 0.5643 | 1.1200 | 0.355 | 0.645 | 0.000 |

## Outputs

All under `results/analysis/seed_variance/`:

- `observations.csv`
- `per_cell_stats.csv`
- `metric_aggregates.csv`
- `variance_decomposition.csv`
- `highest_variance_cells.csv`
- `seed_sensitivity_by_prompt_steps.csv`
- `vlm_pass_flips.csv`
- `steps_vs_seed.csv`
- `incomplete_cells.csv`
- `report.md`

