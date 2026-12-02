# Seed variance report

Seeds compared per cell: **42** (original), **2026**, **99999**.
Complete cells (all 3 seeds): **9**. Incomplete (skipped): **0**.

## Headline: which metrics are stable vs noisy across seeds

| metric | median within-cell SD | median range | seed-noise share | prompt share | steps share |
|---|---:|---:|---:|---:|---:|
| `clip_similarity` | 0.0168 | 0.0328 | 0.102 | 0.898 | 0.000 |
| `flicker_score` | 0.0670 | 0.1277 | 0.298 | 0.702 | 0.000 |
| `artifact_score` | 0.1615 | 0.2838 | 0.188 | 0.812 | 0.000 |
| `latency_s` | 42.9020 | 84.4000 | 0.950 | 0.050 | 0.000 |
| `vlm_3b_overall` | 0.0587 | 0.1000 | 0.590 | 0.410 | 0.000 |
| `vlm_3b_core_mean` | 0.0385 | 0.0667 | 0.356 | 0.644 | 0.000 |
| `vlm_7b_overall` | 0.0866 | 0.1381 | 0.656 | 0.344 | 0.000 |
| `vlm_7b_core_mean` | 0.0770 | 0.1333 | 0.390 | 0.610 | 0.000 |
| `vlm_3b_clip_wall_s` | 1.4465 | 2.8700 | 0.697 | 0.303 | 0.000 |
| `vlm_7b_clip_wall_s` | 3.0507 | 5.9900 | 0.228 | 0.772 | 0.000 |

`artifact_score` = max(`stripe_score`, `noise_score`) per clip. `flicker_score` = `flicker_mean`. Variance shares are fractions of total sum-of-squares across complete cells (seed-within-cell vs marginal prompt vs marginal steps); residual absorbs prompt×steps interactions and overlap.

## VLM pass/fail flips across seeds

| length | model | complete cells | mixed verdicts | rate |
|---|---|---:|---:|---:|
| 2s | 3b | 0 | 0 |  |
| 2s | 7b | 0 | 0 |  |
| 5s | 3b | 9 | 2 | 0.222 |
| 5s | 7b | 9 | 2 | 0.222 |

- **5s 3b mixed:** prompt_02@8[42:P;2026:F;99999:P]; prompt_09@8[42:F;2026:P;99999:P]
- **5s 7b mixed:** prompt_03@8[42:P;2026:F;99999:P]; prompt_09@8[42:F;2026:P;99999:P]

## Are step differences larger than seed spread?

Compares median |mean(steps_a) − mean(steps_b)| across prompts vs median within-cell seed range.

| length | metric | median seed range | median |Δsteps| | winner |
|---|---|---:|---:|---|
| 5s | `clip_similarity` | 0.0328 |  | **n/a** |
| 5s | `flicker_score` | 0.1277 |  | **n/a** |
| 5s | `artifact_score` | 0.2838 |  | **n/a** |
| 5s | `latency_s` | 84.4000 |  | **n/a** |
| 5s | `vlm_3b_overall` | 0.1000 |  | **n/a** |
| 5s | `vlm_3b_core_mean` | 0.0667 |  | **n/a** |
| 5s | `vlm_3b_clip_wall_s` | 2.8700 |  | **n/a** |
| 5s | `vlm_7b_overall` | 0.1500 |  | **n/a** |
| 5s | `vlm_7b_core_mean` | 0.1333 |  | **n/a** |
| 5s | `vlm_7b_clip_wall_s` | 5.9900 |  | **n/a** |

## Highest seed-range cells (top 5 per length × metric)

### 2s

### 5s

**clip_similarity**

| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | prompt_08 | 8 | 0.0615 | 0.0322 | 0.2213 | 0.2353 | 0.2828 |
| 2 | prompt_02 | 8 | 0.0416 | 0.0213 | 0.3172 | 0.3460 | 0.3044 |
| 3 | prompt_09 | 8 | 0.0357 | 0.0181 | 0.3467 | 0.3824 | 0.3696 |
| 4 | prompt_07 | 8 | 0.0332 | 0.0187 | 0.2155 | 0.2471 | 0.2139 |
| 5 | prompt_04 | 8 | 0.0328 | 0.0168 | 0.2645 | 0.2541 | 0.2317 |

**flicker_score**

| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | prompt_09 | 8 | 2.7004 | 1.3619 | 3.5746 | 0.8742 | 1.9156 |
| 2 | prompt_05 | 8 | 0.7745 | 0.4380 | 0.9536 | 0.2121 | 0.1791 |
| 3 | prompt_01 | 8 | 0.2415 | 0.1301 | 0.3622 | 0.1574 | 0.3989 |
| 4 | prompt_02 | 8 | 0.1338 | 0.0670 | 0.1859 | 0.1248 | 0.2586 |
| 5 | prompt_08 | 8 | 0.1277 | 0.0724 | 0.2214 | 0.0937 | 0.0984 |

**artifact_score**

| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | prompt_06 | 8 | 3.0175 | 1.6193 | 3.3236 | 2.8331 | 5.8506 |
| 2 | prompt_03 | 8 | 1.7858 | 0.8965 | 5.1575 | 3.3717 | 4.4028 |
| 3 | prompt_07 | 8 | 1.7037 | 0.8574 | 1.8352 | 1.1513 | 2.8550 |
| 4 | prompt_04 | 8 | 0.6117 | 0.3323 | 2.6204 | 2.0087 | 2.5396 |
| 5 | prompt_05 | 8 | 0.2838 | 0.1615 | 1.2409 | 1.5166 | 1.5247 |

**vlm_3b_overall**

| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | prompt_01 | 8 | 0.2667 | 0.1453 | 0.9667 | 1.0000 | 0.7333 |
| 2 | prompt_02 | 8 | 0.2667 | 0.1886 | 1.0000 |  | 0.7333 |
| 3 | prompt_07 | 8 | 0.2286 | 0.1190 | 0.9143 | 0.9714 | 0.7429 |
| 4 | prompt_05 | 8 | 0.1333 | 0.0770 | 1.0000 | 1.0000 | 0.8667 |
| 5 | prompt_04 | 8 | 0.0667 | 0.0385 | 0.9000 | 0.8333 | 0.8333 |

**vlm_7b_overall**

| rank | prompt | steps | range | sd | 42 | 2026 | 99999 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | prompt_01 | 8 | 0.2333 | 0.1347 | 1.0000 | 1.0000 | 0.7667 |
| 2 | prompt_07 | 8 | 0.2000 | 0.1082 | 0.9143 | 0.8857 | 0.7143 |
| 3 | prompt_05 | 8 | 0.1667 | 0.0962 | 1.0000 | 1.0000 | 0.8333 |
| 4 | prompt_09 | 8 | 0.1429 | 0.1010 |  | 0.8571 | 1.0000 |
| 5 | prompt_02 | 8 | 0.1333 | 0.0770 | 1.0000 | 1.0000 | 0.8667 |

## Most seed-sensitive prompts / steps

### 2s


### 5s

- `clip_similarity` — prompts: prompt_08 (0.0615), prompt_02 (0.0416), prompt_09 (0.0357); steps: 8 (0.0301)
- `vlm_3b_overall` — prompts: prompt_01 (0.2667), prompt_02 (0.2667), prompt_07 (0.2286); steps: 8 (0.1274)
- `vlm_7b_overall` — prompts: prompt_01 (0.2333), prompt_07 (0.2000), prompt_05 (0.1667); steps: 8 (0.1167)

## Variance decomposition by length

### 2s

| metric | median SD | median range | seed share | prompt share | steps share |
|---|---:|---:|---:|---:|---:|

### 5s

| metric | median SD | median range | seed share | prompt share | steps share |
|---|---:|---:|---:|---:|---:|
| `clip_similarity` | 0.0168 | 0.0328 | 0.102 | 0.898 | 0.000 |
| `flicker_score` | 0.0670 | 0.1277 | 0.298 | 0.702 | 0.000 |
| `artifact_score` | 0.1615 | 0.2838 | 0.188 | 0.812 | 0.000 |
| `latency_s` | 42.9020 | 84.4000 | 0.950 | 0.050 | 0.000 |
| `vlm_3b_overall` | 0.0587 | 0.1000 | 0.590 | 0.410 | 0.000 |
| `vlm_3b_core_mean` | 0.0385 | 0.0667 | 0.356 | 0.644 | 0.000 |
| `vlm_7b_overall` | 0.0866 | 0.1381 | 0.656 | 0.344 | 0.000 |
| `vlm_7b_core_mean` | 0.0770 | 0.1333 | 0.390 | 0.610 | 0.000 |
| `vlm_3b_clip_wall_s` | 1.4465 | 2.8700 | 0.697 | 0.303 | 0.000 |
| `vlm_7b_clip_wall_s` | 3.0507 | 5.9900 | 0.228 | 0.772 | 0.000 |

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

