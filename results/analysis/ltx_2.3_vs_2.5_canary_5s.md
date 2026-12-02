# AUTOMATIC METRICS — LTX-2.3 vs LTX-2.5 Canary 5s

**Not human judgment.** Matched cells: 9 prompts × seeds {42, 2026, 99999} × steps=8.
Overlap rows used: **27**.

| metric | LTX-2.3 | LTX-2.5 |
|---|---:|---:|
| CLIP mean | 0.2965 | 0.2949 |
| flicker_max mean | 0.783 | 1.991 |
| frame_cos_min mean (morph proxy) | 0.9594 | 0.9484 |
| VLM 3B pass rate | 0.815 (22/27) | 0.815 (22/27) |
| VLM 7B pass rate | 0.815 (22/27) | 0.815 (22/27) |
| latency mean (s) | 139.5 | 193.5 |
| peak RSS mean (MiB) | 6609 (2.3 recorded) | — (2.5 mostly unrecorded) |

## Seed-to-seed variance (per-prompt range across 3 seeds @ steps=8)

| metric | 2.3 median range | 2.5 median range |
|---|---:|---:|
| CLIP | 0.0194 | 0.0328 |
| flicker_max | 0.409 | 1.180 |

CSV: `results/analysis/ltx_2.3_vs_2.5_canary_5s.csv`
Seed variance: `results/analysis/seed_variance/ltx-2.3-mlx-q8/` (complete_cells=9; 5s VLM pass flips 3B 2/9, 7B 2/9).
