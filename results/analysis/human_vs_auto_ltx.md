# Human tags vs automatic checks (LTX)

Compares the human review tags on the LTX-2.3 and LTX-2.5 clips with the automatic signals: CLIP similarity, flicker/chroma, motion, file integrity, viewer auto flags and the 3B/7B VLM gates.

Generated 2026-12-03T05:47:58+0200 by `viewer/human_vs_auto.py` (read-only; no tags, clips or CSVs were changed).

Convention: human `bad_output` (rejected review) is the positive class; human `ok` is the negative class. Untagged clips are excluded from agreement stats.

## LTX (2.3 + 2.5)

### Human labels

| group | clips | ok | bad_output | other outcome | tagged, no outcome | untagged | reject rate (95% CI) |
|---|---|---|---|---|---|---|---|
| all | 116 | 65 | 51 | 0 | 0 | 0 | 44% (35-53%) |
| LTX-2.3 | 58 | 30 | 28 | 0 | 0 | 0 | 48% (36-61%) |
| LTX-2.5 | 58 | 35 | 23 | 0 | 0 | 0 | 40% (28-52%) |
| LTX-2.3 2s | 20 | 11 | 9 | 0 | 0 | 0 | 45% (26-66%) |
| LTX-2.3 5s | 38 | 19 | 19 | 0 | 0 | 0 | 50% (35-65%) |
| LTX-2.5 2s | 20 | 11 | 9 | 0 | 0 | 0 | 45% (26-66%) |
| LTX-2.5 5s | 38 | 24 | 14 | 0 | 0 | 0 | 37% (23-53%) |

Quality tags (count of clips; split by human label):

| tag | clips | in bad_output | in ok |
|---|---|---|---|
| prompt_miss | 14 | 14 | 0 |
| morphing | 11 | 11 | 0 |
| subject_missing | 8 | 8 | 0 |
| identity_drift | 6 | 6 | 0 |
| low_detail | 4 | 4 | 0 |
| bad_anatomy | 4 | 4 | 0 |
| text_garbled | 2 | 2 | 0 |
| flicker | 2 | 2 | 0 |
| artifact | 1 | 1 | 0 |

Label ambiguity: 0 clips are human `ok` but carry quality tags; 10 are `bad_output` with no quality tag.

### Binary auto signals vs human reject

Fired = signal predicts reject. Baseline = accuracy of always guessing the majority human label.

| signal | n | fired | TP | FP | FN | TN | agreement | baseline | precision | recall | small n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Any auto flag (viewer AUTO badges) | 116 | 29 | 12 | 17 | 39 | 48 | 52% | 56% | 41% | 24% |  |
| File integrity (metrics bad_output) | 116 | 0 | 0 | 0 | 51 | 65 | 56% | 56% | n/a | 0% |  |
| Flicker flag | 116 | 6 | 4 | 2 | 47 | 63 | 58% | 56% | 67% | 8% |  |
| Artifact flag | 116 | 26 | 9 | 17 | 42 | 48 | 49% | 56% | 35% | 18% |  |
| stripe check | 116 | 9 | 3 | 6 | 48 | 59 | 53% | 56% | 33% | 6% |  |
| noise check | 116 | 4 | 1 | 3 | 50 | 62 | 54% | 56% | 25% | 2% |  |
| chroma (default) | 116 | 2 | 2 | 0 | 49 | 65 | 58% | 56% | 100% | 4% |  |
| chroma (strict) | 116 | 16 | 6 | 10 | 45 | 55 | 53% | 56% | 38% | 12% |  |
| Motion: near static | 116 | 65 | 26 | 39 | 25 | 26 | 45% | 56% | 40% | 51% |  |
| VLM 3B fails | 116 | 26 | 15 | 11 | 36 | 54 | 60% | 56% | 58% | 29% |  |
| VLM 7B fails | 116 | 29 | 20 | 9 | 31 | 56 | 66% | 56% | 69% | 39% |  |
| VLM 3B or 7B fails | 116 | 33 | 20 | 13 | 31 | 52 | 62% | 56% | 61% | 39% |  |
| VLM 3B and 7B both fail | 116 | 22 | 15 | 7 | 36 | 58 | 63% | 56% | 68% | 29% |  |

### Continuous auto metrics

Direction is fixed in advance (low = lower value predicts reject). AUC is P(rejected clip looks worse than accepted clip); 0.5 = chance.

| metric | dir | n ok / reject | ok mean (median) | reject mean (median) | AUC (95% CI) | best threshold rule | in-sample acc | baseline |
|---|---|---|---|---|---|---|---|---|
| CLIP prompt similarity (mean) | low | 65 / 51 | 0.3019 (0.3094) | 0.2957 (0.3014) | 0.56 (0.46-0.67) | reject if <= 0.3043 | 57% | 56% |
| CLIP similarity (worst frame) | low | 65 / 51 | 0.2896 (0.3008) | 0.2829 (0.2864) | 0.58 (0.47-0.68) | reject if <= 0.2933 | 60% | 56% |
| Frame-to-frame cosine (min) | low | 54 / 42 | 0.951 (0.9615) | 0.937 (0.9522) | 0.59 (0.48-0.71) | reject if <= 0.9185 | 64% | 56% |
| Flicker (mean) | high | 65 / 51 | 0.2299 (0.1615) | 0.3972 (0.1995) | 0.67 (0.57-0.77) | reject if >= 0.1728 | 65% | 56% |
| Flicker (max) | high | 65 / 51 | 1.0419 (0.5415) | 1.6281 (0.7523) | 0.62 (0.52-0.72) | reject if >= 0.864 | 62% | 56% |
| Flicker (MAD z-score) | high | 61 / 49 | -0.3772 (-0.9384) | 0.1159 (-0.6244) | 0.60 (0.49-0.71) | reject if >= -0.5499 | 59% | 56% |
| Stripe score | high | 65 / 51 | 1.0911 (1.069) | 1.0748 (1.0466) | 0.37 (0.27-0.47) | reject if >= 1.137 | 56% | 56% |
| Noise score | high | 65 / 51 | 1.7887 (1.3361) | 2.4705 (2.2569) | 0.67 (0.57-0.77) | reject if >= 1.704 | 70% | 56% |
| Chroma blocks (strict, max) | high | 65 / 51 | 0.0113 (0.0) | 0.0153 (0.0) | 0.43 (0.32-0.53) | reject if >= 0.0485 | 58% | 56% |
| Motion: mean flow (normalised) | low | 65 / 51 | 0.0012 (0.001) | 0.0019 (0.0011) | 0.42 (0.32-0.52) | reject if <= 7.671e-05 | 57% | 56% |
| Motion: warp error (mean) | high | 65 / 51 | 0.0118 (0.0079) | 0.0189 (0.0133) | 0.65 (0.54-0.75) | reject if >= 0.01691 | 65% | 56% |
| Motion: flow jerk (mean) | high | 65 / 51 | 0.0511 (0.0232) | 0.0767 (0.0229) | 0.53 (0.43-0.64) | reject if >= 0.1094 | 64% | 56% |
| VLM 3B overall yes-rate | low | 55 / 37 | 0.9109 (0.9714) | 0.8891 (0.8667) | 0.59 (0.47-0.71) | reject if <= 0.831 | 62% | 60% |
| VLM 3B core yes-rate | low | 65 / 51 | 0.9354 (1.0) | 0.8735 (1.0) | 0.60 (0.50-0.71) | reject if <= 0.975 | 62% | 56% |
| VLM 3B info yes-rate | low | 55 / 37 | 0.8455 (0.95) | 0.8086 (0.8) | 0.59 (0.47-0.71) | reject if <= 0.6833 | 62% | 60% |
| VLM 7B overall yes-rate | low | 56 / 32 | 0.9136 (0.9429) | 0.9084 (0.969) | 0.50 (0.38-0.63) | reject if <= 0.5533 | 65% | 64% |
| VLM 7B core yes-rate | low | 65 / 51 | 0.9456 (1.0) | 0.831 (0.9) | 0.69 (0.59-0.79) | reject if <= 0.975 | 70% | 56% |
| VLM 7B info yes-rate | low | 56 / 32 | 0.8503 (0.9) | 0.8604 (1.0) | 0.48 (0.35-0.60) | reject if <= 0.2333 | 65% | 64% |

### Per human tag: how often each signal fired (recall)

| tag | n | Any auto flag (viewer AUTO badges) | Flicker flag | Artifact flag | Motion: near static | VLM 3B fails | VLM 7B fails |
|---|---|---|---|---|---|---|---|
| (all bad_output) | 51 | 12/51 | 4/51 | 9/51 | 26/51 | 15/51 | 20/51 |
| prompt_miss | 14 | 4/14 | 1/14 | 4/14 | 8/14 | 3/14 | 4/14 |
| morphing | 11 | 3/11 | 2/11 | 1/11 | 6/11 | 3/11 | 4/11 |
| subject_missing (small n) | 8 | 2/8 | 1/8 | 1/8 | 5/8 | 5/8 | 7/8 |
| identity_drift (small n) | 6 | 0/6 | 0/6 | 0/6 | 3/6 | 3/6 | 3/6 |
| low_detail (small n) | 4 | 0/4 | 0/4 | 0/4 | 3/4 | 0/4 | 1/4 |
| bad_anatomy (small n) | 4 | 1/4 | 0/4 | 1/4 | 0/4 | 1/4 | 1/4 |
| text_garbled (small n) | 2 | 0/2 | 0/2 | 0/2 | 1/2 | 0/2 | 0/2 |
| flicker (small n) | 2 | 0/2 | 0/2 | 0/2 | 1/2 | 0/2 | 0/2 |
| artifact (small n) | 1 | 1/1 | 0/1 | 1/1 | 0/1 | 0/1 | 0/1 |

### Largest human vs auto disagreements

Independent detectors used: file_integrity, flicker_flag, artifact_flag, near_static, vlm_3b_fail, vlm_7b_fail.

Human rejected, no detector fired (14 of 51); top by how confident the VLMs were that the clip was fine:

- ltx-2.3-mlx-q8 prompt_09 seed 42 8 steps 2s: tags (none); VLM 3B 1.0, 7B 1.0, CLIP 0.3264
- ltx-2.3-mlx-q8 prompt_10 seed 42 8 steps 5s: tags bad_anatomy; VLM 3B 1.0, 7B 1.0, CLIP 0.3198
- ltx-2.3-mlx-q8 prompt_04 seed 42 8 steps 2s: tags text_garbled; VLM 3B 1.0, 7B 1.0, CLIP 0.2671
- ltx-2.3-mlx-q8 prompt_10 seed 42 8 steps 2s: tags bad_anatomy; VLM 3B 0.967, 7B 1.0, CLIP 0.3361
- ltx-2.3-mlx-q8 prompt_01 seed 2026 8 steps 5s: tags (none); VLM 3B 1.0, 7B 0.967, CLIP 0.318
- ltx-2.3-mlx-q8 prompt_04 seed 42 8 steps 5s: tags flicker; VLM 3B 0.967, 7B 1.0, CLIP 0.2566
- ltx-2.3-mlx-q8 prompt_03 seed 42 8 steps 2s: tags prompt_miss, low_detail; VLM 3B 1.0, 7B 0.92, CLIP 0.3122
- ltx-2.5-mlx-q8 prompt_10 seed 42 8 steps 5s: tags prompt_miss; VLM 3B 0.833, 7B 1.0, CLIP 0.3078
- ltx-2.5-mlx-q8 prompt_17 seed 42 8 steps 5s: tags (none); VLM 3B 0.829, 7B 0.914, CLIP 0.299
- ltx-2.5-mlx-q8 prompt_14 seed 42 8 steps 2s: tags identity_drift, morphing; VLM 3B 0.8, 7B 0.9, CLIP 0.2902

Human accepted, but detectors fired (49 of 65); top by detectors firing:

- ltx-2.5-mlx-q8 prompt_06 seed 99999 8 steps 5s: fired artifact_flag, near_static, vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.5-mlx-q8 prompt_06 seed 42 8 steps 2s: fired artifact_flag, vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.3-mlx-q8 prompt_06 seed 2026 8 steps 5s: fired near_static, vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.3-mlx-q8 prompt_08 seed 2026 8 steps 5s: fired near_static, vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.5-mlx-q8 prompt_06 seed 2026 8 steps 5s: fired near_static, vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.3-mlx-q8 prompt_06 seed 42 8 steps 2s: fired vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.5-mlx-q8 prompt_20 seed 42 8 steps 2s: fired vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.3-mlx-q8 prompt_20 seed 42 8 steps 5s: fired near_static, vlm_3b_fail; VLM 3B 0.52, 7B 0.84
- ltx-2.3-mlx-q8 prompt_20 seed 42 8 steps 2s: fired flicker_flag, artifact_flag; VLM 3B 0.76, 7B 0.64
- ltx-2.5-mlx-q8 prompt_12 seed 42 8 steps 2s: fired near_static, vlm_3b_fail; VLM 3B None, 7B 0.833

### Takeaways (generated from the numbers)

- 116 clips carry a human ok/bad_output label in LTX (2.3 + 2.5): 51 rejected (44%), 65 accepted. No untagged clips.
- Reject rate by model: LTX-2.3 28/58 (48%), LTX-2.5 23/58 (40%); the gap is within sampling noise (95% intervals overlap).
- Best binary signal by agreement: VLM 7B fails (66% agreement vs 56% for always guessing the majority; precision 69%, recall 39%, n=116).
- Never fired on labelled clips: File integrity (metrics bad_output).
- Strongest continuous separator: VLM 7B core yes-rate (AUC 0.69, 95% interval 0.59-0.79; best single threshold accuracy 70% in-sample vs 56% majority baseline). The interval excludes 0.5, so it separates ok from bad_output better than chance.
- Wrong-direction metrics (AUC reliably below 0.5, i.e. the hypothesised direction does not hold): Stripe score.
- 14 of 51 human rejects had none of the 6 independent auto detectors firing (27% blind spot); 49 of 65 accepted clips had at least one of them firing (a weak criterion: motion and VLM checks fire often).
- Best single-signal recall per human tag (tags with n>=5): subject_missing (n=8) VLM 7B fails 88% (fires on 14% of ok clips); prompt_miss (n=14) Motion: near static 57% (fires on 60% of ok clips); morphing (n=11) Motion: near static 55% (fires on 60% of ok clips); identity_drift (n=6) Motion: near static 50% (fires on 60% of ok clips).

## LTX-2.3

### Human labels

| group | clips | ok | bad_output | other outcome | tagged, no outcome | untagged | reject rate (95% CI) |
|---|---|---|---|---|---|---|---|
| all | 58 | 30 | 28 | 0 | 0 | 0 | 48% (36-61%) |
| LTX-2.3 | 58 | 30 | 28 | 0 | 0 | 0 | 48% (36-61%) |
| LTX-2.3 2s | 20 | 11 | 9 | 0 | 0 | 0 | 45% (26-66%) |
| LTX-2.3 5s | 38 | 19 | 19 | 0 | 0 | 0 | 50% (35-65%) |

Quality tags (count of clips; split by human label):

| tag | clips | in bad_output | in ok |
|---|---|---|---|
| subject_missing | 5 | 5 | 0 |
| morphing | 5 | 5 | 0 |
| prompt_miss | 4 | 4 | 0 |
| bad_anatomy | 3 | 3 | 0 |
| identity_drift | 3 | 3 | 0 |
| low_detail | 2 | 2 | 0 |
| text_garbled | 2 | 2 | 0 |
| flicker | 2 | 2 | 0 |
| artifact | 1 | 1 | 0 |

Label ambiguity: 0 clips are human `ok` but carry quality tags; 6 are `bad_output` with no quality tag.

### Binary auto signals vs human reject

Fired = signal predicts reject. Baseline = accuracy of always guessing the majority human label.

| signal | n | fired | TP | FP | FN | TN | agreement | baseline | precision | recall | small n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Any auto flag (viewer AUTO badges) | 58 | 12 | 6 | 6 | 22 | 24 | 52% | 52% | 50% | 21% |  |
| File integrity (metrics bad_output) | 58 | 0 | 0 | 0 | 28 | 30 | 52% | 52% | n/a | 0% |  |
| Flicker flag | 58 | 3 | 2 | 1 | 26 | 29 | 53% | 52% | 67% | 7% |  |
| Artifact flag | 58 | 10 | 4 | 6 | 24 | 24 | 48% | 52% | 40% | 14% |  |
| stripe check | 58 | 3 | 1 | 2 | 27 | 28 | 50% | 52% | 33% | 4% |  |
| noise check | 58 | 1 | 1 | 0 | 27 | 30 | 53% | 52% | 100% | 4% |  |
| chroma (default) | 58 | 1 | 1 | 0 | 27 | 30 | 53% | 52% | 100% | 4% |  |
| chroma (strict) | 58 | 7 | 3 | 4 | 25 | 26 | 50% | 52% | 43% | 11% |  |
| Motion: near static | 58 | 33 | 15 | 18 | 13 | 12 | 47% | 52% | 46% | 54% |  |
| VLM 3B fails | 58 | 13 | 9 | 4 | 19 | 26 | 60% | 52% | 69% | 32% |  |
| VLM 7B fails | 58 | 15 | 11 | 4 | 17 | 26 | 64% | 52% | 73% | 39% |  |
| VLM 3B or 7B fails | 58 | 16 | 11 | 5 | 17 | 25 | 62% | 52% | 69% | 39% |  |
| VLM 3B and 7B both fail | 58 | 12 | 9 | 3 | 19 | 27 | 62% | 52% | 75% | 32% |  |

### Continuous auto metrics

Direction is fixed in advance (low = lower value predicts reject). AUC is P(rejected clip looks worse than accepted clip); 0.5 = chance.

| metric | dir | n ok / reject | ok mean (median) | reject mean (median) | AUC (95% CI) | best threshold rule | in-sample acc | baseline |
|---|---|---|---|---|---|---|---|---|
| CLIP prompt similarity (mean) | low | 30 / 28 | 0.3024 (0.3075) | 0.2945 (0.2982) | 0.57 (0.42-0.72) | reject if <= 0.3048 | 60% | 52% |
| CLIP similarity (worst frame) | low | 30 / 28 | 0.2902 (0.2997) | 0.2804 (0.2871) | 0.60 (0.45-0.75) | reject if <= 0.3172 | 62% | 52% |
| Frame-to-frame cosine (min) | low | 30 / 28 | 0.9515 (0.9667) | 0.939 (0.9649) | 0.57 (0.42-0.72) | reject if <= 0.9138 | 60% | 52% |
| Flicker (mean) | high | 30 / 28 | 0.1893 (0.1425) | 0.3633 (0.2103) | 0.73 (0.59-0.86) | reject if >= 0.1616 | 71% | 52% |
| Flicker (max) | high | 30 / 28 | 0.9211 (0.5325) | 1.5567 (0.8397) | 0.65 (0.50-0.79) | reject if >= 0.5501 | 64% | 52% |
| Flicker (MAD z-score) | high | 28 / 26 | -0.4296 (-0.9515) | 0.0832 (-0.8049) | 0.57 (0.42-0.72) | reject if >= -0.5499 | 59% | 52% |
| Stripe score | high | 30 / 28 | 1.078 (1.069) | 1.062 (1.0435) | 0.34 (0.20-0.47) | reject if >= 1.104 | 53% | 52% |
| Noise score | high | 30 / 28 | 1.6814 (1.3724) | 2.5274 (2.5108) | 0.70 (0.57-0.84) | reject if >= 1.717 | 76% | 52% |
| Chroma blocks (strict, max) | high | 30 / 28 | 0.0036 (0.0) | 0.0104 (0.0) | 0.46 (0.31-0.61) | reject if >= 0.04036 | 57% | 52% |
| Motion: mean flow (normalised) | low | 30 / 28 | 0.0013 (0.0008) | 0.0021 (0.0012) | 0.38 (0.24-0.53) | reject if <= 0.0002435 | 53% | 52% |
| Motion: warp error (mean) | high | 30 / 28 | 0.0152 (0.0097) | 0.0232 (0.0144) | 0.65 (0.51-0.79) | reject if >= 0.01146 | 67% | 52% |
| Motion: flow jerk (mean) | high | 30 / 28 | 0.0683 (0.0243) | 0.0927 (0.0481) | 0.54 (0.39-0.69) | reject if >= 0.06804 | 66% | 52% |
| VLM 3B overall yes-rate | low | 27 / 20 | 0.895 (0.9) | 0.914 (0.9833) | 0.47 (0.30-0.63) | reject if <= 0.7238 | 57% | 57% |
| VLM 3B core yes-rate | low | 30 / 28 | 0.95 (1.0) | 0.8804 (1.0) | 0.59 (0.45-0.74) | reject if <= 0.9167 | 60% | 52% |
| VLM 3B info yes-rate | low | 27 / 20 | 0.8179 (0.8) | 0.845 (0.9667) | 0.48 (0.31-0.65) | reject if <= 0.3 | 60% | 57% |
| VLM 7B overall yes-rate | low | 26 / 18 | 0.9049 (0.9548) | 0.9249 (0.9857) | 0.43 (0.26-0.60) | reject if <= 0.5533 | 61% | 59% |
| VLM 7B core yes-rate | low | 30 / 28 | 0.9489 (1.0) | 0.847 (0.9417) | 0.67 (0.53-0.81) | reject if <= 0.975 | 66% | 52% |
| VLM 7B info yes-rate | low | 26 / 18 | 0.8327 (0.925) | 0.8861 (1.0) | 0.39 (0.22-0.56) | reject if <= 0.2333 | 61% | 59% |

### Per human tag: how often each signal fired (recall)

| tag | n | Any auto flag (viewer AUTO badges) | Flicker flag | Artifact flag | Motion: near static | VLM 3B fails | VLM 7B fails |
|---|---|---|---|---|---|---|---|
| (all bad_output) | 28 | 6/28 | 2/28 | 4/28 | 15/28 | 9/28 | 11/28 |
| subject_missing (small n) | 5 | 1/5 | 1/5 | 0/5 | 3/5 | 3/5 | 4/5 |
| morphing (small n) | 5 | 1/5 | 1/5 | 0/5 | 4/5 | 2/5 | 2/5 |
| prompt_miss (small n) | 4 | 2/4 | 0/4 | 2/4 | 3/4 | 1/4 | 2/4 |
| bad_anatomy (small n) | 3 | 1/3 | 0/3 | 1/3 | 0/3 | 0/3 | 0/3 |
| identity_drift (small n) | 3 | 0/3 | 0/3 | 0/3 | 3/3 | 2/3 | 2/3 |
| low_detail (small n) | 2 | 0/2 | 0/2 | 0/2 | 1/2 | 0/2 | 0/2 |
| text_garbled (small n) | 2 | 0/2 | 0/2 | 0/2 | 1/2 | 0/2 | 0/2 |
| flicker (small n) | 2 | 0/2 | 0/2 | 0/2 | 1/2 | 0/2 | 0/2 |
| artifact (small n) | 1 | 1/1 | 0/1 | 1/1 | 0/1 | 0/1 | 0/1 |

### Largest human vs auto disagreements

Independent detectors used: file_integrity, flicker_flag, artifact_flag, near_static, vlm_3b_fail, vlm_7b_fail.

Human rejected, no detector fired (7 of 28); top by how confident the VLMs were that the clip was fine:

- ltx-2.3-mlx-q8 prompt_09 seed 42 8 steps 2s: tags (none); VLM 3B 1.0, 7B 1.0, CLIP 0.3264
- ltx-2.3-mlx-q8 prompt_10 seed 42 8 steps 5s: tags bad_anatomy; VLM 3B 1.0, 7B 1.0, CLIP 0.3198
- ltx-2.3-mlx-q8 prompt_04 seed 42 8 steps 2s: tags text_garbled; VLM 3B 1.0, 7B 1.0, CLIP 0.2671
- ltx-2.3-mlx-q8 prompt_10 seed 42 8 steps 2s: tags bad_anatomy; VLM 3B 0.967, 7B 1.0, CLIP 0.3361
- ltx-2.3-mlx-q8 prompt_01 seed 2026 8 steps 5s: tags (none); VLM 3B 1.0, 7B 0.967, CLIP 0.318
- ltx-2.3-mlx-q8 prompt_04 seed 42 8 steps 5s: tags flicker; VLM 3B 0.967, 7B 1.0, CLIP 0.2566
- ltx-2.3-mlx-q8 prompt_03 seed 42 8 steps 2s: tags prompt_miss, low_detail; VLM 3B 1.0, 7B 0.92, CLIP 0.3122

Human accepted, but detectors fired (22 of 30); top by detectors firing:

- ltx-2.3-mlx-q8 prompt_06 seed 2026 8 steps 5s: fired near_static, vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.3-mlx-q8 prompt_08 seed 2026 8 steps 5s: fired near_static, vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.3-mlx-q8 prompt_06 seed 42 8 steps 2s: fired vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.3-mlx-q8 prompt_20 seed 42 8 steps 5s: fired near_static, vlm_3b_fail; VLM 3B 0.52, 7B 0.84
- ltx-2.3-mlx-q8 prompt_20 seed 42 8 steps 2s: fired flicker_flag, artifact_flag; VLM 3B 0.76, 7B 0.64
- ltx-2.3-mlx-q8 prompt_05 seed 2026 8 steps 5s: fired artifact_flag, near_static; VLM 3B 0.867, 7B 0.833
- ltx-2.3-mlx-q8 prompt_09 seed 42 8 steps 5s: fired artifact_flag, near_static; VLM 3B 0.857, 7B 1.0
- ltx-2.3-mlx-q8 prompt_09 seed 99999 8 steps 5s: fired artifact_flag, near_static; VLM 3B 0.857, 7B 1.0
- ltx-2.3-mlx-q8 prompt_18 seed 42 8 steps 2s: fired near_static, vlm_7b_fail; VLM 3B 1.0, 7B None
- ltx-2.3-mlx-q8 prompt_11 seed 42 8 steps 2s: fired artifact_flag; VLM 3B 0.667, 7B 0.667

### Takeaways (generated from the numbers)

- 58 clips carry a human ok/bad_output label in LTX-2.3: 28 rejected (48%), 30 accepted. No untagged clips.
- Best binary signal by agreement: VLM 7B fails (64% agreement vs 52% for always guessing the majority; precision 73%, recall 39%, n=58).
- Never fired on labelled clips: File integrity (metrics bad_output).
- Strongest continuous separator: Flicker (mean) (AUC 0.73, 95% interval 0.59-0.86; best single threshold accuracy 71% in-sample vs 52% majority baseline). The interval excludes 0.5, so it separates ok from bad_output better than chance.
- Wrong-direction metrics (AUC reliably below 0.5, i.e. the hypothesised direction does not hold): Stripe score.
- 7 of 28 human rejects had none of the 6 independent auto detectors firing (25% blind spot); 22 of 30 accepted clips had at least one of them firing (a weak criterion: motion and VLM checks fire often).
- Best single-signal recall per human tag (tags with n>=5): subject_missing (n=5) VLM 7B fails 80% (fires on 13% of ok clips); morphing (n=5) Motion: near static 80% (fires on 60% of ok clips).

## LTX-2.5

### Human labels

| group | clips | ok | bad_output | other outcome | tagged, no outcome | untagged | reject rate (95% CI) |
|---|---|---|---|---|---|---|---|
| all | 58 | 35 | 23 | 0 | 0 | 0 | 40% (28-52%) |
| LTX-2.5 | 58 | 35 | 23 | 0 | 0 | 0 | 40% (28-52%) |
| LTX-2.5 2s | 20 | 11 | 9 | 0 | 0 | 0 | 45% (26-66%) |
| LTX-2.5 5s | 38 | 24 | 14 | 0 | 0 | 0 | 37% (23-53%) |

Quality tags (count of clips; split by human label):

| tag | clips | in bad_output | in ok |
|---|---|---|---|
| prompt_miss | 10 | 10 | 0 |
| morphing | 6 | 6 | 0 |
| identity_drift | 3 | 3 | 0 |
| subject_missing | 3 | 3 | 0 |
| low_detail | 2 | 2 | 0 |
| bad_anatomy | 1 | 1 | 0 |

Label ambiguity: 0 clips are human `ok` but carry quality tags; 4 are `bad_output` with no quality tag.

### Binary auto signals vs human reject

Fired = signal predicts reject. Baseline = accuracy of always guessing the majority human label.

| signal | n | fired | TP | FP | FN | TN | agreement | baseline | precision | recall | small n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Any auto flag (viewer AUTO badges) | 58 | 17 | 6 | 11 | 17 | 24 | 52% | 60% | 35% | 26% |  |
| File integrity (metrics bad_output) | 58 | 0 | 0 | 0 | 23 | 35 | 60% | 60% | n/a | 0% |  |
| Flicker flag | 58 | 3 | 2 | 1 | 21 | 34 | 62% | 60% | 67% | 9% |  |
| Artifact flag | 58 | 16 | 5 | 11 | 18 | 24 | 50% | 60% | 31% | 22% |  |
| stripe check | 58 | 6 | 2 | 4 | 21 | 31 | 57% | 60% | 33% | 9% |  |
| noise check | 58 | 3 | 0 | 3 | 23 | 32 | 55% | 60% | 0% | 0% |  |
| chroma (default) | 58 | 1 | 1 | 0 | 22 | 35 | 62% | 60% | 100% | 4% |  |
| chroma (strict) | 58 | 9 | 3 | 6 | 20 | 29 | 55% | 60% | 33% | 13% |  |
| Motion: near static | 58 | 32 | 11 | 21 | 12 | 14 | 43% | 60% | 34% | 48% |  |
| VLM 3B fails | 58 | 13 | 6 | 7 | 17 | 28 | 59% | 60% | 46% | 26% |  |
| VLM 7B fails | 58 | 14 | 9 | 5 | 14 | 30 | 67% | 60% | 64% | 39% |  |
| VLM 3B or 7B fails | 58 | 17 | 9 | 8 | 14 | 27 | 62% | 60% | 53% | 39% |  |
| VLM 3B and 7B both fail | 58 | 10 | 6 | 4 | 17 | 31 | 64% | 60% | 60% | 26% |  |

### Continuous auto metrics

Direction is fixed in advance (low = lower value predicts reject). AUC is P(rejected clip looks worse than accepted clip); 0.5 = chance.

| metric | dir | n ok / reject | ok mean (median) | reject mean (median) | AUC (95% CI) | best threshold rule | in-sample acc | baseline |
|---|---|---|---|---|---|---|---|---|
| CLIP prompt similarity (mean) | low | 35 / 23 | 0.3015 (0.3099) | 0.2972 (0.3058) | 0.54 (0.39-0.70) | reject if <= 0.2196 | 62% | 60% |
| CLIP similarity (worst frame) | low | 35 / 23 | 0.2891 (0.3035) | 0.2859 (0.2852) | 0.54 (0.39-0.70) | reject if <= 0.288 | 60% | 60% |
| Frame-to-frame cosine (min) | low | 24 / 14 | 0.9502 (0.9591) | 0.9331 (0.9396) | 0.69 (0.51-0.87) | reject if <= 0.9495 | 71% | 63% |
| Flicker (mean) | high | 35 / 23 | 0.2648 (0.1779) | 0.4385 (0.1995) | 0.61 (0.46-0.76) | reject if >= 0.4814 | 67% | 60% |
| Flicker (max) | high | 35 / 23 | 1.1453 (0.5975) | 1.715 (0.671) | 0.60 (0.45-0.75) | reject if >= 1.576 | 66% | 60% |
| Flicker (MAD z-score) | high | 33 / 23 | -0.3328 (-0.8499) | 0.1528 (-0.5683) | 0.63 (0.48-0.78) | reject if >= 3.621 | 62% | 59% |
| Stripe score | high | 35 / 23 | 1.1024 (1.0684) | 1.0904 (1.0476) | 0.40 (0.25-0.55) | reject if >= 1.133 | 60% | 60% |
| Noise score | high | 35 / 23 | 1.8807 (1.1934) | 2.4011 (2.1556) | 0.65 (0.50-0.80) | reject if >= 1.919 | 66% | 60% |
| Chroma blocks (strict, max) | high | 35 / 23 | 0.0179 (0.0) | 0.0213 (0.0) | 0.40 (0.25-0.55) | reject if >= 0.2292 | 62% | 60% |
| Motion: mean flow (normalised) | low | 35 / 23 | 0.0012 (0.0012) | 0.0017 (0.0011) | 0.47 (0.31-0.62) | reject if <= 0.0005177 | 60% | 60% |
| Motion: warp error (mean) | high | 35 / 23 | 0.0089 (0.0069) | 0.0138 (0.0116) | 0.62 (0.47-0.77) | reject if >= 0.01821 | 71% | 60% |
| Motion: flow jerk (mean) | high | 35 / 23 | 0.0363 (0.0232) | 0.0573 (0.0227) | 0.49 (0.34-0.64) | reject if >= 0.08599 | 64% | 60% |
| VLM 3B overall yes-rate | low | 28 / 17 | 0.9262 (1.0) | 0.8597 (0.8333) | 0.73 (0.57-0.89) | reject if <= 0.9071 | 71% | 62% |
| VLM 3B core yes-rate | low | 35 / 23 | 0.9229 (1.0) | 0.8652 (0.95) | 0.61 (0.46-0.77) | reject if <= 0.975 | 66% | 60% |
| VLM 3B info yes-rate | low | 28 / 17 | 0.872 (1.0) | 0.7657 (0.7333) | 0.72 (0.56-0.88) | reject if <= 0.825 | 69% | 62% |
| VLM 7B overall yes-rate | low | 30 / 14 | 0.9211 (0.9286) | 0.8871 (0.8786) | 0.60 (0.42-0.79) | reject if <= 0.831 | 70% | 68% |
| VLM 7B core yes-rate | low | 35 / 23 | 0.9429 (1.0) | 0.8116 (0.9) | 0.72 (0.58-0.86) | reject if <= 0.975 | 74% | 60% |
| VLM 7B info yes-rate | low | 30 / 14 | 0.8656 (0.8833) | 0.8274 (0.8167) | 0.60 (0.41-0.78) | reject if <= 0.7417 | 73% | 68% |

### Per human tag: how often each signal fired (recall)

| tag | n | Any auto flag (viewer AUTO badges) | Flicker flag | Artifact flag | Motion: near static | VLM 3B fails | VLM 7B fails |
|---|---|---|---|---|---|---|---|
| (all bad_output) | 23 | 6/23 | 2/23 | 5/23 | 11/23 | 6/23 | 9/23 |
| prompt_miss | 10 | 2/10 | 1/10 | 2/10 | 5/10 | 2/10 | 2/10 |
| morphing (small n) | 6 | 2/6 | 1/6 | 1/6 | 2/6 | 1/6 | 2/6 |
| identity_drift (small n) | 3 | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 | 1/3 |
| subject_missing (small n) | 3 | 1/3 | 0/3 | 1/3 | 2/3 | 2/3 | 3/3 |
| low_detail (small n) | 2 | 0/2 | 0/2 | 0/2 | 2/2 | 0/2 | 1/2 |
| bad_anatomy (small n) | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 1/1 | 1/1 |

### Largest human vs auto disagreements

Independent detectors used: file_integrity, flicker_flag, artifact_flag, near_static, vlm_3b_fail, vlm_7b_fail.

Human rejected, no detector fired (7 of 23); top by how confident the VLMs were that the clip was fine:

- ltx-2.5-mlx-q8 prompt_10 seed 42 8 steps 5s: tags prompt_miss; VLM 3B 0.833, 7B 1.0, CLIP 0.3078
- ltx-2.5-mlx-q8 prompt_17 seed 42 8 steps 5s: tags (none); VLM 3B 0.829, 7B 0.914, CLIP 0.299
- ltx-2.5-mlx-q8 prompt_14 seed 42 8 steps 2s: tags identity_drift, morphing; VLM 3B 0.8, 7B 0.9, CLIP 0.2902
- ltx-2.5-mlx-q8 prompt_12 seed 42 8 steps 5s: tags prompt_miss; VLM 3B 0.833, 7B 0.833, CLIP 0.3122
- ltx-2.5-mlx-q8 prompt_17 seed 42 8 steps 2s: tags identity_drift; VLM 3B 0.8, 7B 0.829, CLIP 0.3137
- ltx-2.5-mlx-q8 prompt_15 seed 42 8 steps 5s: tags prompt_miss; VLM 3B 0.714, 7B 0.771, CLIP 0.3058
- ltx-2.5-mlx-q8 prompt_07 seed 99999 8 steps 5s: tags prompt_miss; VLM 3B 0.743, 7B 0.714, CLIP 0.2139

Human accepted, but detectors fired (27 of 35); top by detectors firing:

- ltx-2.5-mlx-q8 prompt_06 seed 99999 8 steps 5s: fired artifact_flag, near_static, vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.5-mlx-q8 prompt_06 seed 42 8 steps 2s: fired artifact_flag, vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.5-mlx-q8 prompt_06 seed 2026 8 steps 5s: fired near_static, vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.5-mlx-q8 prompt_20 seed 42 8 steps 2s: fired vlm_3b_fail, vlm_7b_fail; VLM 3B None, 7B None
- ltx-2.5-mlx-q8 prompt_12 seed 42 8 steps 2s: fired near_static, vlm_3b_fail; VLM 3B None, 7B 0.833
- ltx-2.5-mlx-q8 prompt_05 seed 42 8 steps 2s: fired artifact_flag, near_static; VLM 3B 1.0, 7B 0.833
- ltx-2.5-mlx-q8 prompt_09 seed 99999 8 steps 5s: fired flicker_flag, artifact_flag; VLM 3B 0.914, 7B 1.0
- ltx-2.5-mlx-q8 prompt_01 seed 42 8 steps 2s: fired artifact_flag, near_static; VLM 3B 1.0, 7B 1.0
- ltx-2.5-mlx-q8 prompt_03 seed 42 8 steps 5s: fired artifact_flag, near_static; VLM 3B 1.0, 7B 1.0
- ltx-2.5-mlx-q8 prompt_05 seed 42 8 steps 5s: fired artifact_flag, near_static; VLM 3B 1.0, 7B 1.0

### Takeaways (generated from the numbers)

- 58 clips carry a human ok/bad_output label in LTX-2.5: 23 rejected (40%), 35 accepted. No untagged clips.
- Best binary signal by agreement: VLM 7B fails (67% agreement vs 60% for always guessing the majority; precision 64%, recall 39%, n=58).
- Never fired on labelled clips: File integrity (metrics bad_output).
- Strongest continuous separator: VLM 3B overall yes-rate (AUC 0.73, 95% interval 0.57-0.89; best single threshold accuracy 71% in-sample vs 62% majority baseline). The interval excludes 0.5, so it separates ok from bad_output better than chance.
- 7 of 23 human rejects had none of the 6 independent auto detectors firing (30% blind spot); 27 of 35 accepted clips had at least one of them firing (a weak criterion: motion and VLM checks fire often).
- Best single-signal recall per human tag (tags with n>=5): prompt_miss (n=10) Motion: near static 50% (fires on 60% of ok clips); morphing (n=6) Motion: near static 33% (fires on 60% of ok clips).

## Caveats

- Positive class = human bad_output. Human ok = negative. Untagged / other / no-outcome clips are excluded from all agreement stats.
- Signal directions are fixed in advance (e.g. lower CLIP similarity predicts a reject); AUC below 0.5 means the direction does not hold.
- Best-threshold accuracy is in-sample (threshold chosen on the same clips), so it overstates what a held-out threshold would give.
- Clips share prompts and seeds across models and lengths, so they are not independent samples; intervals are optimistic.
- Human labels are one rater, one pass: ok-with-quality-tags and reject-without-tags rows hint at label ambiguity.
