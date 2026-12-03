# harness/suites/

Declarative evaluation suites run via `scripts/generate.py --model <id> --suite <name>`.

| Suite | Description |
|---|---|
| `canary_2s.json` | 9 basic prompts (`prompt_01`–`09`), 2 s (49 f), `640×384`, seed 42 — quick sanity sweep. |
| `full_2s.json` | All 20 prompts (`prompt_01`–`20`), 2 s (49 f), `640×384`, seed 42 — reuses `canary_2s` clips where present. |
| `canary_5s.json` | 9 basic prompts (`prompt_01`–`09`), 5 s (121 f), `640×384`, 3 seeds (`42, 2026, 99999`) — multi-seed stability & comparison grid. |
| `full_5s.json` | All 20 prompts (`prompt_01`–`20`), 5 s (121 f), `640×384`, seed 42 — reuses `canary_5s` seed-42 clips where present. |
| `probe.json` | Parameterized single-clip smoke/probe suite (override `--prompt-ids`, `--seconds`, `--steps`, `--seeds`). |

Historical Wan-era step-sweep and stress-probe suites (`main`, `main_canary`, `steps50`, `length_test_*`, `canary_seeds_*`) are archived locally under `archive/harness/suites/` (gitignored).
