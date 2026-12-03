# VLM question ground truth

**Purpose.** Rules for drafting and maintaining yes/no per-frame VLM checks in `prompts/vlm_questions.json` for the video-model-eval project. Future agents must follow this document when adding or changing questions.

**Authoritative source.** Any prompt with `"source": "user"` is **USER-AUTHORED / USER-EDITED GROUND TRUTH**: never overwrite, reword, drop, or “improve” its questions. Only fix mechanical JSON syntax if a user edit left the file unparseable (e.g. a trailing comma), without changing question text or ids.

**Currently user-owned:** prompts **01, 02, 03, 12, 15**.

**LOCKED (2026-11-27).** `prompts/vlm_questions.json` (moved unchanged from `results/vlm_questions.json`) is locked as of **2026-11-27** (America/New_York), including the fully-in-frame → `info` demotion. Backup: `results/backups/vlm_questions.json.20261127-012522.locked`. Do **not** add face questions, reword text, change ids/kinds/sources, or otherwise edit the bank unless the user explicitly unlocks it. Future agents must treat this file as frozen.

**Location.** Tracked at `docs/vlm-question-ground-truth.md`. Keep any external copies in sync when this doc changes.

---

## Question `kind`: core vs info

Every question has `"kind": "core"` or `"kind": "info"`.

**Initial auto-marking rule** (may be overridden by the user editing `kind` in the JSON):

1. The **first two** questions of each prompt are `core`.
2. Any question whose text directly mentions visibility is also `core`: substrings **`visible`**, **`visibly`**, or **`in frame` / `inside the frame`**.
3. Everything else is `info`.

**User override (2026-11-27): frame-containment is `info`, not `core`.** Demote (or keep as info) every question that asks whether the subject is fully / mostly inside the frame or not cut off at the edges — including ids `fully_in_frame`, `face_fully_in_frame`, `faces_fully_in_frame`, `subjects_fully_in_frame`, and similar. These still contribute to the stage-2 **overall** average when core passes; they never alone cause a stage-1 core fail. Do not invent new core questions to pad a prompt; if demoting leaves fewer than 2 core, report it and only promote when the question text itself mentions visibility.

**The user may change markings** by editing `"kind"` in `prompts/vlm_questions.json`. Do not “correct” user `kind` values.

---

## Two-stage clip pass/fail (thresholds in `harness/config.json`, logic in `scripts/scoring/scorers/vlm.py`; originally `archive/scripts/scoring/vlm_checks.py`)

| Constant | Value | Comparison |
| --- | ---: | --- |
| `CORE_YES_RATE_THRESHOLD` | **0.6** | a core question **fails** when its Yes-rate (5 frames × 2 runs) is **`< 0.6`** |
| `OVERALL_PASS_THRESHOLD` | **0.6** | after all core pass, clip **passes** when overall Yes-rate is **`>= 0.6`** (not `>`) |

**Stage 1 — core**

1. Ask only `kind=core` questions (all frames × 2 runs).
2. If **any** core Yes-rate `< CORE_YES_RATE_THRESHOLD` → `vlm_stage="core_fail"`, `vlm_pass=false`, list `failed_core_ids`.
3. **Do not ask or compute info questions** for that clip (info columns blank). Saves time.

**Stage 2 — overall (only if all core pass)**

1. Ask `kind=info` questions.
2. `overall` = mean Yes-rate over **all** questions of the prompt (core **and** info together).
3. `vlm_stage="overall"`; `vlm_pass = (overall >= OVERALL_PASS_THRESHOLD)`.

Info questions never cause a fail by themselves except via the combined overall average in stage 2.

---

## User’s exact questions — verbatim (selected)

### prompt_01 — *a red apple spinning slowly on a wooden table, soft daylight*

| id | kind | text |
| --- | --- | --- |
| `apple_visible` | core | Is there a red apple visible in this image? |
| `table_visible` | core | Is there a wooden table visible in this image? |
| `exactly_one_apple` | core | Is there exactly one apple visible? |
| `not_deformed` | info | Does the apple look intact and not melted, fused, or badly deformed? |
| `fully_in_frame` | info | Is the apple fully inside the frame with no important parts cut off? |
| `placement` | info | Is the apple placed on the table? |

### prompt_02 — *a ceramic coffee mug on a marble countertop, soft window light, gentle steam*

| id | kind | text |
| --- | --- | --- |
| `mug_visible` | core | Is there a coffee mug visible in this image? |
| `countertop_visible` | core | Is there a visible marble countertop? |
| `exactly_one_mug` | core | Is there exactly one mug visible? |
| `not_deformed` | info | Does the mug look intact and not melted, fused, or badly deformed? |
| `fully_in_frame` | info | Is the mug fully inside the frame with no important parts cut off? |
| `placement` | info | Is the mug placed on the countertop? |

### prompt_03 — *an empty city street at dusk after rain, wet asphalt reflecting neon signs*

| id | kind | text |
| --- | --- | --- |
| `street_present` | core | Is a city street or road visible in this image? |
| `neonsign_visible` | core | Is there at least one visible neon sign? |
| `wet_or_reflective` | info | Does the street look wet or reflective? |
| `not_scrambled` | info | Is this a coherent street scene (not scrambled or badly deformed)? |
| `fully_in_frame` | info | Is the main street scene fully framed without being cut off oddly? |

### prompt_12 / prompt_15 (user-edited)

- **12** `reflection_visible` (core): *Is a reflection of a kitchen window or bright light visible on the teapot?*
- **15** added `holding` (info): *Is the barista holding the cup?*

---

## What the AI drafts missed (inferred from user edits)

1. Supporting **setting objects** named in the prompt.
2. **Spatial / relational placement** (X on Y).
3. Prompt-specific attribute nouns (e.g. **kitchen** window).
4. **Action/holding** implied by verbs (handing → holding).

---

## Style and rules (non-user prompts)

- Yes/No only; shared `_meta.preamble`.
- Cover subjects, count, setting/props, placement, action/holding when present, integrity, framing.
- Use prompt-specific nouns; stable `snake_case` ids.
- `"source": "user"` for user-owned prompts — never flip to AI.
- Do not invent motion-only questions a still frame cannot answer unless the user adds them.
- Do not replace user text or user `kind` values.

---

## Conventions checklist

1. List nouns/relations/verbs in the prompt.
2. Presence (+ count), setting/props, placement, action/holding, integrity, framing.
3. Set or respect `"kind"` (`core`/`info`); user edits win.
4. Mark `"source"` correctly; leave every `"user"` prompt untouched.
