# Fix 5 — Beam-Bar False-Positive Reduction

Date: 2026-11-12
Scope: Phase 04 (notehead detection) only. Phase 05 existed already and was not changed.

## Problem

After Fix 4 the detector matched all 116 human-annotated notes (systems 1–2) with
27 false positives. Twenty-four of them were beam ink:

| Group | Count | Location |
| --- | --- | --- |
| Slanted beam wedges below staff 4 | 22 | `x` 75–588, `y` 350–368 |
| Beam bar on staff 3 | 1 | `(525.0, 285.0)` |
| Beam/elbow fragment on staff 2 | 1 | `(219.0, 183.0)` |

The remaining three were the two staff-1 beam stubs `(199.0, 122.0)` /
`(380.0, 122.0)` and one hollow false positive `(131.0, 316.0)`; they are out of
scope for this fix.

## Diagnosis

The Fix 2 gate (`comp_width_u >= 2.0` and `comp_width_u >= 1.5 × window width`,
`comp_height_u <= 1.2`, `comp_aspect >= 2.2`) only catches long bars. Stem
suppression cuts a slanted beam into short bars whose template window is
head-sized, so the bar's component is wider than the window and the ratio test
fails. Measured on the frozen set:

- every wedge component: **1.67–2.0u wide, 0.83–1.17u tall**;
- widest matched head component: **1.50u** (two heads), otherwise ≤ 1.33u;
- ink run through a wedge's own middle rows: **1.67–2.0u**;
- longest middle-row run on a matched head: **1.33u**;
- bars split by suppression: sparse component (density 0.43) with short runs;
- staff-2 fragment: 0.50u wide, 2.33u tall column;
- staff-3 false positive: 1.33u × 0.50u flat bar.

Stem evidence does **not** separate the staff-1 stubs: like genuine beamed
heads, they have stem-mask pixels in the column above/beside them, because the
beam itself is detected as stem ink. They were therefore left alone.

## Changes made

Three local, component-level branches in `filter_candidates`, each with an
explicit rejection reason:

1. **Beam bar** — `reason="beam_fragment"`. Component ≤ 1.25u tall, ≥ 1.55u wide,
   and either the middle-row ink run ≥ 1.5u or the component density ≤ 0.6.
   `_middle_run_u` measures runs on the restored band (so suppressed stems do not
   count) and run lengths are per-pixel, so a bar extending beyond the candidate
   window is still measured whole.
2. **Flat bar** — `reason="beam_fragment"`. Component ≥ 1.2u wide, ≤ 0.6u tall,
   aspect ≥ 1.8.
3. **Narrow column** — `reason="fragment"`. Component ≤ 0.65u wide and ≥ 1.6u
   tall.

A genuine head keeps a head-wide, dense component where a beam crosses its
window, so a head touching a beam or stem never triggers these branches; the
branches read only the candidate's own ink.

## Files modified

- `src/notehead_detector.py` — `_middle_run_u` and the three filter branches.
- `src/config.py` — 9 new fields: `notehead_beam_bar_min_run_u`,
  `notehead_beam_bar_min_width_u`, `notehead_beam_bar_max_height_u`,
  `notehead_beam_bar_max_density`, `notehead_flat_bar_min_width_u`,
  `notehead_flat_bar_max_height_u`, `notehead_flat_bar_min_aspect`,
  `notehead_narrow_column_max_width_u` / `notehead_narrow_column_min_height_u`.
- `tests/test_notehead_detector.py` — 9 new tests (97 → 106).
- `PROJECT_CONTEXT.md` — §5.31 and all page-wide counts.
- `to-do.md` — §04.14 and all counts.

No fixture or evaluation code changed. `tests/ground_truth/score_systems_1_2.json`
was **not** modified.

## Test results

Command: `.venv/Scripts/python.exe -m pytest`

```
281 collected, 280 passed, 1 xfailed in 5.27s
```

The `xfail` is the pre-existing strict same-`x` 0.5u chord-second limitation.
Phase 04 totals: 26 preprocessor + 106 detector + 37 evaluation = 169 tests.

New tests (all passing):

- `test_rejects_slanted_beam_bar_without_notehead`
- `test_rejects_beam_bar_split_by_stem_suppression`
- `test_keeps_heads_at_different_positions_along_one_beam`
- `test_keeps_hollow_head_under_a_beam`
- `test_keeps_chord_attached_to_one_beam`
- `test_rejects_beam_bar_on_a_ledger_line`
- `test_beam_bar_gate_keeps_a_wide_head_merged_with_beam_ink`
- `test_beam_bar_gate_rejects_wide_shallow_bar_but_keeps_head`
- `test_rejects_narrow_stem_column_without_notehead`

The bar negatives are filter-level with drawn ink, because a clean synthetic bar
is never proposed as a notehead by the real channels; the unit fixtures
reproduce the measured wedge geometry (wide, short, one continuous or sparse
run).

## Evaluation against the frozen ground truth

`tools/evaluate_noteheads.py`, `tests/ground_truth/score_systems_1_2.json`
(116 notes: 110 filled, 6 hollow), tolerance 3.5 px, one-to-one, same staff.

| Metric | Fix 4 | Fix 5 | Delta |
| --- | --- | --- | --- |
| Predictions in scope | 143 (136F/7H) | 119 (112F/7H) | −24 |
| Detection TP / FP / FN | 116 / 27 / 0 | **116 / 3 / 0** | 0 / −24 / 0 |
| Detection P / R / F1 | 0.811 / 1.000 / 0.896 | **0.975 / 1.000 / 0.987** | +0.164 / 0 / +0.091 |
| Classification P / R / F1 | 0.811 / 1.000 / 0.896 | **0.975 / 1.000 / 0.987** | +0.164 / 0 / +0.091 |
| Filled TP / FP / FN, F1 | 110 / 26 / 0, 0.894 | **110 / 2 / 0, 0.991** | +0.097 |
| Hollow TP / FP / FN, F1 | 6 / 1 / 0, 0.923 | **6 / 1 / 0, 0.923** | 0 |
| Type errors | 0 | **0** | 0 |
| Mean matched distance | 1.222 px | 1.222 px | 0 |

Recall is unchanged at 1.000 and FN stays 0, so no genuine note was lost.

## Page-wide effect

Detections 384 → 311 (363F/21H → 290F/21H). Exactly 73 filled candidates were
removed and none was added:

| Staff | 2 | 3 | 4 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Removed | 1 | 1 | 22 | 15 | 5 | 14 | 3 | 12 |

Seven zoomed crops of dropped candidates on staves 6–10 were inspected; every
one is beam ink (slanted or flat bars and the genuine heads beside them remain
detected). Because only systems 1–2 are annotated, this page-wide reduction is
supported by component geometry and the visual check, not by ground truth.

## Remaining false positives (3) and false negatives (0)

- `(199.0, 122.0)` staff 1, filled — beam stub, component exactly head-sized
  (1.17u × 0.83u, density 0.83); no conservative local test separates it.
- `(380.0, 122.0)` staff 1, filled — same class.
- `(131.0, 316.0)` staff 4, hollow — the false hollow documented in Fix 3.

False negatives in the annotated systems: **0**.

## Known limitations

- Only systems 1–2 (staff IDs 1–4) are human-annotated; staves 5–10 and systems
  3–5 have no precision/recall measurement.
- The two staff-1 stubs share head geometry *and* head-like stem evidence with
  genuine notes, so they remain.
- The same-`x` 0.5u chord-second case remains the single strict `xfail`.
- No real-image pitch accuracy claim; Phase 05 was not changed.
- Page-wide counts (311 heads, 150 treble / 161 bass, 96 ambiguous, 94
  ledger-line, mean confidence 0.615) are geometry outputs, not accuracy.

## Acceptance criteria

| Criterion | Status |
| --- | --- |
| Beam wedges rejected without noteheads | Passed — 22 of 22 below staff 4 |
| Genuine heads attached to beams kept | Passed — 3 synthetic tests + TP 116 |
| Heads at different beam positions kept | Passed |
| Hollow heads intersecting beams kept | Passed — synthetic test; hollow F1 0.923 |
| Chords attached to beams kept | Passed |
| Beam fragments near ledger lines rejected | Passed |
| Numeral/time-signature regressions preserved | Passed — Fix 4 tests still green |
| No FP increase / no FN introduced | Passed — FP 27 → 3, FN 0 |
| Ground truth unmodified | Passed — `git status` clean for `tests/ground_truth` |
| Strict xfail preserved | Passed |
| Public API unchanged | Passed — only new private helper and config fields |
| Documentation updated | Passed — `PROJECT_CONTEXT.md` §5.31, `to-do.md` §04.14 |
| Phase 05 not changed | Passed |

## Reproducing

```
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe tools/evaluate_noteheads.py
git status --short tests/ground_truth   # must be empty
```

Outputs: `output/evaluation/score_systems_1_2_report.txt`,
`score_systems_1_2_metrics.json`, `score_systems_1_2_overlay.png`; visual checks
`output/evaluation/fix5_drop_st6_209_515.png`, `fix5_drop_st7_352_595.png`,
`fix5_drop_st9_zoom.png`, `fix5_drop_st10.png`.
