# Fix 4 — Tempo/Time-Signature Numeral False Positives

Date: 2026-11-12
Scope: Phase 04 (notehead detection) only. Phase 05 existed already and was not changed.

## Problem

After Fix 3 the detector matched all 116 human-annotated notes (systems 1–2 of
`samples/score.png`), but still reported 30 false positives. Three of them were
printed numerals rather than musical symbols:

| Candidate | Location | Staff | What it is |
| --- | --- | --- | --- |
| tempo digit `7` | `(92.0, 90.5)` | 1 | metronome/tempo text above the system |
| time-signature `2` | `(617.0, 275.0)` | 3 | upper numeral of a mid-system `2/4` |
| time-signature `2` | `(618.0, 338.0)` | 4 | lower numeral of the same `2/4` |

A fourth numeral, `(66.0, 492.0)` on staff 6, appeared only in the page-wide
count (outside the annotated systems).

Root cause: the detector had no notation-text exclusion. Tempo digits sit in the
4u strip above the top staff, where the band clip ends the digit's component at
the band top. Time-signature numerals are stacked, so the component under a
candidate is narrow (0.83–1.5u) but 2.33–3.67u tall — both inside the head-size
windows. A digit and a notehead are too similar in isolation for a global shape
gate, and rejecting everything on the left side of a staff would delete genuine
measure-start notes.

## Changes made

Two local, region-based guards, both reported as `reason="numeral"` and applied
after `filter_candidates`:

1. **`tempo_text_regions`** — reads only the band rows above the top staff line
   of an upper/single staff (up to `1.0u`). Small glyphs (`0.25–2.2u` tall,
   `≤2.5u` wide, `≥0.15u` wide) that are **not** supported by a staff or ledger
   line are grouped into horizontal rows (`≥3` glyphs, `≤1.0u` gaps). A
   candidate whose bbox intersects such a row is notation text. Genuine high
   notes sit on a ledger line and are therefore never grouped.
2. **`time_signature_regions`** — reads only the first `3.0u` of each measure
   (for measure 1, after the clef when one is known). A column qualifies when
   every inter-line space has ink, adjacent strokes merge across `≤0.5u`, the
   column is `3 px…2.0u` wide, and its ink spans `≥3.2u` of the staff body.
   Inside such a column a candidate is rejected only if its own restored
   component is `≥1.35u` tall and `≤1.6u` wide. Barlines and stems are too
   narrow to form a column; chords, beams, rests and accidentals never ink every
   space at one x.

No pre-existing threshold was changed, no global size window was tightened, and
nothing is rejected merely for its x position. Slanted beam wedges were out of
scope and are untouched.

An earlier draft required ink in only three spaces and produced a false column
over a genuine staff-4 chord at `x ≈ 497`; that draft was discarded. Rule 2 as
shipped produced no false region on the sample: regions were inspected on staves
1–6 and no genuinely detected head fell inside any of them.

## Files modified

- `src/notehead_detector.py` — `_line_spans`, `_glyph_groups`,
  `tempo_text_regions`, `_measure_start_x`, `_space_row_bands`,
  `time_signature_regions`, `_bbox_intersects`, `reject_numeral_candidates`;
  wired into `_run_detection` (rejections extend the normal rejection list).
- `src/config.py` — 13 new `notehead_tempo_*` / `notehead_numeral_*` fields.
- `tests/fixtures.py` — `draw_glyph`, `draw_time_signature`,
  `draw_tempo_marking` (synthetic renderers independent of the detector).
- `tests/test_notehead_detector.py` — 8 new regression tests (89 → 97).
- `PROJECT_CONTEXT.md` — §5.30, Quick Facts, metric tables, page-wide counts.
- `to-do.md` — 04.13, status header, Phase 04/05 summary rows.

`tests/ground_truth/score_systems_1_2.json` was **not** modified.

## Test results

Command: `.venv/Scripts/python.exe -m pytest --tb=no`

```
271 passed, 1 xfailed in 5.06s
```

272 collected: 271 passed, 1 xfailed (the pre-existing strict same-`x` 0.5u
chord-second limitation). Phase 04 totals: 26 preprocessor + 97 detector + 37
evaluation = 160 tests.

New tests (all passing):

- `test_tempo_marking_digits_are_not_noteheads`
- `test_time_signature_numerals_are_not_noteheads`
- `test_genuine_head_after_time_signature_survives`
- `test_genuine_head_below_tempo_marking_survives`
- `test_ledger_note_under_notation_text_survives`
- `test_stacked_chord_at_measure_start_survives`
- `test_chord_second_at_measure_start_survives`
- `test_hollow_head_at_measure_start_survives`

The chord tests draw a same-`x` third, a displaced second and a three-note stack
directly at a measure start, i.e. the exact place the guard inspects.

## Evaluation against the frozen ground truth

Command: `.venv/Scripts/python.exe tools/evaluate_noteheads.py`
Annotations: `tests/ground_truth/score_systems_1_2.json` (116 notes: 110 filled,
6 hollow). Tolerance 3.5 px, one-to-one, same staff.

| Metric | Fix 3 (before) | Fix 4 (after) | Delta |
| --- | --- | --- | --- |
| Predictions in scope | 146 (139F/7H) | 143 (136F/7H) | −3 |
| Detection TP / FP / FN | 116 / 30 / 0 | **116 / 27 / 0** | 0 / −3 / 0 |
| Detection P / R / F1 | 0.795 / 1.000 / 0.885 | **0.811 / 1.000 / 0.896** | +0.016 / 0 / +0.011 |
| Classification P / R / F1 | 0.795 / 1.000 / 0.885 | **0.811 / 1.000 / 0.896** | +0.016 / 0 / +0.011 |
| Filled TP / FP / FN, F1 | 110 / 29 / 0, 0.884 | **110 / 26 / 0, 0.894** | +0.010 |
| Hollow TP / FP / FN, F1 | 6 / 1 / 0, 0.923 | **6 / 1 / 0, 0.923** | 0 |
| Type errors | 0 | **0** | 0 |
| Mean matched distance | 1.222 px | 1.222 px | 0 |

Page-wide: 388 → 384 detected heads (367F/21H → 363F/21H), with exactly 4
`numeral` rejections. The four removed candidates are the three in-scope
numerals above plus `(66.0, 492.0)` on staff 6. Recovery: all 116 annotated
notes remain matched; GT[61] is still the staff-3 hollow head at
`(240.5, 309.5)`, GT[89]/GT[90] the staff-4 hollow heads, and filled FN stays 0.

## Remaining false positives (27) and false negatives (0)

22 filled slanted beam wedges below staff 4 (unchanged, out of scope):

```
(75.0,358.0) (82.0,357.0) (106.0,350.0) (186.0,358.0) (192.0,357.0)
(202.0,356.0) (215.0,353.0) (289.0,361.0) (294.0,359.0) (301.0,358.5)
(306.0,356.0) (313.0,356.0) (337.5,364.0) (349.5,361.0) (361.5,358.0)
(443.0,368.5) (449.0,366.0) (455.0,365.0) (467.5,361.5) (558.0,358.0)
(565.0,357.0) (588.0,353.0)
```

Other filled fragments (4): `(199.0,122.0)` and `(380.0,122.0)` staff-1 beam
stubs; `(219.0,183.0)` staff 2; `(525.0,285.0)` staff 3.
Hollow false positive (1): `(131.0,316.0)` staff 4.

False negatives remain **0**.

Removing the beam wedges requires a beam-aware change, not a numeral rule; the
staff-1 stubs already have a documented unresolved history (04.8/04.11).

## Known limitations

- Only systems 1–2 (staff IDs 1–4) are human-annotated; systems 3–5 have no
  precision/recall measurement, and the hollow classification outside the
  annotated systems is unvalidated.
- Slanted beam wedges remain the dominant FP group and were explicitly excluded
  from this fix.
- The same-`x` `0.5u` chord-second case remains the single strict `xfail`.
- No real-image pitch accuracy claim; Phase 05 was not changed.
- Page-wide counts (384 heads, 159 treble / 225 bass, 132 ambiguous, 136
  ledger-line, mean confidence 0.601) are geometry outputs, not accuracy.

## Acceptance criteria

| Criterion | Status |
| --- | --- |
| Tempo digits rejected as noteheads | Passed — real `7` and synthetic tempo rows |
| Time-signature numerals rejected | Passed — both real `2`s and staff-6 `4/4` |
| Genuine notes near tempo/time-signature survive | Passed — 2 synthetic tests + TP 116 |
| Ledger notes survive | Passed — synthetic ledger test; ledger GT matched |
| Chord noteheads near measure boundaries survive | Passed — stacked third, displaced second, three-note stack tests |
| Hollow heads near staff beginnings survive | Passed — synthetic test; hollow F1 0.923 |
| Localized evidence, no global threshold tightening | Passed — two region guards, no existing threshold changed |
| No stale references to removed config fields | Passed — static scan found none |
| Full suite green | Passed — 272 collected, 271 passed, 1 xfailed |
| Metrics improved against frozen GT | Passed — FP 30 → 27, F1 0.885 → 0.896 |
| Frozen ground truth unmodified | Passed — `git status` clean for `tests/ground_truth` |
| Existing strict xfail preserved | Passed |
| Beam wedges untouched | Passed (out of scope, 22 remain) |
| Documentation updated | Passed — `PROJECT_CONTEXT.md` §5.30, `to-do.md` 04.13 |
| Phase 05 not changed | Passed |

## Reproducing

```
.venv/Scripts/python.exe -m pytest --tb=no
.venv/Scripts/python.exe tools/evaluate_noteheads.py
git status --short tests/ground_truth   # must be empty
```

Outputs: `output/evaluation/score_systems_1_2_report.txt`,
`score_systems_1_2_metrics.json`, `score_systems_1_2_overlay.png`; numeral crops
`output/evaluation/fix4_dbg_tempo_raw.png`,
`output/evaluation/fix4_dbg_end_system2_raw.png`.
