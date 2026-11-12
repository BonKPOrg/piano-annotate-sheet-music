# Final Audit — Phase 04 Notehead Detection (after Fixes 1–5)

Date: 2026-11-12
Nature: read-only audit. No detector behaviour, threshold, fixture, evaluation
logic or ground truth was changed. The only edits made during this audit were
documentation precision fixes, listed in §7.

## 1. Phase 04 implementation verification

Verified against `src/notehead_detector.py` (2,739 lines), `src/models.py`,
`src/notehead_preprocessor.py` and `main.py`.

| Claim | Code evidence | Status |
| --- | --- | --- |
| Filled detection | `component_proposals` (component channel, lines 437/471) plus `template_proposals` filled class | Supported |
| Hollow detection | `contour_proposals` ring evidence (line 613), `hole_proposals` (line 683, tagged `channel="contour"`), template hollow class | Supported |
| Three-channel detection | `channel="component"` (437, 471), `channel="contour"` (613, 990), `channel="template"` (1140) | Supported (hole proposals are a fourth proposal *source* that feeds the contour channel, not a fourth fusion channel) |
| Evidence fusion | `fuse_proposals` (1158): clusters by normalised `dx/dy` window, keeps each `*_score` key independently, never zero-fills, class chosen by strongest independent evidence (contour ring > better template class > filled component) | Supported |
| Staff ownership | `associate_candidates` (1640+): hard band gate + half-space lattice gate, deterministic `(d_body, lattice_error, staff_id)` with `notehead_owner_tie_u` tie tolerance | Supported |
| Measure association | Same function: `measure_index` from `staff.measures` x-range; heads outside every measure rejected as `"measure"` | Supported |
| Chord-safe NMS | `suppress_duplicates` (1640): anisotropic pass 1 (`dx`, `dy` both required), containment pass 2 with a `chord_second` exemption requiring independent (non-template) evidence on both sides | Supported |
| Known same-`x` 0.5u limitation | Strict xfail `test_touching_same_x_chord_second_is_reported_as_two_heads`; the reason string records that merged ink at 0.5u cannot be split | Confirmed |
| Tempo numeral rejection | `tempo_text_regions` (line ~1870), small line-unsupported glyph rows above the top staff | Supported |
| Time-signature numeral rejection | `time_signature_regions` (~1970), ink column reaching every inter-line space at measure starts, plus a stretched-component test | Supported |
| Numeral wiring | `reject_numeral_candidates` called from `_run_detection` before NMS; reason `"numeral"` | Supported |
| Beam-fragment rejection | Fix 2 gate (`comp_width_u >= 2.0`, window ratio, `comp_aspect >= 2.2`) plus Fix 5 branches: beam bar, flat bar, narrow column | Supported |
| Binary immutability | `build_staff_bands` works on `band.copy()`; tests assert `np.array_equal(binary, before)` and `np.array_equal(band.band, untouched)` (`test_notehead_detector.py:597, 1590-1601`, `test_notehead_preprocessor.py:72, 155, 259`) | Supported |
| Visualization / debug outputs | `draw_noteheads` (2394), `render_noteheads` (2507), `save_notehead_clean_set` (2675); `main.py` writes 7 debug PNGs + 16 clean PNGs | Supported |

No documentation claim in Phase 04 was found to be contradicted by the code.
One imprecise formulation was corrected (§7): `hole_proposals` is a proposal
source that feeds the contour channel, not a separate fusion channel.

## 2. Phase 04 test results

```
.venv/Scripts/python.exe -m pytest
281 collected, 280 passed, 1 xfailed, 8 warnings in 5.13s
```

- Composition: 26 preprocessor + 106 detector + 37 independent evaluation + 75
  pitch mapper + 16 staff + 21 clef = 281.
- The xfail is the documented same-`x` 0.5u chord-second case (strict).
- Warnings are the expected "no clef candidate found; falling back to piano
  prior" messages in synthetic fixtures.

## 3. Fix 4 → Fix 5 evaluation comparison

`tools/evaluate_noteheads.py`, frozen annotation file (116 notes: 110 filled,
6 hollow), tolerance 3.5 px, one-to-one, same staff.

| Metric | Fix 4 | Fix 5 (current) |
| --- | --- | --- |
| Predictions in scope | 143 (136F/7H) | 119 (112F/7H) |
| Detection TP / FP / FN | 116 / 27 / 0 | **116 / 3 / 0** |
| Detection P / R / F1 | 0.811 / 1.000 / 0.896 | **0.975 / 1.000 / 0.987** |
| Classification P / R / F1 | 0.811 / 1.000 / 0.896 | **0.975 / 1.000 / 0.987** |
| Filled TP / FP / FN, F1 | 110 / 26 / 0, 0.894 | **110 / 2 / 0, 0.991** |
| Hollow TP / FP / FN, F1 | 6 / 1 / 0, 0.923 | **6 / 1 / 0, 0.923** |
| Type errors | 0 | **0** |
| Mean matched distance | 1.222 px | **1.222 px** (max 2.69 px) |

These match `output/evaluation/score_systems_1_2_report.txt` and
`score_systems_1_2_metrics.json` produced by this audit run.

The reported page-wide change is 384 → 311 heads (290 filled, 21 hollow). That
reduction is beam ink: 73 filled candidates removed, none added, with staff 4
losing 22 and staves 6–10 losing 49. Seven zoomed crops of dropped candidates
were visually inspected and all are beam bars; because staves 5–10 are not
annotated, this page-wide statement rests on geometry plus visual inspection,
not ground truth.

## 4. Remaining false positives and false negatives

False positives in the annotated systems (3):

- `(199.0, 122.0)` staff 1, filled — staff-1 beam stub, component exactly
  head-sized (1.17u × 0.83u, density 0.83).
- `(380.0, 122.0)` staff 1, filled — same class.
- `(131.0, 316.0)` staff 4, hollow — the false hollow documented in Fix 3.

False negatives: **0**. Recall is 1.000 and all 116 annotated notes are matched,
including the hollow ledger chord GT[61]/GT[89]/GT[90].

## 5. Ground-truth integrity

```
git status --short tests/ground_truth
(no output)
```

`tests/ground_truth/score_systems_1_2.json` is byte-identical to the committed
version. Its role in the evaluation is unchanged (116 notes, `status="complete"`).

## 6. Phase 05 actual implementation status

Phase 05 pitch identification **is implemented** — verified from source, not
documentation:

- `src/pitch_mapper.py` (≈450 lines) exports `classify_pitch`,
  `pitch_for_notehead`, `map_noteheads`, `map_page_pitches`, `pitch_table`,
  `pitch_summary`, and the frozen `NotePitch` dataclass.
- `main.py:44-46` imports it and `main.py:265` calls `map_page_pitches(page)`.
- Treble/bass mapping uses the bottom staff line as reference: treble E4 = 30,
  bass G2 = 18, `offset = (bottom_y - y) / (u/2)`, rounded diatonic index.
- Ledger handling: `_ledger_lines` derives the required count from the rounded
  staff position and stores it on every `NotePitch`.
- Ambiguity: `residual_steps` above 0.30 marks a note `ambiguous`; confidence
  follows the residual.
- Accidentals and key signatures are **not** implemented anywhere in the mapper
  and are explicitly deferred to Phase 06 in both the code comments and the
  docs. No document claims them.
- 75 tests in `tests/test_pitch_mapper.py` pass, covering clef resolution,
  pitch classes, ledger positions above/below staff, ambiguity, validation and
  page mapping.

Limitations (as documented): no real-image pitch ground truth exists, so the
311 mapped pitches are geometry output, not an accuracy measurement; no
accidentals/key signatures; no duration/voice logic; pitch inherits Phase 04
false positives.

`PROJECT_CONTEXT.md` and `to-do.md` already stated this correctly; no status
correction was needed.

## 7. Documentation inconsistencies found

- **Fixed:** `hole_proposals` was described as a separate "channel" in
  `PROJECT_CONTEXT.md` §5.29 and `to-do.md` §04.12. The code tags its proposals
  as the contour channel, so both now say "proposal source (fed into the contour
  channel)".
- **Fixed earlier in this session:** stale live counts for Fix 4 (272/271, 384
  heads, P 0.811) were reconciled to the Fix 5 state; §5.29/§5.30 and the Fix 4
  report retain their era-specific numbers as history.
- **Not an inconsistency:** historical sections quoting 264/272/384 are
  explicitly at-time statements and are internally consistent.
- **Verified, not changed:** "Target public API `annotate_sheet_music()` not
  implemented yet" — no such function exists in `src/` or `main.py`.

## 8. Git working-tree summary

```
 M PROJECT_CONTEXT.md
 M src/config.py
 M src/notehead_detector.py
 M tests/fixtures.py
 M tests/test_notehead_detector.py
 M to-do.md
?? fix-beam-false-positives.md
?? fix-false-positive.md
?? FINAL_AUDIT.md
```

- `git diff --check`: clean (no whitespace errors).
- `git diff --stat`: 6 files, +1,023 / −52 (docs + Fix 4/Fix 5 config, detector,
  tests).
- Code diff contains only the Fix 4 numeral guard and Fix 5 beam gate plus their
  config fields; no `print`, `pdb`, `breakpoint`, `TODO/FIXME`, temp paths or
  hard-coded sample coordinates were added.
- No public signature changed; new detector functions are private except
  `reject_numeral_candidates`/`tempo_text_regions`/`time_signature_regions`, which
  are additive helpers.
- No temporary diagnostic scripts remain in the project root (only `main.py`).
- `tests/` diff is additive: 8 Fix 4 tests and 9 Fix 5 tests, plus fixture
  glyph/time-signature/tempo helpers. No existing test was removed or weakened.

## 9. Final recommendation

**Ready to commit**, with two recorded caveats:

1. Precision/recall are measured only on systems 1–2 (staff IDs 1–4). The
   page-wide improvement (384 → 311 heads) is evidenced by geometry and visual
   spot checks, not by ground truth; staves 5–10 still need annotation.
2. Three in-scope false positives remain (two staff-1 beam stubs that are
   head-identical in shape and stem evidence, and one false hollow), plus the
   strict same-`x` 0.5u chord-second xfail.

No further code work is required to close Phase 04; the remaining items are
annotation coverage and the documented limitations.
