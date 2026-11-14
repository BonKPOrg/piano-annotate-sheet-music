# Phase 12 Plan — Manual Ground Truth & Accuracy Evaluation

Status: **PLANNED (not implemented, not complete)**

This document plans the next phase. It does not modify Phases 01–11, detection thresholds, tests, ground-truth files, or generated artifacts. No human-reviewed labels are fabricated by this plan.

## 1. Goal and scope

Phase 12 establishes measurable, human-verified accuracy for the existing pipeline. The pipeline already produces noteheads, pitches, accidentals, and label placements. Phase 12 adds the missing verification layer:

- Pitch accuracy on the existing 58-entry manual validation set.
- Real-image accidental classification/association accuracy, which currently has only synthetic-fixture and smoke-test coverage.
- Human annotation readability scoring for the 309 labels produced on `samples/score.png`.
- Reuse of the already complete notehead ground truth (systems 1–2 and 3–5) without changing it.

Phase 12 is an evaluation phase. It must not change detection behavior in order to improve a metric.

## 2. Current baseline

Verified current state:

- Full test suite: 676 collected, 675 passed, 1 xfailed.
- Sample: `samples/score.png`, 717 × 861, staff space `u = 6 px`.
- Page geometry: 5 systems, 10 staves, 24 measures.
- Noteheads: 316 detected (294 filled, 22 hollow).
- Pitches: 309 identified, 7 unresolved.
- Accidentals: 26 glyph candidates, 4 classified (1 sharp, 3 flat), 22 ambiguous, 4 associated, 6 sounding changes, 2 inherited.
- Labels: 309 total (71 placed, 231 displaced, 7 least_obstructive), 6 with accidental symbols.
- Notehead ground truth:
  - `tests/ground_truth/score_systems_1_2.json`: complete, 116 notes (110 filled, 6 hollow), staff IDs 1–4.
  - `tests/ground_truth/score_systems_3_5.json`: complete, 171 notes (158 filled, 13 hollow), staff IDs 5–10.
- Pitch ground truth:
  - `tests/ground_truth/pitch_validation.json`: pending manual validation, 58 entries, 0 reviewed.
- Accidental ground truth: none.
- Annotation readability ground truth: none.

No real-image pitch, accidental, or annotation-readability accuracy claim exists.

## 3. Existing evaluation infrastructure audit

| Area | Existing infrastructure | Reuse in Phase 12 | Gap |
| --- | --- | --- | --- |
| Noteheads | `src/notehead_evaluation.py`, `tools/annotate_noteheads.py`, `tools/evaluate_noteheads.py`, two complete GT files | Reuse unchanged | None for detection metrics; do not regenerate GT |
| Pitches | `src/pitch_evaluation.py`, `tools/validate_pitches.py`, `tools/evaluate_pitches.py`, 58-entry pending file | Reuse unchanged | Human review only |
| Accidentals | `src/accidental_detector.py`, synthetic fixture, real-sample smoke test | Reuse detector outputs as predictions only | No GT schema, no review tool, no evaluator, no real-image metrics |
| Annotations | `src/annotator.py`, placement statuses, deterministic collision search | Reuse placement output and `annotations.json` | No human readability rubric, schema, review tool, or evaluator |
| Export | `src/exporter.py`, structural tests | Reuse for report generation | Serialization is not accuracy |

Important constraints:

- Detector output may be copied into a review file as a prediction.
- Detector output may never become an expected value.
- Existing GT files must not be overwritten or regenerated.
- Existing algorithms and thresholds must not change.

## 4. Proposed files to create or modify

Planning and implementation should use these paths. No implementation is performed by this plan.

Create:

- `PHASE12_PLAN.md` (this file)
- `tests/ground_truth/accidental_validation.json` (new, initially pending)
- `tests/ground_truth/annotation_readability.json` (new, initially pending)
- `src/accidental_evaluation.py`
- `src/annotation_evaluation.py`
- `tools/validate_accidentals.py`
- `tools/evaluate_accidentals.py`
- `tools/validate_annotations.py` or `tools/evaluate_annotations.py`
- `tests/test_accidental_evaluation.py`
- `tests/test_annotation_evaluation.py`
- `PHASE12_REPORT.md` after implementation

Modify:

- `PROJECT_CONTEXT.md`
- `to-do.md`
- `README.md` only after verified metrics exist

Do not modify:

- `src/accidental_detector.py`
- `src/pitch_detector.py`, `src/pitch_mapper.py`, `src/pitch_evaluation.py`
- `src/annotator.py`
- `src/notehead_detector.py`, `src/notehead_evaluation.py`
- tests for Phases 01–11
- existing ground-truth files

## 5. Ground-truth data schemas

### 5.1 Pitch validation (existing, unchanged)

Use `tests/ground_truth/pitch_validation.json` exactly as defined by `src/pitch_evaluation.py`. Status must remain `pending_manual_validation` until a human reviews all 58 entries. No schema change is proposed.

### 5.2 Accidental validation (new)

Proposed file: `tests/ground_truth/accidental_validation.json`.

Top-level fields:

```json
{
  "schema_version": 1,
  "status": "pending_manual_validation",
  "image": "samples/score.png",
  "image_width": 717,
  "image_height": 861,
  "coordinate_system": "page pixels; origin top-left; x increases right; y increases down",
  "scope_systems": [1, 2],
  "scope_staves": [1, 2, 3, 4],
  "annotator": null,
  "annotated_at": null,
  "entry_count": 0,
  "reviewed_count": 0,
  "note_entries": [],
  "glyph_entries": []
}
```

`note_entries` fields:

- `notehead_id`, `staff_id`, `system_id`
- `center_x`, `center_y`
- `predicted_explicit_accidental` (`null`, `sharp`, `flat`, `natural`)
- `predicted_association_status`
- `predicted_confidence`
- `predicted_sounding_pitch`
- `predicted_natural_pitch`
- `expected_explicit_accidental` (blank until review)
- `expected_sounding_pitch` (blank until review)
- `is_correct_explicit` (blank until review)
- `is_correct_sounding` (blank until review)
- `comment`

`glyph_entries` fields:

- `glyph_id` or stable detector index
- `staff_id`, `system_id`
- `bbox`
- `center_x`, `center_y`
- `predicted_kind` (`null`, `sharp`, `flat`, `natural`)
- `predicted_status` (`classified` or `ambiguous`)
- `predicted_confidence`
- `predicted_margin`
- `is_true_glyph` (blank until review)
- `expected_kind` (blank until review)
- `comment`

Human reviewers may append missed-glyph entries with `predicted_*` fields set to `null`. The evaluator must distinguish predicted candidates from human-added expected glyphs.

### 5.3 Annotation readability validation (new)

Proposed file: `tests/ground_truth/annotation_readability.json` or an evaluation output file with the same schema.

Top-level fields:

```json
{
  "schema_version": 1,
  "status": "pending_manual_review",
  "image": "samples/score.png",
  "image_width": 717,
  "image_height": 861,
  "coordinate_system": "page pixels; origin top-left",
  "annotator": null,
  "annotated_at": null,
  "entry_count": 0,
  "reviewed_count": 0,
  "entries": []
}
```

Each entry:

- `notehead_id`, `staff_id`, `system_id`
- `center_x`, `center_y`
- `label_text`
- `placement_status` (`placed`, `displaced`, `least_obstructive`)
- `label_bbox`
- `leader_line`
- `automated_collision` (boolean or count)
- `readability_score` (blank until review; proposed 0/1/2 scale)
- `failure_reasons` (blank until review; proposed values: `overlap_label`, `overlap_notehead`, `overlap_staff_line`, `out_of_bounds`, `leader_line_unclear`, `font_too_small`, `other`)
- `comment`

Score definition:

- `2`: readable without obstruction.
- `1`: readable but suboptimal (displaced or uses a leader line).
- `0`: unreadable or overlaps a notehead/label/staff line.

## 6. Manual review workflows

### 6.1 Pitch review (existing)

Use:

```powershell
.venv\Scripts\python.exe tools\validate_pitches.py list
.venv\Scripts\python.exe tools\validate_pitches.py show --staff 1 --notehead 12
.venv\Scripts\python.exe tools\validate_pitches.py record --staff 1 --notehead 12 --expected C5
.venv\Scripts\python.exe tools\validate_pitches.py finish --annotator "Reviewer"
.venv\Scripts\python.exe tools\evaluate_pitches.py
```

No change is proposed.

### 6.2 Accidental review (new tooling required)

Proposed commands:

```powershell
.venv\Scripts\python.exe tools\validate_accidentals.py build
.venv\Scripts\python.exe tools\validate_accidentals.py list --staff 1
.venv\Scripts\python.exe tools\validate_accidentals.py show --staff 1 --notehead 12
.venv\Scripts\python.exe tools\validate_accidentals.py record-note --staff 1 --notehead 12 --expected sharp
.venv\Scripts\python.exe tools\validate_accidentals.py record-glyph --staff 1 --index 0 --expected flat
.venv\Scripts\python.exe tools\validate_accidentals.py finish --annotator "Reviewer"
.venv\Scripts\python.exe tools\evaluate_accidentals.py
```

The tool must:

- Run the production pipeline and copy predictions into blank fields.
- Refuse to overwrite an existing file without `--force`.
- Display original score crops without drawing predictions on the score.
- Allow human-added missed glyphs.
- Refuse evaluation unless status is complete and all expected fields are filled.

### 6.3 Annotation readability review (new tooling required)

Proposed commands:

```powershell
.venv\Scripts\python.exe tools\validate_annotations.py build
.venv\Scripts\python.exe tools\validate_annotations.py show --notehead 12
.venv\Scripts\python.exe tools\validate_annotations.py record --notehead 12 --score 2
.venv\Scripts\python.exe tools\validate_annotations.py finish --annotator "Reviewer"
.venv\Scripts\python.exe tools\evaluate_annotations.py
```

The tool should display the annotated image and each label crop, but the human score must be entered manually. Automated metrics may be computed from placement data, but they cannot replace the human score.

## 7. Evaluation methodologies

### 7.1 Pitch evaluation (existing)

Metrics:

- Total reviewed.
- Correct.
- Incorrect.
- Unresolved predictions.
- Exact accuracy = correct / reviewed.
- Accuracy by clef.
- Accuracy by staff.
- Error categories: `correct`, `unresolved_prediction`, `pitch_class_error`, `octave_error`, `pitch_class_and_octave_error`.

### 7.2 Accidental evaluation (new)

Glyph detection metrics:

- Match predicted glyph to expected true glyph by same staff and center distance.
- Default tolerance: 3.5 px or 0.5u.
- TP: matched predicted/expected glyph.
- FP: unmatched predicted glyph.
- FN: unmatched expected glyph.
- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2 × precision × recall / (precision + recall), or 0 when the denominator is 0.

Glyph classification metrics:

- Among matched glyphs, count correct kind.
- Classification accuracy = correct kind / matched glyphs.

Association metrics:

- For each notehead in scope, compare predicted explicit accidental with expected explicit accidental.
- Accuracy = exact matches / reviewed noteheads.
- Report confusion counts by predicted/expected kind, including `none`.

Sounding-pitch metrics:

- Sounding pitch depends on both pitch and accidental correctness.
- Phase 12 should report accidental explicit accuracy and pitch accuracy separately.
- A combined sounding-pitch metric may be reported only when both pitch and accidental GT are complete for the same notehead.

### 7.3 Annotation readability evaluation (new)

Automated metrics:

- Total labels.
- Placed count.
- Displaced count.
- Least-obstructive count.
- Leader-line count.
- Label-label overlap count.
- Label-notehead overlap count.
- Out-of-bounds count.

Human metrics:

- Readable rate = labels scored 2 / total labels.
- Mean readability score.
- Failure-reason counts.
- Readable rate by placement status.
- Readable rate by staff and system.

Automated metrics are supporting evidence only. They do not constitute a human readability score.

## 8. Test strategy

New tests should follow the existing independent-evaluation pattern:

- Schema validation tests.
- Pending/draft/incomplete refusal tests.
- Zero-denominator metric tests.
- Deterministic tie-breaking tests.
- Human-added missed glyph tests.
- Synthetic fixture tests independent of detector output.
- Real-sample smoke tests that do not assert unverified accuracy.

Existing tests must remain unchanged and passing. The full suite should remain 676 collected plus any new Phase 12 tests.

## 9. Acceptance criteria

Phase 12 can be marked complete only when:

- `PHASE12_PLAN.md` exists and is synchronized with implementation.
- Pitch validation file is complete with all 58 entries reviewed by a human.
- Pitch metrics are generated and reported without unsupported claims.
- Accidental validation file is complete for the chosen scope.
- Accidental metrics are generated and reported.
- Annotation readability review is complete for the chosen scope.
- Readability metrics are generated and reported.
- New evaluators and tools have tests.
- Existing 676 tests still pass.
- No Phase 01–11 algorithm, threshold, test, or ground-truth file is modified.
- No detector output is used as ground truth.
- `README.md` and `PROJECT_CONTEXT.md` are updated only with verified metrics.
- No commit or push is performed.

## 10. Known risks and limitations

- Human review is time-consuming and subjective, especially for readability.
- The sample has `u = 6 px`, so pitch positions near half-step boundaries are ambiguous.
- Accidental glyphs are sparse and may be visually ambiguous at low resolution.
- False positives from beam/stem fragments may complicate glyph ground truth.
- Human-added missed glyphs must be handled carefully to avoid inflating or deflating metrics.
- Annotation readability has no objective ground truth; the rubric reduces but does not eliminate subjectivity.
- Evaluation scope may need to start with systems 1–2 before expanding to the full page.
- Existing notehead IDs can become stale if detector output changes; validation files include stale-file guards where applicable.

## 11. Dependencies on existing phases

- Phase 02: staff/system IDs, line coordinates, measures.
- Phase 04: notehead centers, types, staff ownership.
- Phase 05: pitch predictions and validation workflow.
- Phase 06: accidental glyph and association predictions.
- Phase 07: label placement output.
- Phase 09: end-to-end pipeline and JSON export.
- Phase 11: documentation and reproducibility baseline.

## 12. Proposed implementation order (future work)

1. Complete pitch human review using existing tools.
2. Run pitch evaluation and record metrics.
3. Design and implement accidental validation tooling.
4. Complete accidental human review.
5. Run accidental evaluation and record metrics.
6. Design and implement annotation readability tooling.
7. Complete readability human review.
8. Run readability evaluation and record metrics.
9. Update documentation with verified metrics only.
10. Write `PHASE12_REPORT.md`.

This order is a plan only. Implementation has not started.

## 13. Status statement

Phase 12 is **PLANNED ONLY**. No implementation, human review, metrics, or accuracy claims exist yet. Phase 11 remains complete. No Phase 13 is defined.
