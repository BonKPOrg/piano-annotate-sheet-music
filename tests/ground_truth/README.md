# Manual notehead ground truth — systems 1 and 2

This directory stores **human-verified** notehead annotations for real images.
Nothing here may be generated from detector predictions. An empty or
`pending_manual_annotation` file is intentional: it means no trustworthy
manual measurement exists yet.

Initial scope: the first two complete systems of `samples/score.png` (both the
upper and lower staff of each system). On that image the Phase 02 geometry
assigns these to systems 1–2 and staff IDs 1–4. Staff and system IDs always
come from the Phase 02 page geometry, not from notehead predictions.

## File format

`score_systems_1_2.json` is the annotation file consumed by
`src/notehead_evaluation.py` and `tools/evaluate_noteheads.py`.

```json
{
  "schema_version": 1,
  "status": "draft",
  "image": "samples/score.png",
  "image_width": 717,
  "image_height": 861,
  "coordinate_system": "page pixels; origin top-left; x increases right; y increases down; coordinates are notehead centres",
  "scope_systems": [1, 2],
  "annotator": "initials or name (optional)",
  "annotated_at": "2026-11-11T12:00:00+00:00",
  "note_count": 2,
  "notes": [
    {
      "system_id": 1,
      "staff_id": 1,
      "center_x": 123.5,
      "center_y": 130.0,
      "notehead_type": "filled"
    },
    {
      "system_id": 1,
      "staff_id": 2,
      "center_x": 218.0,
      "center_y": 204.5,
      "notehead_type": "hollow",
      "comment": "optional free-text note"
    }
  ]
}
```

The example coordinates above are illustrative. They are **not** annotations
of the sample and must not be copied into a real file.

### Field rules

| Field | Rule |
| --- | --- |
| `schema_version` | Must be `1`. |
| `status` | `pending_manual_annotation`, `draft`, or `complete`. Only `complete` with at least one note is evaluated. |
| `image` | Path to the original image, relative to the project root. |
| `image_width`, `image_height` | Optional positive integers; when present, every centre must lie inside the image. |
| `coordinate_system` | Free text describing the coordinate convention. |
| `scope_systems` | Staff-system IDs covered by this file. Every note's `system_id` must be in this list. |
| `annotator` | Optional human identifier. Do not invent one. |
| `annotated_at` | Optional ISO-8601 timestamp of the last human save. |
| `note_count` | Informational; the loader recomputes it from `notes`. |
| `notes` | List of notehead centres. |
| `notes[].system_id` | Phase 02 system ID, integer ≥ 1. |
| `notes[].staff_id` | Phase 02 staff ID, integer ≥ 1. A staff may belong to only one system within a file. |
| `notes[].center_x`, `center_y` | Notehead **centre** in original-page pixels (not cropped staff coordinates), floats. |
| `notes[].notehead_type` | Exactly `"filled"` or `"hollow"`. |
| `notes[].comment` | Optional string. |

The loader rejects malformed files, unknown types, notes outside
`scope_systems`, one staff assigned to two systems, duplicate locations on the
same staff, and centres outside the declared image bounds.

## Annotation workflow

1. Create the template (does not overwrite an existing file):

   ```powershell
   .venv\Scripts\python.exe tools\annotate_noteheads.py init
   ```

2. Generate enlarged reference images with staff/system boundaries:

   ```powershell
   .venv\Scripts\python.exe tools\annotate_noteheads.py preview
   ```

   Outputs:

   - `output/annotation/annotation_reference.png` — full original page with
     system boxes, staff bodies, bands and labels.
   - `output/annotation/annotation_system_01.png` and
     `annotation_system_02.png` — the scoped systems enlarged 4×, with a
     coordinate grid for fallback manual inspection.
   - `output/annotation/README.txt` — the exact commands and scope.

3. Open the interactive annotator:

   ```powershell
   .venv\Scripts\python.exe tools\annotate_noteheads.py annotate
   ```

   The tool displays the **original** image and redraws Phase 02 staff lines,
   staff bands and system boxes. No notehead detector is called.

   | Input | Action |
   | --- | --- |
   | Left click | Add a notehead centre at the pointer, using the current type. The staff is assigned by the same geometric rule the detector uses: nearest staff body with band and half-space lattice gates, tie-broken by `staff_id`. |
   | Right click | Delete the nearest annotation within ~1.5 staff spaces. |
   | `f` / `h` | Set the type for new annotations to filled / hollow. |
   | `u` or Ctrl+Z | Undo the last added annotation. |
   | Mouse wheel | Zoom around the pointer. |
   | `+` / `-` | Zoom in / out around the view centre. |
   | Arrow keys | Pan. |
   | `0` / `1` / `2` | Fit the full page / focus system 1 / focus system 2. |
   | `s` | Save as `draft` (or keep `complete` if nothing changed). |
   | `c` | Verify coverage, mark the file `complete`, and save. |
   | `q` | Save as `draft` and close. |
   | Window close | Save as `draft` automatically. |

   `c` refuses to mark a file complete unless every staff in `scope_systems`
   has at least one annotation. This prevents an accidental partial "complete"
   file. Use `s` while annotating.

   Zoom and pan do **not** change stored coordinates: clicks are converted
   directly to original-page coordinates.

4. Run the independent evaluator:

   ```powershell
   .venv\Scripts\python.exe tools\evaluate_noteheads.py
   ```

   It refuses to run while the file is not `complete` or contains no notes.
   When a complete file exists it runs the production order
   (`preprocess_image` → `detect_staff_geometry` → `detect_clefs` →
   `detect_noteheads`), filters predictions to `scope_systems`, matches them to
   the annotations, prints a report, and writes:

   - `output/evaluation/score_systems_1_2_metrics.json`
   - `output/evaluation/score_systems_1_2_report.txt`
   - `output/evaluation/score_systems_1_2_overlay.png`

## Matching and metrics

- One-to-one matching by centre distance, restricted to the **same
  `staff_id`**. The default tolerance is **3.5 px**; use
  `--tolerance` to change it.
- All candidate pairs within tolerance are sorted by
  `(distance, ground_truth_index, prediction_index)`. Pairs are accepted
  greedily, so the closest available pair wins and neither side can be reused.
- Matching ignores notehead type. A type difference is reported as a type
  error and is **never** counted as a correct classification.
- Detection metrics count any location match as TP. Unmatched predictions are
  FP; unmatched annotations are FN.
- Classification metrics count only same-type matches as TP. A matched but
  mistyped pair contributes FP and FN.
- Per-type metrics use same-type matches as TP, predictions of that type as
  the FP denominator, and annotations of that type as the FN denominator.
- Zero denominators produce `0.0` (documented convention, not a claim of
  perfect performance).

The evaluator lives in `src/notehead_evaluation.py` and does not import the
detector; it only requires `center_x`, `center_y`, `staff_id` and
`notehead_type` on prediction objects.

## Real-image status

`score_systems_1_2.json` is **complete**: a human annotated 116 noteheads (110
filled, 6 hollow) on staff IDs 1–4. It is frozen and must not be regenerated;
the current evaluation on it is recorded in `PROJECT_CONTEXT.md` and the
`fix-*.md` reports.

`score_systems_3_5.json` is **complete**: a human annotated 171 noteheads (158
filled, 13 hollow) on staff IDs 5–10 for systems 3–5. It was filled in from the
8× staff crops prepared under `output/annotation/systems_3_5/`; the separated
detector candidates in `candidates/` were never copied in. The first evaluation
(192 predictions) gave detection TP/FP/FN 167/25/4, P 0.870, R 0.977, F1 0.920;
the line-mask fix gave 170/28/1 (P 0.859, R 0.994, F1 0.921) and the
ledger-aware ownership fix gave 171/27/0 (P 0.864, R 1.000, F1 0.927)
and the dot/notch artifact gate gives 171/25/0 (P 0.872, R 1.000,
F1 0.932).

Do not infer ground truth from detector output and do not tune thresholds
against an unverified annotation set.

# Manual pitch ground truth — Phase 05

`pitch_validation.json` is the **pitch** review file consumed by
`src/pitch_evaluation.py` and `tools/evaluate_pitches.py`. It is generated by
`tools/validate_pitches.py build`, which copies detector predictions into a
blank review file: `predicted_pitch` is the machine output, while
`expected_pitch` and `is_correct` are **always blank** until a human reads the
score and records an answer. A generated file is therefore not ground truth
and must never be reported as pitch accuracy.

```json
{
  "schema_version": 1,
  "status": "pending_manual_validation",
  "image": "samples/score.png",
  "image_width": 717,
  "image_height": 861,
  "coordinate_system": "page pixels; origin top-left; x increases right; y increases down; coordinates are notehead centres",
  "scope_staves": [1, 2],
  "selection_policy": "per staff: first and last candidate by x, ...",
  "annotator": null,
  "annotated_at": null,
  "entry_count": 2,
  "reviewed_count": 0,
  "entries": [
    {
      "notehead_id": 12,
      "staff_id": 1,
      "system_id": 1,
      "center_x": 122.0,
      "center_y": 122.0,
      "predicted_pitch": "C5",
      "predicted_midi": 72,
      "predicted_status": "identified",
      "clef": "treble",
      "staff_space": 6.0,
      "staff_line_y": [112.5, 118.5, 124.5, 130.5, 136.5],
      "ledger_lines": 0,
      "selection_reason": "first_note",
      "expected_pitch": null,
      "is_correct": null,
      "comment": ""
    }
  ]
}
```

The example values are illustrative. They are not annotations of the sample
and must not be copied into a real file.

### Field rules

| Field | Rule |
| --- | --- |
| `status` | `pending_manual_validation`, `draft`, or `complete`. Only `complete` with every `expected_pitch` filled is evaluated. |
| `scope_staves` | Phase 02 staff IDs covered by the file. |
| `entries[].expected_pitch` | `null` until a human records a natural pitch such as `G4`; accidentals are rejected. |
| `entries[].is_correct` | `null` until reviewed, then a boolean that must equal `expected_pitch == predicted_pitch`. |
| `entries[].predicted_pitch` | Machine output. `null` for an `unresolved` candidate; the field is never used as ground truth. |
| `entries[].staff_line_y`, `staff_space` | Phase 02 geometry copied at review time, so the clef/line context stays visible. |

The loader rejects unknown statuses, non-natural or out-of-MIDI pitches,
non-increasing staff lines, duplicate `notehead_id` values, one staff in two
systems, centres outside the declared image bounds, and `is_correct` values
that disagree with the pitch comparison.

### Review workflow

```powershell
.venv\Scripts\python.exe tools\validate_pitches.py build
.venv\Scripts\python.exe tools\validate_pitches.py list --staff 1
.venv\Scripts\python.exe tools\validate_pitches.py show --staff 1 --notehead 12
.venv\Scripts\python.exe tools\validate_pitches.py record --staff 1 --notehead 12 --expected C5
.venv\Scripts\python.exe tools\validate_pitches.py finish --annotator "Reviewer"
```

`build` writes the blank file plus untouched original-pixel crops and a
`manifest.txt` under `output/validation/crops/`. `show` writes an inspection
image whose score crop is unmodified; an orange ring locates the reviewed
notehead and the prediction appears only in a side panel. `finish` refuses to
mark the file complete while any `expected_pitch` is blank.

### Evaluation

```powershell
.venv\Scripts\python.exe tools/evaluate_pitches.py
```

A pending, draft or partially reviewed file prints **PENDING** and exits with
code 2; no metrics are produced. With a complete file the evaluator re-runs
the production pipeline, checks that the stored predictions still match the
current detections (notehead id, staff, centre within 1 px, pitch and status),
and reports exact pitch accuracy, correct/incorrect/unresolved counts,
accuracy by clef and by staff, and error categories (`pitch_class_error`,
`octave_error`, `pitch_class_and_octave_error`, `unresolved_prediction`).
Outputs are `output/evaluation/pitch_validation_metrics.json` and
`pitch_validation_report.txt`.

The repository currently ships `pitch_validation.json` as
`pending_manual_validation` with 58 unreviewed entries, so Phase 05 pitch
accuracy is **not measured**.

