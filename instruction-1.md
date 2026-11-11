# Manual notehead annotation walkthrough (systems 1–2)

This guide covers exactly the four scoped staves of `samples/score.png`:

| System | Staff ID | Position |
| --- | --- | --- |
| 1 | 1 | upper (treble) |
| 1 | 2 | lower (bass) |
| 2 | 3 | upper (treble) |
| 2 | 4 | lower (bass) |

Annotation file: `tests/ground_truth/score_systems_1_2.json` (currently an empty
`pending_manual_annotation` template).

The tool shows only the original image plus Phase 02 staff/system geometry. It
never calls the notehead detector, and the JSON is never generated from
predictions.

---

## 1. Launch the annotation UI

Run everything from the project root (`annotate_sheet_music/`).

```bash
.venv/Scripts/python.exe tools/annotate_noteheads.py annotate
```

Optional flags (defaults already point at the right file and scope):

```bash
.venv/Scripts/python.exe tools/annotate_noteheads.py annotate \
    --annotator "your initials" \
    --focus-system 1
```

- `--annotator` stores a name/initials in the JSON (optional but recommended).
- `--focus-system 1` opens zoomed on system 1 (use `0` for the whole page).
- `--scope` defaults to `1 2`; do **not** change it. If you pass a different
  scope the tool refuses to run against this file.

Optional step before or after: regenerate the enlarged reference images.

```bash
.venv/Scripts/python.exe tools/annotate_noteheads.py preview
```

That writes `output/annotation/annotation_reference.png` and 4×
`annotation_system_01.png` / `annotation_system_02.png` with a pixel grid,
useful as a second opinion while clicking.

## 2. Navigate and zoom

| Input | Action |
| --- | --- |
| Mouse wheel | Zoom in/out around the pointer |
| `+` / `=` | Zoom in around the view centre |
| `-` | Zoom out around the view centre |
| Arrow keys | Pan left/right/up/down |
| `0` | Fit the whole page |
| `1` | Focus system 1 |
| `2` | Focus system 2 |

Zoom and pan do **not** change stored coordinates — every click is recorded in
original-page pixels regardless of the current view. Work at roughly 8–12×
zoom so each notehead centre is unambiguous; at `u = 6 px` one pixel is about
0.33 of a staff step, and the evaluator tolerance is 3.5 px.

The window title shows the current type, the note count, and the status
(`pending_manual_annotation`, `draft`, `complete`), with a `*` when there are
unsaved edits.

## 3. Mark the centre of each notehead

- **Left click** on the visible centre of a notehead. The click point is
  rounded to the nearest 0.5 px and stored directly as `center_x`, `center_y`.
- One click per notehead. In a chord, click **every** head separately, even
  vertically stacked ones.
- The staff is assigned automatically from the click's y position (band +
  half-space lattice + staff-ID tie-break, computed from Phase 02 geometry),
  and the matching `system_id` is stored with it. You do not choose the staff.
- Clicking within 1.5 px in both x and y of an existing annotation on the
  same staff is ignored (it prints "Already annotated …; skipped.").
- Clicks outside the image are ignored.

Useful reminders while clicking:

- Annotate noteheads only — not clefs, time signatures, rests, accidentals,
  augmentation dots, stems, beams or ledger lines.
- Include heads that sit on a staff line, in a space, on a ledger line, or
  above/below the staff.
- Confirm you are on the intended staff using the overlay labels
  (`S1 staff 1 (upper)` …) and the `1` / `2` focus keys.

## 4. Classify filled vs hollow

| Key | Effect |
| --- | --- |
| `f` | New annotations are recorded as **filled** (quarter notes, eighth notes, and shorter) |
| `h` | New annotations are recorded as **hollow** (half notes and whole notes) |

The setting applies to annotations added after the key press, so switch with
`f`/`h` as you move between regions of the score. Filled annotations are drawn
with a red circle and hollow ones with a blue circle, so you can verify each
class visually.

## 5. Edit or delete an incorrect annotation

| Input | Action |
| --- | --- |
| Right click | Deletes the nearest annotation within ~1.5 staff spaces (~9 px here) |
| `u` or `Ctrl+Z` | Undo the last added annotation |

If a notehead was classified wrongly, delete it (right click) and re-add it
with the correct type selected. Any edit to a `complete` file automatically
reverts its status to `draft`, so you can never leave a stale "complete" state
behind.

## 6. Save and resume

| Input | Action |
| --- | --- |
| `s` | Save as `draft` (or keep `complete` if nothing changed) |
| `q` | Save as `draft` (if there are edits) and close |
| Window close button | Saves a `draft` automatically when there are unsaved edits |

Saving prints the file path and the filled/hollow counts. Notes are written
sorted by `system_id`, `staff_id`, `center_x`, `center_y`.

To resume later, just run the same launch command again:

```bash
.venv/Scripts/python.exe tools/annotate_noteheads.py annotate --annotator "your initials"
```

The existing file is loaded, including its notes and scope; nothing is
overwritten and you continue where you left off. Comments on existing notes
are preserved.

## 7. Mark the file complete (`c`)

Press `c` **only when all four staves (1–4) are fully annotated.** The tool
checks coverage first:

- If the set is empty, it refuses and keeps the file unchanged.
- If any scoped staff has no annotation, it refuses and prints the missing
  staff IDs, e.g. `Cannot mark complete: no annotation on scoped staff [2, 3, 4]`.
  Save a draft with `s` instead and keep working.
- When every scoped staff has at least one note, `c` writes
  `"status": "complete"` with an updated `annotated_at` timestamp.

Only a `complete`, non-empty file is evaluated. Then run:

```bash
.venv/Scripts/python.exe tools/evaluate_noteheads.py
```

which uses the default 3.5 px one-to-one, same-staff matching and writes the
metrics JSON, text report and overlay to `output/evaluation/`.

---

## Do not

- Do not copy detector output into the JSON, and do not infer coordinates from
  `output/debug/notehead_*.png` or `notehead_clean_*.png`.
- Do not edit the detector or any threshold to make numbers look better before
  the annotations are frozen.
- Do not hand-set `"status": "complete"` without annotating all four staves;
  use `c` wherever possible so the coverage guard and timestamp run.

## Fallback if the GUI cannot open

If Matplotlib has no usable desktop backend, use the `preview` images
(`annotation_system_01.png` / `annotation_system_02.png`, enlarged 4× with a
pixel grid) to read centres, and enter them manually into
`tests/ground_truth/score_systems_1_2.json` following the format in
`tests/ground_truth/README.md`. Coordinates must be original-page pixels
(the grid labels show them); keep `status` at `draft` until all four staves
are covered, then change it to `complete` in the same edit and verify with
`tools/evaluate_noteheads.py`.
