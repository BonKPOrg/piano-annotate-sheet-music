# Ground Truth — Systems 3–5 (preparation record)

Date: 2026-11-12
Status (superseded 2026-11-13): **the human annotation is complete** —
`tests/ground_truth/score_systems_3_5.json` holds 171 notes (158 filled, 13
hollow) on staff IDs 5–10. The first evaluation gave TP/FP/FN 167/25/4
(P 0.870, R 0.977, F1 0.920); after the line-mask fix 170/28/1
(P 0.859, R 0.994, F1 0.921); after ledger-aware ownership 171/27/0
(P 0.864, R 1.000, F1 0.927), and after the dot/notch artifact gate
171/25/0 (P 0.872, R 1.000, F1 0.932). Error classification: `ERROR_ANALYSIS_SYSTEMS_3_5.md`;
fix record: `PROJECT_CONTEXT.md` §5.33. The preparation steps and commands below
are kept as the historical record of how the materials were produced.

No detector behaviour, threshold, fixture, evaluation logic or systems 1–2
annotation was changed. No annotation was added without human verification.

## Why this stops at preparation

Ground truth is defined here as human-verified notehead centres. Producing it
requires a person to inspect the score and confirm each head, its centre and its
filled/hollow type. The materials below make that pass efficient and
unambiguous, but copying detector predictions into the annotation file would
destroy the independence of the evaluation, so the file remains empty and
`pending_manual_annotation`.

## Existing schema and workflow (inspected)

- Schema: version 1 JSON with `status`, `image`, `image_width`, `image_height`,
  `coordinate_system`, `scope_systems`, optional `annotator`/`annotated_at`,
  `note_count`, and `notes[]` entries of `system_id`, `staff_id`, `center_x`,
  `center_y`, `notehead_type`, optional `comment` (`tests/ground_truth/README.md`).
- Coordinates are **original-page pixels**, origin top-left, y down; staff and
  system IDs come from Phase 02 geometry.
- `tools/annotate_noteheads.py init|preview|annotate` supports `--scope` and an
  explicit `--annotations` path. The interactive tool draws only Phase 02
  geometry — it never calls the detector.
- `src/notehead_evaluation.py` / `tools/evaluate_noteheads.py` refuse to report
  metrics unless the file is `complete` and non-empty.

## Scope geometry (measured, `u = 6 px`, image 717 × 861)

| System | Staff IDs | Staff line spans (page y) |
| --- | --- | --- |
| 3 | 5, 6 | 418.5–442.5, 481.5–505.0 |
| 4 | 7, 8 | 571.5–595.5, 634.5–658.0 |
| 5 | 9, 10 | 724.5–748.5, 787.5–811.0 |

## Materials produced

### 1. Annotation template (empty, pending)

`tests/ground_truth/score_systems_3_5.json`

```json
{
  "schema_version": 1,
  "status": "pending_manual_annotation",
  "image": "samples/score.png",
  "image_width": 717,
  "image_height": 861,
  "scope_systems": [3, 4, 5],
  "annotator": null,
  "annotated_at": null,
  "note_count": 0,
  "notes": []
}
```

Verified: `load_ground_truth()` accepts it, and
`tools/evaluate_noteheads.py --annotations tests/ground_truth/score_systems_3_5.json`
prints a PENDING report and exits with status 2.

### 2. High-resolution crops with page offsets

`output/annotation/systems_3_5/` (8× nearest-neighbour, coordinate ticks):

| File | System | Staff | Page bbox |
| --- | --- | --- | --- |
| `staff_05_x0-716_y406-454.png` | 3 | 5 | (0, 406, 716, 454) |
| `staff_06_x0-716_y470-517.png` | 3 | 6 | (0, 470, 716, 517) |
| `staff_07_x0-716_y560-608.png` | 4 | 7 | (0, 560, 716, 608) |
| `staff_08_x0-716_y622-670.png` | 4 | 8 | (0, 622, 716, 670) |
| `staff_09_x0-716_y712-760.png` | 5 | 9 | (0, 712, 716, 760) |
| `staff_10_x0-716_y776-823.png` | 5 | 10 | (0, 776, 716, 823) |

`manifest.json` records each crop's bbox, scale and the conversion
`page_x = origin_x + crop_x / 8`, `page_y = origin_y + crop_y / 8`.
`annotation_reference.png` and `annotation_system_03..05.png` (4×) are the
tool-generated reference views. `HOWTO.txt` lists the exact annotate and
evaluate commands, including `--focus-system 3|4|5` (the 1/2 focus shortcuts in
the tool are hard-coded and do not cover systems 3–5).

Generator: `tools/make_annotation_crops.py` (crops + manifest + labelled
predictions only; it never writes ground truth and does not import the
evaluator).

### 3. Detector predictions, clearly separated

`output/annotation/systems_3_5/candidates/`

- `detector_candidates.json` begins with
  `"warning": "DETECTOR PREDICTIONS ONLY - NOT GROUND TRUTH"`.
- `staff_05_candidates.png` … `staff_10_candidates.png` draw predictions as
  green (filled) / blue (hollow) circles under a red banner saying they are not
  ground truth.

Counts (prediction counts, **not** metrics): 192 heads in scope — staff 5: 24,
6: 39, 7: 34, 8: 34, 9: 27, 10: 34; 178 filled, 14 hollow. None of these
coordinates were copied into the annotation file.

## Ambiguous or unreadable symbols (flagged, not annotated)

These spots were inspected at 10× and are recorded as review hints only. A
human decides whether a head exists, where its centre is, and whether it is
filled or hollow. If unreadable, it stays out of the annotation file and is
noted here.

| Location | Staff | Observation | Review crop |
| --- | --- | --- | --- |
| (205.5, 414.5) | 5 | small hollow-shaped mark at the top line with an adjacent isolated dot; could be one head or an artifact | `review_st5_205_414.png` |
| (459.5, 406.5) / (464.0, 403.0) | 5 | two hollow candidates 4.5 px apart above the staff; likely one head plus a dot, but the split cannot be assumed | `review_st5_459_406.png` |
| (137.0, 744.0) | 9 | low-confidence filled candidate merged with beam ink; centre uncertain | `review_st9_137_744.png` |
| (218.0, 727.0) | 9 | hollow candidate on a space; previously documented as a template artifact (§5.23), not confirmed as a head | `review_st9_218_727.png` |

Crops live in `output/annotation/systems_3_5/`.

## Evaluation status

**Superseded by the status note at the top** (the annotation was completed on
2026-11-13 and evaluated). The text below records the state before that pass.

**Not run.** With zero human annotations there is nothing legitimate to
evaluate, so no TP/FP/FN, precision, recall, F1 or filled/hollow split is
reported for systems 3–5 or for the combined set. This is a pending item, not a
zero result.

After a human marks the file `complete`:

```powershell
.venv\Scripts\python.exe tools\evaluate_noteheads.py --annotations tests\ground_truth\score_systems_3_5.json --name score_systems_3_5
```

- Systems 3–5 independent metrics come from that run.
- Combined systems 1–5 require one annotation document covering both scopes
  (concatenate the 116 verified systems 1–2 notes with the verified systems 3–5
  notes, `scope_systems: [1,2,3,4,5]`, same `u` and coordinate convention) and a
  separate run/name. That combined file must also be human-verified; it is not
  created here.
- The comparison baseline to report against is systems 1–2 after Fix 5:
  TP 116 / FP 3 / FN 0, P 0.975, R 1.000, F1 0.987; filled F1 0.991; hollow
  F1 0.923.

## Integrity checks performed

```
git status --short tests/ground_truth
?? tests/ground_truth/score_systems_3_5.json
```

`tests/ground_truth/score_systems_1_2.json` is unchanged (116 notes). The new
template has zero notes, so nothing in the repository can be mistaken for
systems 3–5 ground truth.

## Constraint compliance

| Constraint | Status |
| --- | --- |
| Detector behaviour unchanged | Satisfied — no detector/threshold edit |
| Systems 1–2 annotations unchanged | Satisfied — git shows only the new file |
| Frozen ground truth not overwritten/regenerated | Satisfied |
| No new false-positive fix | Satisfied |
| No new pitch-identification features | Satisfied |
| Crops preserve page-coordinate offsets | Satisfied — manifest + ticks |
| Detections not treated as ground truth | Satisfied — separate folder and labels |
| Annotations only after human verification | Satisfied — template remains empty |
| Ambiguities documented, not guessed | Satisfied — four flagged spots |
| Evaluation only with real annotations | Satisfied — none reported |

## Next step

A human annotates systems 3–5 with:

```powershell
.venv\Scripts\python.exe tools\annotate_noteheads.py annotate --annotations tests\ground_truth\score_systems_3_5.json --scope 3 4 5 --focus-system 3
```

then presses `c`, after which the evaluation commands above become valid.
