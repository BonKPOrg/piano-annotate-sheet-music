# Error Analysis — Notehead Detection, Systems 3–5

Date: 2026-11-13

Nature: read-only Phase 04 analysis. No detector, preprocessor, configuration,
threshold, test or ground-truth file was changed. This document reports and
classifies the existing errors; it does not implement a fix.

Scope: systems 3–5 of `samples/score.png`, evaluated against the completed
manual annotation `tests/ground_truth/score_systems_3_5.json` at the project
matching tolerance of 3.5 px (one-to-one, same staff).

---

## 1. Result summary

The current detector finds 167 of 171 annotated heads. All four misses are
concentrated in two mechanisms: three heads erased by one line-mask component
on staff 9, and one head assigned to the wrong staff at the staff 5/6 boundary.
Twenty-two of the 25 false positives sit on beam or stem ink, not on oval
heads; two are small dot/edge artifacts beside real heads; one is the other
side of the staff-ownership case.

### Overall metrics

| Metric | Value |
| --- | --- |
| Ground truth | 171 (158 filled, 13 hollow) |
| Predictions | 192 (178 filled, 14 hollow) |
| Detection TP / FP / FN | 167 / 25 / 4 |
| Detection precision / recall / F1 | 0.870 / 0.977 / 0.920 |
| Classification TP / FP / FN | 167 / 25 / 4 |
| Filled TP / FP / FN, F1 | 156 / 22 / 2, 0.929 |
| Hollow TP / FP / FN, F1 | 11 / 3 / 2, 0.815 |
| Type errors (filled↔hollow) | 0 |
| Mean matched centre distance | 1.078 px (max 2.55 px) |
| Signed match bias (mean dx, dy) | +0.18 px, +0.775 px |

The signed bias is not treated as a cause: the median is +1.0 px in y, it is
well inside the 3.5 px tolerance, and systems 1–2 show the same direction and a
slightly larger mean (+0.892 px). No centre-bias experiment is recommended.

### Per system

| System | GT | Pred | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 56 | 63 | 55 | 8 | 1 | 0.873 | 0.982 |
| 4 | 56 | 68 | 56 | 12 | 0 | 0.824 | 1.000 |
| 5 | 59 | 61 | 56 | 5 | 3 | 0.918 | 0.949 |

### Per staff

| Staff | GT | Pred | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 22 | 24 | 22 | 2 | 0 | 0.917 | 1.000 |
| 6 | 34 | 39 | 33 | 6 | 1 | 0.846 | 0.971 |
| 7 | 26 | 34 | 26 | 8 | 0 | 0.765 | 1.000 |
| 8 | 30 | 34 | 30 | 4 | 0 | 0.882 | 1.000 |
| 9 | 27 | 27 | 24 | 3 | 3 | 0.889 | 0.889 |
| 10 | 32 | 34 | 32 | 2 | 0 | 0.941 | 1.000 |

Staff 7 has the lowest precision (beam false positives). Staff 6 and staff 9
are the only staves with both a precision and a recall loss; staff 9 has the
larger recall loss (3 FN).

### Error taxonomy

| Category | FP | FN | Error records | Notes |
| --- | ---: | ---: | ---: | --- |
| Beam / stem fragment | 22 | 0 | 22 | Detection window sits on beam or stem ink, not an oval head. |
| Dot / articulation artifact | 2 | 0 | 2 | Small dot-like ink beside a real head. |
| Staff-ownership boundary | 1 | 1 | 2 | One physical head counted as FP and FN because it was assigned to the wrong staff. |
| Staff-line mask segmentation | 0 | 3 | 3 | Head ink erased/split by a line-mask component; no valid surviving proposal. |
| Ambiguous / possible GT omission | 0 | 0 | 0 | None in systems 3–5; one in systems 1–2. |
| **Total** | **25** | **4** | **29** | Filled errors 24, hollow errors 5. |

---

## 2. Reproduction and evidence

The analysis was produced by the read-only tool added for this phase:

```text
python tools/analyze_notehead_errors.py \
  --annotations tests/ground_truth/score_systems_3_5.json \
  --name systems_3_5
```

The comparison run for systems 1–2 used the same tool and the same pipeline:

```text
python tools/analyze_notehead_errors.py \
  --annotations tests/ground_truth/score_systems_1_2.json \
  --name systems_1_2
```

The tool runs the production order (`preprocess_image` → `detect_staff_geometry`
→ `detect_clefs` → `detect_noteheads_debug`), matches with the existing
evaluation code, and writes only to `output/evaluation/errors_<name>/`. It does
not write ground truth, alter detector state, or overwrite the frozen metric
files.

Ground-truth integrity for this analysis:

| File | SHA-256 |
| --- | --- |
| `tests/ground_truth/score_systems_1_2.json` | `08572566392215BE8215AB504F06F71E715BF02D55FCA387F4F2B5E6ED14F59A` |
| `tests/ground_truth/score_systems_3_5.json` | `5C966BAB1AED97EF85D8CFDC38A53CD2285C42252E19F9693A7D84F096561790` |

Per-error records, including component shapes, nearby proposals and rejected
candidates, are in `output/evaluation/errors_systems_3_5/errors.json`. The
metric summary above is the existing
`output/evaluation/score_systems_3_5_metrics.json`; the analysis tool uses the
same evaluator and does not replace that file.

---

## 3. False-positive inventory (25)

`GT type` is `—` when no annotated head exists at that location; the nearest
annotated head is listed only as context, not as a match. Every ID maps to a
crop at `output/evaluation/errors_systems_3_5/crops/<ID>.png`.

| ID | Sys / staff | Page (x, y) | Pred → GT | Conf / source | Ink component (px; u; fill; aspect) | Nearest annotated head | Visual evidence | Category |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP-01 | S3 / 5 | 263.5, 462.5 | hollow → hollow | 0.526 / fused | 9×7; 1.50×1.17u; 0.683; 1.29 | hollow at 263.5,462.5 (same note as FN-01) | Hollow head on the staff-6 ledger line at y=463.5, in the gap below staff 5; detector ownership picked staff 5. | Ownership |
| FP-02 | S3 / 5 | 464.0, 403.0 | hollow → — | 0.563 / template | 8×7; 1.33×1.17u; 0.625; 1.14 | hollow at 459.5,406.0, d=5.4 | Small dot/edge ink just right and above a real hollow head; crop shows the head outside the blue box. | Dot |
| FP-03 | S3 / 6 | 331.5, 472.5 | filled → — | 0.638 / template | 48×13; 8.00×2.17u; 0.264; 3.69 | filled at 340.0,496.0, d=25.0 | Window lies on a thick slanted beam above staff 6 (one shared 48×13 component, bbox x=328–375, y=463–475); real heads are below. | Beam |
| FP-04 | S3 / 6 | 338.5, 471.5 | filled → — | 0.573 / template | 48×13; 8.00×2.17u; 0.264; 3.69 | filled at 355.5,486.5, d=22.7 | Same beam component as FP-03, next head position along it. | Beam |
| FP-05 | S3 / 6 | 347.5, 469.5 | filled → — | 0.638 / template | 48×13; 8.00×2.17u; 0.264; 3.69 | filled at 355.5,486.5, d=18.8 | Same 48×13 beam component. | Beam |
| FP-06 | S3 / 6 | 354.5, 468.5 | filled → — | 0.573 / template | 48×13; 8.00×2.17u; 0.264; 3.69 | filled at 355.5,486.5, d=18.0 | Same 48×13 beam component. | Beam |
| FP-07 | S3 / 6 | 363.5, 466.5 | filled → — | 0.664 / template | 48×13; 8.00×2.17u; 0.264; 3.69 | filled at 371.0,481.0, d=16.3 | Same 48×13 beam component, lower end. | Beam |
| FP-08 | S3 / 6 | 370.5, 465.5 | filled → — | 0.573 / template | 48×13; 8.00×2.17u; 0.264; 3.69 | filled at 371.0,481.0, d=15.5 | Same 48×13 beam component, lower end. | Beam |
| FP-09 | S4 / 7 | 509.5, 606.0 | filled → — | 0.529 / fused | 8×10; 1.33×1.67u; 0.750; 0.80 | filled at 508.5,589.0, d=17.0 | Window on a dense beam/stem joint below a real head; oval head lies outside the box. | Beam |
| FP-10 | S4 / 7 | 509.5, 601.5 | filled → — | 0.599 / fused | 8×10; 1.33×1.67u; 0.750; 0.80 | filled at 508.5,589.0, d=12.5 | Same 8×10 beam/stem component as FP-09, second window. | Beam |
| FP-11 | S4 / 7 | 519.5, 603.5 | filled → — | 0.550 / fused | 8×10; 1.33×1.67u; 0.750; 0.80 | filled at 518.5,585.5, d=18.0 | Window on beam mass below a real head. | Beam |
| FP-12 | S4 / 7 | 521.0, 598.0 | filled → — | 0.635 / template | 8×10; 1.33×1.67u; 0.750; 0.80 | filled at 518.5,585.5, d=12.8 | Same 8×10 component as FP-11, second window. | Beam |
| FP-13 | S4 / 7 | 528.0, 601.0 | filled → — | 0.674 / template | 8×10; 1.33×1.67u; 0.725; 0.80 | filled at 518.5,585.5, d=18.2 | Window on double-beam ink below the heads. | Beam |
| FP-14 | S4 / 7 | 530.5, 596.5 | filled → — | 0.547 / template | 8×10; 1.33×1.67u; 0.725; 0.80 | filled at 518.5,585.5, d=16.3 | Same 8×10 component as FP-13, second window. | Beam |
| FP-15 | S4 / 7 | 644.0, 597.0 | filled → — | 0.563 / fused | 9×5; 1.50×0.83u; 0.911; 1.80 | filled at 643.0,577.0, d=20.0 | Short horizontal beam bar between stems, well below the real head. | Beam |
| FP-16 | S4 / 7 | 653.5, 596.5 | filled → — | 0.551 / fused | 8×4; 1.33×0.67u; 0.875; 2.00 | filled at 662.5,577.0, d=21.5 | Short beam bar at the right end of the same beamed group. | Beam |
| FP-17 | S4 / 8 | 206.0, 625.5 | filled → — | 0.554 / fused | 44×13; 7.33×2.17u; 0.264; 3.39 | filled at 224.0,640.0, d=23.1 | Window on a thick slanted beam above staff 8 (one shared 44×13 component, bbox x=199–242, y=616–628); heads are below. | Beam |
| FP-18 | S4 / 8 | 217.0, 623.0 | filled → — | 0.632 / template | 44×13; 7.33×2.17u; 0.264; 3.39 | filled at 224.0,640.0, d=18.4 | Same 44×13 beam component. | Beam |
| FP-19 | S4 / 8 | 222.0, 622.0 | filled → — | 0.659 / template | 44×13; 7.33×2.17u; 0.264; 3.39 | filled at 224.0,640.0, d=18.1 | Same 44×13 beam component. | Beam |
| FP-20 | S4 / 8 | 235.0, 619.5 | filled → — | 0.554 / fused | 44×13; 7.33×2.17u; 0.264; 3.39 | filled at 238.5,634.0, d=14.9 | Same 44×13 beam component, lower end. | Beam |
| FP-21 | S5 / 9 | 159.0, 755.0 | filled → — | 0.599 / template | 8×8; 1.33×1.33u; 0.844; 1.00 | filled at 174.5,742.0, d=20.2 | 8×8 block of a double beam between two down-stems; the white gap between beam bars makes it resemble a hollow. Wider context confirms beam. | Beam |
| FP-22 | S5 / 9 | 218.0, 727.0 | hollow → — | 0.563 / template | 8×7; 1.33×1.17u; 0.679; 1.14 | filled at 213.5,730.5, d=5.7 | Small dot/edge ink at the right of a real filled head; crop shows the head outside the blue box. | Dot |
| FP-23 | S5 / 9 | 231.0, 744.0 | filled → — | 0.592 / fused | 7×5; 1.17×0.83u; 0.943; 1.40 | filled at 238.5,727.0, d=18.6 | Dense beam bar at a stem crossing in the lower staff space; wider crop confirms beam, not head. | Beam |
| FP-24 | S5 / 10 | 214.0, 815.0 | filled → — | 0.605 / template | 13×9; 2.17×1.50u; 0.342; 1.44 | filled at 213.5,799.0, d=16.0 | Beam stub between stems; the real filled head is above the box. | Beam |
| FP-25 | S5 / 10 | 289.0, 784.0 | filled → — | 0.510 / fused | 16×9; 2.67×1.50u; 0.361; 1.78 | filled at 294.0,798.5, d=15.3 | Slanted beam segment between stems; the real head is below the box. | Beam |

Component sizes above are measured on the restored staff band, matching the
detector's own component measurement. `u` is the staff space (6 px on this
page). Fill is component area divided by component bbox area.

---

## 4. False-negative inventory (4)

A false negative has no accepted prediction, so detector confidence/source is
not defined for it; the outcome column records the proposal source and score
where a proposal existed.

| ID | Sys / staff | Page (x, y) | GT type | Prediction / outcome | Surviving component | Mask / proposal evidence | Visual evidence | Category |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FN-01 | S3 / 6 | 263.5, 462.5 | hollow | Predicted hollow at the same coordinates but owned by staff 5, so it is FP-01. | 8×7; 1.33×1.17u; 0.589; 1.14 | Both staff 5 and staff 6 proposals exist; ownership resolves to staff 5 (see §5.3). | Hollow head on the staff-6 ledger line in the inter-staff gap. | Ownership |
| FN-02 | S5 / 9 | 263.0, 734.0 | filled | No accepted prediction. Filled template proposal 0.582 at 263.0,732.0; rejected as `beam_fragment` by the flat-bar branch. | 8×3; 1.33×0.50u; 0.875; 2.67 | Window ink 63 → 21 px; 55 line-mask pixels in the window (42 px net ink loss); only the upper 3 rows survive as a flat bar. | Crop shows the filled head cut at the staff line; its lower half is gone. | Line mask |
| FN-03 | S5 / 9 | 349.5, 733.5 | hollow | No accepted prediction. Only a filled template proposal 0.425 at 348.0,732.0; rejected by `fill` (window fill 0.314 < 0.45). No hollow proposal survives. | 6×3; 1.00×0.50u; 0.611; 2.00 | Window ink 54 → 15 px; 55 line-mask pixels in the window (39 px net ink loss); the ring is broken, so no hollow candidate can form. | Crop shows a hollow head and its dot; the head is cut at the staff line and its interior is no longer closed. | Line mask |
| FN-04 | S5 / 9 | 520.0, 733.5 | filled | No accepted prediction. Filled template proposal 0.582 at 520.0,732.0; rejected as `beam_fragment` by the flat-bar branch. | 8×3; 1.33×0.50u; 0.833; 2.67 | Window ink 63 → 20 px; 55 line-mask pixels in the window (43 px net ink loss); only a flat upper bar survives. | Crop shows the filled head cut at the staff line. | Line mask |

The rejection label recorded for FN-02 and FN-04 is `beam_fragment`; the branch
that fires is the flat-bar test (`w >= 1.2u`, `h <= 0.6u`, `aspect >= 1.8`,
`src/notehead_detector.py:1562-1568`). The shared label does not mean the
beam-fragment branch (`src/notehead_detector.py:1533-1541`) fired.

---

## 5. Root-cause analysis

### 5.1 Beam and stem fragments — 22 FP (confirmed)

This is the dominant error class: 88% of all false positives. The detector's
shape gates reason about the *connected component* under the candidate window,
while the candidate window itself is head-sized. In every one of these 22
cases the window is 1.17–2.17u wide and 0.67–1.17u high, but the component is
either a long beam or a dense stem/beam joint.

| Group | IDs | Count | Component | Window | Why the existing gates do not fire |
| --- | --- | ---: | --- | --- | --- |
| Long thick beam, staff 6 | FP-03…FP-08 | 6 | 48×13 px = 8.00×2.17u, fill 0.264, aspect 3.69; one component, bbox x=328–375, y=463–475 | 1.33×1.00u | `beam_bar` needs h ≤ 1.25u (2.17 fails); `beam_fragment` needs h ≤ 1.2u (2.17 fails); template beam gate needs aspect > 4.0 (3.69 fails by 0.31). |
| Long thick beam, staff 8 | FP-17…FP-20 | 4 | 44×13 px = 7.33×2.17u, fill 0.264, aspect 3.39; one component, bbox x=199–242, y=616–628 | 2.17×1.00u | Same: h > 1.25u and > 1.2u; aspect 3.39 < 4.0. |
| Compact beam/stem joints, staff 7 | FP-09…FP-14 | 6 | Three 8×10 px components = 1.33×1.67u, fill 0.725–0.750, aspect 0.80 | 1.17–1.33×0.67–1.00u | `beam_bar` needs h ≤ 1.25u; `flat_bar` needs h ≤ 0.6u; `beam_fragment` needs aspect ≥ 2.2; narrow-column needs w ≤ 0.65u. All fail. |
| Short beam bars, staff 7 | FP-15, FP-16 | 2 | 9×5 and 8×4 px = 1.50×0.83u and 1.33×0.67u, fill 0.911 / 0.875, aspect 1.80 / 2.00 | 1.50×0.83u and 1.33×0.67u | `beam_bar` needs w ≥ 1.55u; `flat_bar` needs h ≤ 0.6u; `beam_fragment` needs w ≥ 2.0u. Each falls just outside one gate. |
| Double-beam block, staff 9 | FP-21 | 1 | 8×8 px = 1.33×1.33u, fill 0.844, aspect 1.00 | 1.17×0.83u | No beam gate applies: height > 1.25u and > 0.6u, width < 1.55u and < 2.0u, aspect < 2.2. |
| Dense beam bar, staff 9 | FP-23 | 1 | 7×5 px = 1.17×0.83u, fill 0.943, aspect 1.40 | 1.17×0.83u | `beam_bar` needs w ≥ 1.55u; `flat_bar` needs h ≤ 0.6u; `beam_fragment` needs w ≥ 2.0u. |
| Beam stubs, staff 10 | FP-24, FP-25 | 2 | 13×9 and 16×9 px = 2.17×1.50u and 2.67×1.50u, fill 0.342 / 0.361, aspect 1.44 / 1.78 | 1.17×0.83u and 2.17×1.17u | Height is above both `beam_bar` (1.25u) and `beam_fragment` (1.2u); `flat_bar` also needs h ≤ 0.6u. |

Two consequences follow from the measurements:

1. These are not threshold-noise detections. Visually each box sits on beam
   or stem ink; the real heads are 12–25 px away. The crops and the wider
   context images confirm this for every group.
2. Local shape alone cannot separate the compact cases. FP-23 is a 7×5
   component with fill 0.943, while the systems 1–2 beam stubs are 7×5 with
   fill 0.829; FP-21 is an 8×8 block whose white gap resembles a hollow.
   A fix needs beam/stem context (shared stem, neighbour head spacing,
   component-to-window ratio, staff position), not another isolated aspect or
   density threshold.

### 5.2 Staff-line mask overpaint — 3 FN (confirmed)

All three misses are on staff 9 of system 5. The line mask is built per staff
band in `build_line_mask` (`src/notehead_preprocessor.py:173-273`). After a
horizontal opening, every connected component that satisfies the width and
thickness limits is painted as a **filled bounding box**:

```python
if w < min_width or h > max_thickness:
    continue
mask[y:y + h, x:x + w] = 255
```

(`src/notehead_preprocessor.py:209-214`)

On staff 9 (band origin x=33, y=700; staff space 6 px), the opening produced
a component at page y=734–737, x=33–683: **width 651, height 4, area 730**.
It passes `w >= 1.2u` (7 px) and `h <= 1.2u` (7 px). Its bbox therefore paints
rows 734–737 across the full band width. The original row ink coverage at
those rows is:

| Page row | Original coverage | In line mask? |
| --- | ---: | --- |
| 734 | 0.190 | yes |
| 735 | 0.184 | yes |
| 736 | 1.000 (staff line) | yes |
| 737 | 0.154 | yes |

Rows 734, 735 and 737 are mostly blank/head ink, but they are inside the
component bbox, so the mask erases them along with the staff line. The mask
does not distinguish “pixels belonging to the long stroke” from “pixels merely
inside the stroke's bbox.” This is a mask-geometry bug, not a detector
threshold issue.

The resulting ink loss and the detector's response:

| FN | GT type | Window ink original → restored | Line-mask pixels | Surviving component | Outcome |
| --- | --- | ---: | ---: | --- | --- |
| FN-02 | filled | 63 → 21 | 55 (42 px net ink loss) | 8×3 = 1.33×0.50u, fill 0.875, aspect 2.67 | Candidate 0.582 rejected by flat-bar branch. |
| FN-03 | hollow | 54 → 15 | 55 (39 px net ink loss) | 6×3 = 1.00×0.50u, fill 0.611, aspect 2.00 | Only filled candidate 0.425; window fill 0.314 < 0.45, rejected by `fill`. No hollow proposal. |
| FN-04 | filled | 63 → 20 | 55 (43 px net ink loss) | 8×3 = 1.33×0.50u, fill 0.833, aspect 2.67 | Candidate 0.582 rejected by flat-bar branch. |

The interaction matters for fix design: relaxing the flat-bar gate to accept
the surviving 8×3 bars would admit beam bars elsewhere. The mask must be fixed
first; the flat-bar gate is behaving as intended on the shape it receives.

### 5.3 Staff-ownership tie-break — 1 FP + 1 FN (confirmed)

One physical hollow head at (263.5, 462.5) is annotated to staff 6 but assigned
to staff 5. The ownership code (`associate_candidates`,
`src/notehead_detector.py:1727-1791`) uses:

- band gate: vertical body distance ≤ `notehead_max_band_distance_u = 4.0u`
  (24 px here);
- lattice gate: `notehead_lattice_tolerance_u = 0.30u` (1.8 px);
- tie tolerance: `notehead_owner_tie_u = 0.20u` (1.2 px);
- final key: `(lattice_error, staff_id)`.

For y=462.5:

| Staff | Relevant edge | Body distance | Lattice error | In tie set? |
| --- | --- | ---: | ---: | --- |
| 5 | bottom = 442.5 | 20.0 px | 1.0 | yes (20.0 ≤ 19.0 + 1.2) |
| 6 | top = 481.5 | 19.0 px | 1.0 | yes (nearest) |

Both lattice errors are equal, so the lower staff id wins and the head becomes
staff 5. Ground truth is staff 6: the head sits on staff 6's ledger line at
y=463.5, x=258–271. The detector had both staff 5 and staff 6 proposals; this
is a tie-break decision, not a detection miss.

The error is represented twice: `FP-01` (prediction owned by staff 5) and
`FN-01` (annotation owned by staff 6). Fixing it adds one TP and removes both
records.

### 5.4 Dot / articulation artifacts — 2 FP (confirmed shape, uncertain role)

Both are template-only hollow detections on tiny ink beside a real head:

| ID | Window | Component | Template score | Fill | Offset from real head |
| --- | --- | --- | ---: | ---: | --- |
| FP-02 | 1.17×0.83u | 8×7, fill 0.625 | 0.399 | 0.343 | 5.4 px right/above a hollow head at 459.5,406.0 |
| FP-22 | 1.17×0.83u | 8×7, fill 0.679 | 0.382 | 0.400 | 5.7 px right/above a filled head at 213.5,730.5 |

The current dot gate only rejects `width_u < 0.45` and `height_u < 0.45`
(`src/notehead_detector.py:1472-1474`). These windows are 1.17×0.83u because
they include a few pixels of the adjacent head/edge, so the gate does not fire.
The crops show the real head outside the blue box and a small dot-like mark
inside it. Whether the mark is an augmentation dot, a staccato dot or an
engraving artifact cannot be determined from this page; for notehead detection
it is simply non-head ink.

### 5.5 What is *not* a cause

- No filled↔hollow type errors. The classifier agrees on every matched pair.
- No systematic centre drift beyond tolerance. The mean +0.775 px y bias is
  smaller than the systems 1–2 bias and far inside 3.5 px.
- No evidence that predictions were used as annotations. The GT files are
  manual, hashed above, and untouched.

---

## 6. Visual reports

All IDs below are unique and match `errors.json`. Crops are 18 px context at
14× nearest-neighbour, with page coordinates in the caption.

| Artefact | Contents | IDs |
| --- | --- | --- |
| `output/evaluation/errors_systems_3_5/false_positives_overlay.png` | Full-page overlay, numbered boxes and side-panel coordinates | FP-01…FP-25 |
| `output/evaluation/errors_systems_3_5/false_negatives_overlay.png` | Full-page overlay of misses | FN-01…FN-04 |
| `output/evaluation/errors_systems_3_5/filled_errors_overlay.png` | Filled-only error overlay | FP-03…FP-21, FP-23…FP-25, FN-02, FN-04 (24) |
| `output/evaluation/errors_systems_3_5/hollow_errors_overlay.png` | Hollow-only error overlay | FP-01, FP-02, FP-22, FN-01, FN-03 (5) |
| `output/evaluation/errors_systems_3_5/false_positives_montage.png` | All FP crops | FP-01…FP-25 |
| `output/evaluation/errors_systems_3_5/false_negatives_montage.png` | All FN crops | FN-01…FN-04 |
| `output/evaluation/errors_systems_3_5/filled_errors_montage.png` | Filled-error crops | same filled set as above |
| `output/evaluation/errors_systems_3_5/hollow_errors_montage.png` | Hollow-error crops | same hollow set as above |
| `output/evaluation/errors_systems_3_5/crops/` | One crop per ID | `FP-01.png` … `FP-25.png`, `FN-01.png` … `FN-04.png` |
| `output/evaluation/errors_systems_3_5/context/` | Supplementary wider crops used to disambiguate beam/dot/ownership cases | FP-02, FP-21, FP-22, FP-23, the staff-6/7/8 beam groups, and the staff-9 error row |

The systems 1–2 comparison artefacts are in
`output/evaluation/errors_systems_1_2/` (3 FPs, 0 FNs; no FN montage is
produced when the FN set is empty).

---

## 7. Comparison with systems 1–2 (Fix 5)

The comparison uses the same page, pipeline and 3.5 px evaluator; only the
annotated scope differs. The systems 1–2 baseline is the frozen Fix 5 file
`output/evaluation/score_systems_1_2_metrics.json`. It is descriptive, not a
controlled experiment: the music and beaming density differ.

| Metric | Systems 1–2 | Systems 3–5 | Change |
| --- | ---: | ---: | ---: |
| GT notes (filled / hollow) | 116 (110 / 6) | 171 (158 / 13) | — |
| Predictions (filled / hollow) | 119 (112 / 7) | 192 (178 / 14) | — |
| TP / FP / FN | 116 / 3 / 0 | 167 / 25 / 4 | +51 / +22 / +4 |
| Precision | 0.975 | 0.870 | −0.105 |
| Recall | 1.000 | 0.977 | −0.023 |
| F1 | 0.987 | 0.920 | −0.067 |
| Filled P / R / F1 | 0.982 / 1.000 / 0.991 | 0.876 / 0.987 / 0.929 | — |
| Hollow P / R / F1 | 0.857 / 1.000 / 0.923 | 0.786 / 0.846 / 0.815 | — |
| Type errors | 0 | 0 | 0 |
| Mean matched distance | 1.222 px | 1.078 px | −0.144 px |
| Max matched distance | 2.693 px | 2.550 px | −0.143 px |

### Error composition

| Category | Systems 1–2 | Systems 3–5 |
| --- | ---: | ---: |
| Beam / stem FP | 2 (67%) | 22 (88%) |
| Dot FP | 0 | 2 (8%) |
| Ownership FP + FN | 0 | 1 + 1 |
| Line-mask FN | 0 | 3 |
| Ambiguous / possible GT omission | 1 (33%) | 0 |
| Total error records | 3 | 29 (25 FP + 4 FN) |

The three systems 1–2 errors were:

- `(199.0, 122.0)` staff 1, filled, 7×5 component, fill 0.829 — fused beam stub.
- `(380.0, 122.0)` staff 1, filled, 7×5 component, fill 0.829 — same class.
- `(131.0, 316.0)` staff 4, hollow, 7×7 component, fill 0.714 — ambiguous hollow,
  likely an unannotated head; not classified as beam.

### Interpretation

1. **Beam false positives scale with beaming density.** Systems 1–2 contributed
   only two beam stubs; systems 3–5 contribute 22, with the worst staff (7)
   at precision 0.765. The fixed gates are not creating misses on systems 1–2,
   but they are incomplete on the denser systems 3–5 beaming.
2. **Recall loss is localized, not diffuse.** Three of four FNs come from a
   single 4-row line-mask component on one staff; one comes from one ownership
   tie. There is no evidence of broad under-detection.
3. **Localization quality is stable or better.** Mean and max matched distances
   improved slightly versus systems 1–2, and type errors remain zero. The
   regression is precision/recall from extra and erased ink, not a drift in
   where accepted heads are placed.
4. **The systems 1–2 “ambiguous hollow” has no counterpart here.** FP-21 and
   FP-23 were specifically re-checked in wider context and are beam segments,
   not unannotated heads.

---

## 8. Confirmed causes versus hypotheses

### Confirmed by pixels, code and gate arithmetic

| Finding | Evidence | Status |
| --- | --- | --- |
| 22 FPs are beam/stem ink | Crops show every box on a beam or stem; component sizes are 1.17–8.0u wide and 0.67–2.17u high; real heads are 12–25 px away. | Confirmed |
| The 22 escape because gates test the component while the window is head-sized | Component/window ratios and the exact gate values in §5.1. | Confirmed |
| 3 FNs are caused by line-mask bbox overpaint on staff 9 | Opening component y=734–737, w=651, h=4, area=730; rows 734–737 fully masked; restored ink 21/15/20 px from 63/54/63; surviving 3-row bars. | Confirmed |
| FN-02/FN-04 are then rejected by the flat-bar branch | 1.33×0.50u, aspect 2.67 ≥ 1.8, h 0.50u ≤ 0.6u, w 1.33u ≥ 1.2u. | Confirmed |
| FN-01/FP-01 are one ownership tie | Distances 20 vs 19 px, tie tolerance 1.2 px, equal lattice 1.0, lower staff id wins; GT staff 6, ledger at y=463.5. | Confirmed |
| FP-02/FP-22 are dot/edge ink, not heads | Template-only hollow scores 0.399/0.382, tiny windows, crops show the head outside the box. | Shape confirmed; musical role unresolved |

### Hypotheses (not validated in this phase)

| Hypothesis | Why it is plausible | What could invalidate it |
| --- | --- | --- |
| Painting only the opened component pixels, not the bbox, restores FN-02/03/04 | Rows 734/735/737 have low coverage and short runs; a run-length-gated fill would preserve head ink while removing the staff line. | Restored ink may create new beam FPs in the same dense passage. |
| A contextual beam guard can remove most of the 22 FPs | The false windows are adjacent to real heads and sit on components much wider/taller than the window; neighbour spacing and stem/beam membership carry information local shape lacks. | Real beamed heads share the same context; the guard could trade FPs for FNs. |
| Ledger evidence can resolve the staff 5/6 boundary | The GT note sits on a staff-6 ledger line at y=463.5, x=258–271; ledger ownership is available in `StaffGeometry.ledger_lines`. | A genuine staff-5 note near a staff-6 ledger could be flipped. |
| A dot guard using ink area/elongation can remove FP-02/FP-22 | Both are tiny, elongated, template-only, and 5.4–5.7 px from a real head. | Small real heads at larger staff spaces, or legitimate noteheads near dots, could be rejected. |
| The arithmetic ceilings in §9 are achievable | They follow from the exact error labels. | Any fix can introduce new errors; the ceilings are upper bounds, not forecasts. |

Nothing in the “hypotheses” rows has been implemented or measured.

---

## 9. Ranked next experiments

### Arithmetic ceilings

These assume each fix removes exactly its target errors and introduces no new
ones. They are upper bounds for planning, not predictions.

| Scenario | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 167 | 25 | 4 | 0.870 | 0.977 | 0.920 |
| + line-mask fix | 170 | 25 | 1 | 0.872 | 0.994 | 0.929 |
| + ownership fix | 168 | 24 | 3 | 0.875 | 0.982 | 0.926 |
| + beam fix | 167 | 3 | 4 | 0.982 | 0.977 | 0.979 |
| + dot fix | 167 | 23 | 4 | 0.879 | 0.977 | 0.925 |
| + line-mask + ownership | 171 | 24 | 0 | 0.877 | 1.000 | 0.934 |
| + all four | 171 | 0 | 0 | 1.000 | 1.000 | 1.000 |

### Impact ranking

| Rank | Experiment | Direct effect | F1 ceiling gain | Regression risk |
| ---: | --- | --- | ---: | --- |
| 1 | Contextual beam/stem guard | Remove up to 22 FP | +0.059 | High — the same context belongs to real beamed heads; local shape overlaps (FP-23 vs 1–2 beam stub). |
| 2 | Line-mask component-pixel fix | Recover 3 FN | +0.009 | Medium — restores ink in a dense passage and may create new beam FPs. |
| 3 | Ledger-aware ownership tie-break | Fix 1 FP + 1 FN (one physical note) | +0.006 | Low–medium — only gap notes are affected, but staff 5 notes near a staff 6 ledger could flip. |
| 4 | Dot/edge guard | Remove 2 FP | +0.005 | Low — must preserve small real heads, especially at larger `u`. |
| 5 | Centre-bias adjustment | None | 0 | Not recommended; bias is within tolerance and matches systems 1–2. |

### Recommended sequence (risk-adjusted)

1. **Line-mask component-pixel fill.** This is a confirmed defect with a
   measured mechanism, and it is the only change that restores recall. Test it
   on all staves, not only staff 9, because the same 4-row merge could recur in
   any dense passage. Do not relax the flat-bar gate as a shortcut; its
   rejection of the surviving bars is correct.
2. **Ledger-aware ownership.** Small, auditable change: add the ledger line as
   evidence when the candidate is within the tie set, then re-check every
   inter-staff candidate across the page. Success criterion: FN-01/FP-01 fixed,
   no other staff assignment changes.
3. **Dot/edge guard.** Gate on ink area, elongation and proximity to an
   accepted head; validate against both GT sets and synthetic small heads at
   `u=12` before enabling. Success criterion: FP-02/FP-22 removed, zero new FN.
4. **Contextual beam guard.** Largest ceiling but highest risk. Evaluate
   offline on the saved debug proposals first, using features such as:
   component-to-window width ratio, distance to the nearest accepted head,
   shared stem/beam component, neighbour head spacing, and staff-relative
   position. Only promote it to the detector if it removes beam FPs with zero
   new FN on systems 1–2 and 3–5 and no page-wide regression on unannotated
   staves.

If the objective is precision only, move item 4 to the front; if the objective
is balanced F1/recall, the order above is preferable.

---

## 10. Verification

### Test suite

```text
python -m pytest --disable-warnings
280 passed, 1 xfailed, 8 warnings in 7.21s
```

281 tests collected. The xfail is the documented strict same-`x` 0.5u
chord-second case. No test was added, removed, skipped or weakened.

### Immutability checks

| Check | Result |
| --- | --- |
| `git diff --stat -- src` | empty |
| `git diff --stat -- src/config.py src/notehead_detector.py src/notehead_preprocessor.py` | empty |
| Detector / preprocessor / config edits by this analysis | none |
| `tests/**/*.py` edits | none |
| Ground-truth edits | none; both SHA-256 hashes match §2 |
| Existing evaluation outputs overwritten | none; the analysis wrote only new `errors_systems_3_5/` and `errors_systems_1_2/` directories |
| Predictions used as ground truth | no |

Pre-existing working-tree changes not made by this analysis remain:
`PROJECT_CONTEXT.md`, `tests/ground_truth/README.md`, `to-do.md`,
`tools/evaluate_noteheads.py`; plus untracked `ground-truth-systems-3-5.md`,
`tests/ground_truth/score_systems_3_5.json`, `tools/make_annotation_crops.py`.
The analysis added `tools/analyze_notehead_errors.py`, the two error-analysis
output directories, and this report.

---

## 11. Limitations

- One page and one annotated scope (systems 3–5). The 25 FP / 4 FN sample is
  small; category percentages are descriptive, not population estimates.
- Ground truth is manual and treated as correct. Nearest-head distances in the
  FP table are context only; no prediction was promoted to ground truth.
- Component measurements use the restored band, matching the detector's own
  `_component_shape` basis. They describe the ink the gate sees, not the
  original antialiased glyph.
- The exact musical role of FP-02/FP-22 (augmentation vs articulation) is not
  determined; this does not affect their status as non-head false positives.
- The arithmetic ceilings ignore regressions and are not forecasts.
- Visual judgements use nearest-neighbour crops at 14×; single-pixel
  antialiasing differences can affect apparent shape at this scale.

---

## 12. Cross-reference index

- **False positives:** FP-01…FP-25. Beam/stem: FP-03…FP-21, FP-23…FP-25
  (22). Dots: FP-02, FP-22 (2). Ownership: FP-01 (1).
- **False negatives:** FN-01…FN-04. Ownership: FN-01. Line mask: FN-02,
  FN-03, FN-04.
- **Filled error set (24):** FP-03…FP-21, FP-23…FP-25, FN-02, FN-04.
- **Hollow error set (5):** FP-01, FP-02, FP-22, FN-01, FN-03.
- **By system:** S3 = FP-01…FP-08, FN-01; S4 = FP-09…FP-20; S5 = FP-21…FP-25,
  FN-02…FN-04.
- **By staff:** staff 5 = FP-01, FP-02; staff 6 = FP-03…FP-08, FN-01;
  staff 7 = FP-09…FP-16; staff 8 = FP-17…FP-20; staff 9 = FP-21…FP-23,
  FN-02…FN-04; staff 10 = FP-24, FP-25.
