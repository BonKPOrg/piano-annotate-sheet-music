# PROJECT_CONTEXT.md

> **Purpose:** Primary handoff document for new AI coding sessions.
> **Last verified:** 2026-11-14, against the actual source files, a live pytest run (676 collected: 675 passed, 1 xfailed known limitation), and a fresh dependency-only virtual environment.
> **Read this file first, then `to-do.md`, then the source code.**

## Quick Facts

| Item | Verified value |
| --- | --- |
| Project name | `piano-note-detector` (working directory: `annotate_sheet_music`) |
| Current phase | Phase 11 documentation and finalization complete. Phase 12 is **planned only** (`PHASE12_PLAN.md`): manual ground-truth and accuracy evaluation for pitch, accidentals, and annotation readability. No Phase 12 implementation, human review, or new accuracy claim exists. Pitch accuracy remains **pending human review** (0/58 validation entries reviewed); accidental and annotation readability accuracy remain unmeasured. Real-image notehead metrics measured on systems 1–2 (P 0.967 / R 1.000 / F1 0.983 after Fix 7) |
| Public API | `src.annotate_sheet_music(image_path, output_path=None, config=None, *, debug=False, font_path=None, leader_lines=None, overwrite=False) -> PipelineResult` |
| CLI | `python main.py samples/score.png --output output` (optional `--debug`, `--overwrite`, `--font`, `--leader-lines`, `--threshold`, `--otsu`) |
| Test suite | 676 collected: 675 passed, 1 xfailed known limitation (`pytest 9.2.0`); verified in both the working environment (46.44 s) and a fresh requirements-only environment (69.28 s); 22 Phase 09 tests + 16 Phase 10 edge-case tests |
| Dependencies | `requirements.txt` pins the five direct packages: `opencv-python==5.0.0.93`, `numpy==2.5.4`, `matplotlib==3.11.2`, `Pillow==13.0.0`, `pytest==9.2.0`; transitive packages are resolved by pip |
| Sample input | `samples/score.png`, 717 × 861 BGR PNG |
| Staff spacing `u` | 6 px (measured on the sample) |
| Page structure | 5 systems, 10 staves, 50 staff lines, 24 measures |
| Clefs on the sample | 5 treble + 5 bass, all via template matching |
| Noteheads on the sample | 316 detected (294 filled, 22 hollow); only systems 1–2 are human-validated, where 6/6 hollow GT are matched plus 1 hollow FP |
| Pitches on the sample | 316 candidates: 309 identified (147 treble-clef, 162 bass-clef), 7 unresolved; 90 ledger-line notes; 58-entry manual validation set built, 0 reviewed; no pitch accuracy claim |
| Accidentals on the sample | Smoke test only: 26 glyph candidates, 4 classified (1 sharp, 3 flat), 22 ambiguous, 4 associated, 6 sounding changes, 2 inherited; no authoritative inventory and **no accuracy claim** |
| Accidentals on the fixture | Independent synthetic fixture: 1 system → 14/14 notes matched, 6 glyphs (3 sharp, 2 flat, 1 natural); 2 systems → 28/28 and 12 glyphs; state does not leak |
| Note annotation on the sample | 309 labels for 309 identified results; 71 `placed`, 231 `displaced`, 7 `least_obstructive`; 6 labels carry an accidental symbol; no label-label overlap in the final run; 7 unresolved candidates receive no label |
| JSON export on the sample | `output/notes.json` (~809 KB, schema version 1): 5 systems, 10 staves, 24 measures, 316 note records, 309 identified / 7 unresolved, 294 filled / 22 hollow, accidental and annotation summaries; 25 exporter tests; serialization is **not** an accuracy measurement |
| Integrated output on the sample | `python main.py samples/score.png --output output --overwrite` writes `output/annotated_score.png` and `output/notes.json`; the returned result contains 5 systems, 10 staves, 316 noteheads, 309 identified, 7 unresolved, 26 accidental candidates and 309 labels. Phase 10 final CLI: 6.05 s versus 22.03 s baseline in single-run wall-clock timing, with byte-identical artifacts; resumed three-run medians were 22.108 s → 5.424 s |
| Evaluation | Noteheads: independent one-to-one evaluator + annotation tools; `score_systems_1_2.json` is a human-completed 116-note set with metrics in §5.27–§5.29. Pitches: `pitch_validation.json` is pending human review; `tools/evaluate_pitches.py` refuses pending files. Accidentals: fixture tests only. Annotation: placement tests only; no human readability score. Export: structural/round-trip tests only; no musical accuracy claim. |
| Repository | Git repository; Phase 10 is committed as `2b28e70`; the working tree contains the uncommitted Phase 11 README, dependency and documentation changes |
| README | `README.md` exists and documents overview, features, Mermaid pipeline, installation, CLI/API, outputs, dependencies, tests and limitations |

---

## 1. Project Overview

### 1.1. Project Name

`piano-note-detector` — Piano Sheet Music Note Detection & Annotation.

### 1.2. Main Objective

Build a Python function `annotate_sheet_music()` that accepts a piano grand-staff sheet music image, detects individual noteheads, identifies their pitch and octave, and writes the note name above each notehead.

### 1.3. Problem Being Solved

Reading piano sheet music requires mapping each notehead's vertical position to a pitch, taking the clef into account. The project automates this with classical computer vision so that a score image can be turned into an annotated image and structured note data.

### 1.4. Input and Expected Output

**Input**

- Piano grand staff: Treble Clef (G clef) and Bass Clef (F clef).
- White background with dark musical symbols.
- Standard five-line staves.
- One or more systems per page (a system = Treble staff + Bass staff).
- Expected to be reasonably sharp. The only available sample is low resolution (`u` = 6 px).

**Output (target)**

1. Annotated image with note names above noteheads.
2. Structured note list: letter, accidental, octave, clef, notehead coordinates, system/staff/measure, confidence.
3. JSON export of the same results.

### 1.5. Technology Stack

| Component | Version (verified in `.venv`) |
| --- | --- |
| Python | 3.12.7 |
| OpenCV | 5.0.0 (`opencv-python==5.0.0.93`) |
| NumPy | 2.5.4 |
| Matplotlib | 3.11.2 |
| Pillow | 13.0.0 (declared in `requirements.txt` for Phase 07 text rendering) |
| pytest | 9.2.0 |

All five direct dependencies are pinned in `requirements.txt`; see §5.43.

### 1.6. Development Approach

Traditional Computer Vision only. No machine learning. Morphology, connected components, column/row projections, template matching, and geometric reasoning. All geometric thresholds are expressed in multiples of the staff space `u`.

---

## 2. Project Scope

### 2.1. Included in the Initial Version

- Treble Clef and Bass Clef identification.
- Staff line detection and N-system page grouping.
- Barline detection and measure segmentation.
- Notehead detection: filled and hollow.
- Pitch and octave identification.
- Ledger-line note support.
- Explicit accidentals: sharp (`#`), flat (`b`), natural (`♮`).
- Measure-scoped accidental state.
- Note names A–G annotated above noteheads.
- Image and JSON export.

### 2.2. Explicitly Excluded

- Key signature recognition.
- Time signature recognition.
- Automatic chord recognition (individual noteheads of a chord are still reported).
- Rhythm and note duration recognition.
- Rest, tie and slur recognition.
- Audio generation and playback.
- Web or mobile application.
- Handwritten or photographed sheet music.
- Machine learning.

**Important:** Phases 01–10 (preprocessing, page geometry, clef identification, notehead detection, pitch mapping, explicit accidentals with measure scope, note-label rendering, JSON export, end-to-end integration and QA/optimization) are implemented today. The public `annotate_sheet_music()` API and `main.py` CLI call every phase in order. Phase 04 real-image notehead accuracy is measured for both annotated scopes: systems 1–2 (staff IDs 1–4, 116-note human set) and systems 3–5 (staff IDs 5–10, 171-note human set). Pitch accuracy remains unmeasured; accidental accuracy is unmeasured on the real sample (fixture-only), and Phase 07 has no readability score. Serializing a result to JSON does not validate it, so Phases 08–09 add no accuracy claim. The independent annotation/evaluation workflow is described in §3.13–§3.16 and §5.25–§5.29; Phase 06 in §3.24–§3.25 and §5.38; Phase 07 in §3.26 and §5.39; Phase 08 in §3.27 and §5.40; Phase 09 in §3.28 and §5.41.

---

## 3. Current Project Architecture

### 3.1. Directory Structure (actual)

```
annotate_sheet_music/
├── README.md                       # beginner-friendly overview and usage
├── main.py                         # Phase 09 CLI → annotate_sheet_music()
├── pytest.ini                      # pytest config
├── requirements.txt                # five pinned direct dependencies
├── to-do.md                        # roadmap and progress tracker
├── PROJECT_CONTEXT.md              # this document
├── samples/
│   └── score.png                   # 717x861 input sample
├── output/
│   ├── binary.png                  # saved binarization (inverted for viewing)
│   ├── annotated_score.png         # Phase 07 normal output
│   ├── notes.json                  # Phase 08 export of the sample (~809 KB)
│   ├── debug/
│   │   ├── staff_geometry.png      # Phase 02 overlay
│   │   ├── clefs.png               # Phase 03 overlay
│   │   ├── notehead_*.png          # seven Phase 04 debug images
│   │   └── annotations.json        # Phase 07 placement table
│   ├── clean/
│   │   ├── notehead_clean_page.png
│   │   ├── notehead_clean_staff_01..10.png
│   │   └── notehead_clean_system_01..05.png
│   ├── annotation/                 # manual-annotation reference images
│   │   ├── annotation_reference.png
│   │   ├── annotation_system_01.png
│   │   ├── annotation_system_02.png
│   │   └── README.txt
│   ├── validation/                 # Phase 05 pitch review images
│   │   ├── crops/                  # untouched original crops + manifest.txt
│   │   └── inspect_staff_XX_id_YYYY.png
│   └── evaluation/                 # written only when a complete GT file exists
│       ├── score_systems_1_2_metrics.json
│       ├── score_systems_1_2_report.txt
│       ├── score_systems_1_2_overlay.png
│       ├── pitch_validation_metrics.json  # only after human review
│       └── pitch_validation_report.txt
├── tools/
│   ├── generate_clef_templates.py  # offline clef template generator
│   ├── generate_notehead_templates.py  # offline notehead template generator
│   ├── generate_accidental_templates.py  # offline sharp/flat/natural generator
│   ├── annotate_noteheads.py       # init / preview / interactive annotation
│   ├── evaluate_noteheads.py       # real-image notehead evaluation runner
│   ├── validate_pitches.py         # build / list / show / record / finish review
│   └── evaluate_pitches.py         # pitch evaluation; refuses pending files
├── src/
│   ├── __init__.py                 # public Phase 09 API exports
│   ├── config.py                   # DetectionConfig
│   ├── models.py                   # geometry dataclasses + Notehead
│   ├── image_processor.py          # Phase 01
│   ├── staff_detector.py           # Phase 02
│   ├── clef_detector.py            # Phase 03
│   ├── notehead_preprocessor.py    # Phase 04: bands, masks, restoration
│   ├── notehead_detector.py        # Phase 04: channels, fusion, NMS, ownership
│   ├── notehead_evaluation.py      # independent GT schema, matching, metrics
│   ├── pitch_mapper.py             # Phase 05: geometry -> diatonic pitch
│   ├── pitch_detector.py           # Phase 05: statuses, MIDI, batch API, overlay
│   ├── pitch_evaluation.py         # Phase 05: validation schema, selection, metrics
│   ├── accidental_detector.py      # Phase 06: glyphs, association, measure state
│   ├── annotator.py                # Phase 07: Pillow labels + collision-aware placement
│   ├── exporter.py                 # Phase 08: stable UTF-8 JSON document + atomic writer
│   ├── pipeline.py                 # Phase 09: annotate_sheet_music() orchestration
│   └── templates/
│       ├── README.md               # template provenance
│       ├── clef_treble.png         # G clef template
│       ├── clef_bass.png           # F clef template (with dots)
│       ├── notehead_filled.png     # filled notehead template
│       ├── notehead_hollow.png     # hollow notehead template
│       ├── accidental_sharp.png    # font sharp template
│       ├── accidental_flat.png     # font flat template
│       ├── accidental_natural.png  # font natural template
│       ├── accidental_sharp_geometric.png    # primitive sharp
│       ├── accidental_flat_geometric.png     # primitive flat
│       └── accidental_natural_geometric.png  # primitive natural
└── tests/
    ├── __init__.py                 # empty package marker
    ├── fixtures.py                 # synthetic score/clef/notehead/accidental generator
    ├── test_staff_detector.py      # 16 Phase 02 tests
    ├── test_clef_detector.py       # 21 Phase 03 tests
    ├── test_notehead_preprocessor.py  # 26 Phase 04 tests
    ├── test_notehead_detector.py   # 106 Phase 04 tests
    ├── test_notehead_evaluation.py # 37 independent evaluator tests
    ├── test_pitch_mapper.py        # 75 Phase 05 lattice tests
    ├── test_pitch_detector.py      # 119 Phase 05 status/API/overlay tests
    ├── test_pitch_evaluation.py    # 53 pitch-validation workflow tests
    ├── test_accidental_detector.py # 74 Phase 06 accidental tests
    ├── test_annotator.py           # 56 Phase 07 label/placement/output tests
    ├── test_exporter.py            # 25 Phase 08 JSON exporter tests
    ├── test_pipeline.py            # 22 Phase 09 API/CLI/end-to-end tests
    ├── test_phase10_edge_cases.py  # 16 QA/edge-case/optimization regressions
    └── ground_truth/
        ├── README.md               # annotation + pitch-validation formats
        ├── score_systems_1_2.json  # 116-note human annotation (staff IDs 1–4)
        ├── score_systems_3_5.json  # 171-note human annotation (staff IDs 5–10)
        └── pitch_validation.json   # 58 predictions; expected pitches blank
```

Still not present: `tests/conftest.py`. The public pipeline is `src/pipeline.py`. Phase 11 is complete; no Phase 12 is defined or started.

### 3.2. `src/image_processor.py` — Phase 01

**Responsibility:** Load an image, convert it to grayscale, binarize it, and save the binary result.

| Function | Signature | Input | Output | Notes |
| --- | --- | --- | --- | --- |
| `load_image` | `(image_path: str) -> np.ndarray` | Path | BGR image | Raises `FileNotFoundError` if `cv2.imread` returns `None` |
| `to_grayscale` | `(image: np.ndarray) -> np.ndarray` | BGR image | Grayscale image | `cv2.COLOR_BGR2GRAY` |
| `binarize_image` | `(gray, threshold: int = 200, use_otsu: bool = False) -> np.ndarray` | Grayscale | Binary, foreground = 255 | Default fixed inverse threshold; Otsu optional |
| `preprocess_image` | `(image_path, threshold=200, use_otsu=False) -> dict` | Path | `{"original", "grayscale", "binary"}` | No intermediate validation |
| `save_binary_image` | `(binary, output_path) -> None` | Binary, path | File on disk | Writes `255 - binary`; creates parent dirs; raises `IOError` on failure |

**Dependencies:** `cv2`, `numpy`, `pathlib.Path`. No dependency on other project modules.

### 3.3. `src/config.py` — Shared Configuration

**Responsibility:** One frozen dataclass holding every geometric threshold used by the detection pipeline.

- `DetectionConfig` (`@dataclass(frozen=True)`) with fields listed in Section 6.
- `DEFAULT_CONFIG = DetectionConfig()`.

**Phase 04 status:** implemented. `notehead_*` fields exist in `DetectionConfig` and are all `u`-relative (or dimensionless ratios). See Section 6.3 for the full list.

**Dependencies:** `dataclasses` only.

**Caveat verified:** `DetectionConfig.threshold` and `DetectionConfig.use_otsu` are **not consumed anywhere**. `binarize_image()` and `preprocess_image()` define their own defaults. `staff_detector` never reads those two fields.

### 3.4. `src/models.py` — Geometry Data Models

**Responsibility:** Plain dataclasses for detected page geometry. No OpenCV dependency.

| Class | Fields | Notable API |
| --- | --- | --- |
| `HorizontalLine` | `y`, `x_start`, `x_end`, `thickness`, `is_ledger` | `width` property, `to_dict()` |
| `Measure` | `index`, `x_start`, `x_end` | `width` property, `to_dict()` |
| `StaffGeometry` | `staff_id`, `system_id`, `position` (`"upper"`/`"lower"`/`"single"`), `staff_space`, `line_y`, `bbox` (left, top, right, bottom), `measures`, `ledger_lines`, `clef`, `clef_confidence`, `clef_source`, `clef_conflict`, `noteheads` | `top`, `bottom`, `left`, `right`, `height`, `to_dict()` |
| `SystemGeometry` | `system_id`, `staves`, `barline_x` | `bbox`, `upper`, `lower`, `to_dict()` |
| `PageGeometry` | `width`, `height`, `staff_space`, `systems` | `iter_staves()`, `staff_count`, `line_count`, `to_dict()`, `summary()` |

| `Notehead` | `notehead_id`, `staff_id`, `system_id`, `measure_index`, `center_x`, `center_y`, `bbox`, `notehead_type`, `confidence`, `source`, `evidence` | `width`, `height`, `to_dict()` |

**Dependencies:** `dataclasses`, `typing`.

**Note:** `StaffGeometry.clef`, `clef_confidence`, `clef_source` and `clef_conflict` default to `None`, `0.0`, `"unknown"` and `False`. Phase 03 fills them in; `clef_source` records only the detection origin (`"template"`, `"prior"`, `"unresolved"`), never a conflict state.

**Phase 04 status:** implemented. `Notehead` uses `bbox = (left, top, right, bottom)` inclusive page coordinates (`width = right - left + 1`), `notehead_type` is `"filled"`/`"hollow"`, `source` is `"component"`/`"contour"`/`"template"`/`"fused"`, and `evidence` keeps channel scores independent (a missing channel key is omitted, never zero-filled). `StaffGeometry.noteheads` defaults to an empty list and is emitted by `to_dict()`.

### 3.5. `src/staff_detector.py` — Phase 02

**Responsibility:** Convert a binary image into a `PageGeometry`: horizontal staff lines, staves, systems, barlines, measures and ledger lines, plus an overlay visualization.

**Public functions**

| Function | Signature | Output |
| --- | --- | --- |
| `detect_horizontal_lines` | `(binary, config=DEFAULT_CONFIG) -> list[HorizontalLine]` | Long horizontal runs (staff lines only) |
| `estimate_staff_space` | `(lines) -> float` | Page-wide `u` in pixels |
| `detect_ledger_lines` | `(binary, staff_space, staff_line_ys, config=DEFAULT_CONFIG) -> list[HorizontalLine]` | Short horizontal segments outside the staff |
| `detect_barlines` | `(binary, system: SystemGeometry, config=DEFAULT_CONFIG) -> list[float]` | Barline x positions |
| `segment_measures` | `(barlines, left, right, staff_space, config=DEFAULT_CONFIG) -> list[Measure]` | Numbered measures |
| `detect_staff_geometry` | `(binary, config=DEFAULT_CONFIG) -> PageGeometry` | Full page geometry |
| `draw_staff_geometry` | `(image, page, config=DEFAULT_CONFIG) -> np.ndarray` | BGR overlay |
| `save_staff_geometry` | `(image, output_path) -> Path` | Saved PNG path |

**Internal helpers:** `_validate_binary`, `_merge_collinear`, `_StaffCandidate`, `_fill_missing_lines`, `_select_best_window`, `_cluster_into_staves`, `_pair_into_systems`, `_cluster_columns`, `_positions_from_coverage`, `_merge_positions`, `_attach_ledger_lines`, `_main`.

**Dependencies:** `cv2`, `numpy`, `src.config`, `src.models`. `src.image_processor` is imported lazily only by the `__main__` demo.

**Validation:** raises `TypeError` for non-arrays, `ValueError` for empty/non-2D input, and `ValueError("No staff lines detected")` when no lines are found. Warns (`RuntimeWarning`) when a system has only one staff.

### 3.6. `src/clef_detector.py` — Phase 03

**Responsibility:** Attach a clef (`"treble"` / `"bass"`) with confidence, source and conflict flag to every staff, using template matching plus a piano-prior fallback.

**Pipeline (per staff):** search region → remove staff-line rows → vertical closing → connected-component candidates → leftmost plausible glyph → attach F-clef dots if present as a pair → normalize to 64×64 → NCC against G/F templates → accept by score, margin and height plausibility.

**Public functions**

| Function | Signature | Output |
| --- | --- | --- |
| `clef_search_region` | `(staff, config) -> tuple[int,int,int,int]` | Unclipped `(x1, y1, x2, y2)` box |
| `extract_clef_region` | `(binary, staff, config) -> (region, origin)` | Clipped crop and its page offset |
| `remove_staff_lines` | `(region, line_y, region_top, staff_space, config) -> np.ndarray` | Line-free, vertically closed glyph image |
| `find_clef_candidates` | `(region, staff_space, config) -> list[ClefCandidate]` | Glyph-sized connected components |
| `select_clef_candidate` | `(candidates, staff_space, config) -> ClefCandidate \| None` | Leftmost candidate inside the clef zone |
| `attach_clef_dots` | `(region, candidate, staff_space, config) -> ClefCandidate` | Candidate with an aligned dot pair merged in |
| `normalize_glyph` | `(glyph, size=None, config) -> np.ndarray` | Centered square canvas, aspect preserved |
| `match_clef_template` | `(glyph, template) -> float` | `TM_CCOEFF_NORMED` score |
| `load_clef_templates` | `(directory=None, size=None, config) -> dict[str, np.ndarray]` | Normalized `{"treble", "bass"}` |
| `classify_clef` | `(candidate, staff, templates, config) -> ClefDecision` | Clef, confidence, source, conflict, scores |
| `detect_clefs` | `(binary, page, config) -> PageGeometry` | Same page, metadata filled in |
| `clef_table` | `(page) -> list[dict]` | Compact per-staff records |
| `draw_clefs` | `(image, page, binary=None, config) -> np.ndarray` | BGR overlay of regions, boxes and labels |
| `save_clef_visualization` | `(image, output_path) -> Path` | Saved PNG path |

**Data classes:** `ClefCandidate` (`x`, `y`, `width`, `height`, `area`, `glyph`, `label`) and `ClefDecision` (`clef`, `confidence`, `source`, `conflict`, `scores`).

**Dependencies:** `cv2`, `numpy`, `src.config`, `src.models`; PNG templates in `src/templates/`. The Phase 01/02 modules are imported only by the demo.

**Validation and warnings:** `_validate_binary` mirrors Phase 02. `RuntimeWarning` is emitted when a clef is ambiguous and the prior is used, when no candidate is found, and when a confident template result contradicts the piano prior (the result is kept and `clef_conflict=True`).

### 3.7. `main.py` — Phase 09 CLI

**Responsibility:** Parse command-line arguments, build an optional `DetectionConfig`, call `annotate_sheet_music()` once, and print a compact summary. It contains no detection logic and no interactive display.

```powershell
python main.py samples/score.png --output output
python main.py samples/score.png --output output --debug --overwrite
```

- Positional `image` defaults to `samples/score.png`; `-o/--output` defaults to `output` and names a directory.
- Flags: `--debug`, `--overwrite`, `--font PATH`, `--leader-lines`, `--threshold 0-255`, `--otsu`.
- Calls only `src.annotate_sheet_music`.
- Prints systems, staves, notehead count, identified/unresolved counts, accidental candidates, label count and artifact paths.
- Common user errors are caught and printed as `error: ...` to stderr with exit status 1; no traceback for missing files, unreadable images, blank pages, invalid configuration, existing outputs or write failures.
- Imports `argparse`, `sys`, `dataclasses.replace`, `src.annotate_sheet_music`, `src.PipelineError` and `src.config`.

### 3.8. `tests/fixtures.py`

**Responsibility:** Generate deterministic synthetic scores so tests can assert exact geometry, clef classification and notehead detection.

- `make_blank_image(width=400, height=300) -> np.ndarray` — white grayscale image.
- `make_score_image(...) -> np.ndarray` — grand-staff page with configurable `systems`, `staff_space` (default 16), `measures` (default 4), margins, line thickness, pair gap (6.5u), system gap (11u), measure width (9u), optional stem/ledger, and `clefs=(upper, lower)`.
- `load_clef_template(clef) -> np.ndarray` — read a shipped template (ink = 255).
- `draw_clef(image, clef, x, staff_top, staff_space)` — paste a resized template onto a synthetic page.
- `draw_notehead(image, x, y, kind="filled", staff_space=16, stem=False, beam=False, ledger=False, angle=-20.0)` — geometric ellipse head (two ellipses for hollow), optional stem, beam and ledger line. Never uses a detector template.
- `make_notehead_score(staff_space=16, systems=1, notes=None) -> (image, truth)` — places heads at exact line/space coordinates and returns ground-truth centres/types/staff/system.
- `draw_rest`, `draw_quarter_rest`, `draw_augmentation_dot`, `draw_accidental` — negative and Phase 06 fixtures.
- `make_accidental_score(staff_space=16, systems=1, notes=None) -> (image, truth)` — Phase 06 score with 6 explicit accidentals per system and a per-note metadata list (`natural_pitch`, `explicit_accidental`, `effective_accidental`, `sounding_pitch`, `measure_index`); the renderer is independent of the runtime accidental templates.

**Dependencies:** `cv2`, `numpy`, `pathlib.Path`, `src/templates/*.png`.

### 3.9. `tests/test_clef_detector.py`

21 tests covering region clipping, staff-line removal and reconnection, candidate filtering, dot attachment, normalization, template ranking, template/prior/unresolved decisions, swapped and missing clefs, JSON output, visualization and the real sample.

### 3.10. `src/notehead_preprocessor.py` — Phase 04 preprocessing

**Responsibility:** Build a staff-band working copy, separate staff lines from stems/beams, suppress them, and restore head ink that crossed a removed line. The page binary is never modified.

**Public functions**

| Function | Signature | Output |
| --- | --- | --- |
| `band_bounds` | `(binary, staff, config) -> (x1, y1, x2, y2)` | Clipped band box (`top - 4u` … `bottom + 4u`) |
| `extract_staff_band` | `(binary, staff, config) -> (band, (x_offset, y_offset))` | Copy of the band and its page offset |
| `build_line_mask` | `(band, line_y, origin_y, staff_space, ledger_lines=None, origin_x=0, config) -> np.ndarray` | Staff/ledger/beam mask; row repair gated per pixel by horizontal run length |
| `horizontal_run_lengths` | `(ink: np.ndarray) -> np.ndarray` | Per-pixel length of its horizontal ink run; shared by line suppression and the hollow-wall test |
| `build_stem_mask` | `(band, staff_space, config) -> np.ndarray` | Vertical stem/barline mask |
| `build_beam_mask` | `(band, staff_space, config) -> np.ndarray` | Slanted/thick beam-residue mask |
| `remove_lines_from_band` | `(band, line_mask, stem_mask=None, beam_mask=None) -> np.ndarray` | Suppressed copy |
| `restore_notehead_ink` | `(suppressed, original, line_mask, staff_space, config) -> np.ndarray` | Copy with erased rows bridged locally |
| `prepare_staff_band` | `(binary, staff, config) -> StaffBand` | All intermediate arrays and the origin |
| `save_preprocessing_debug` | `(band, line_mask, suppressed, restored, output_dir, stem_mask=None, beam_mask=None) -> dict[str, Path]` | Four PNG paths |

**Staff-line row repair is run-length gated:** rows within `0.35u` of a known `line_y` are considered when their ink coverage is `≥ 0.30`, but only pixels whose horizontal run is `≥ notehead_line_kernel_u · u` are written to the mask. A staff line or beam is such a run (hundreds of pixels / tens); a notehead is not (≈`1.2u`, i.e. 7–8 px at `u = 6`). This bridges faint line gaps without erasing the noteheads that share the row — the dense 16th-note rows of staff 1 reach 35–45 % coverage even though they are mostly notehead ink. `horizontal_run_lengths` computes the runs once per band, lazily; the hollow channel reuses it to distinguish a short ring wall from a beam/staff stroke crossing the hole.

**Data class:** `StaffBand` (`band`, `origin`, `line_mask`, `stem_mask`, `beam_mask`, `suppressed`, `restored`) with `x_offset`/`y_offset` properties.

**Validation:** `TypeError` for non-arrays, `ValueError` for empty/non-2D input, shape mismatch, or non-positive `staff_space`.

### 3.11. `src/notehead_detector.py` — Phase 04 hybrid detector

**Responsibility:** Produce independent proposals from three channels, fuse them without losing evidence, filter false positives, apply anisotropic NMS, assign each surviving head to exactly one staff/measure, and expose tables, drawing and debug output.

**Public functions**

| Function | Signature | Output |
| --- | --- | --- |
| `load_notehead_templates` | `(directory=None) -> dict[str, np.ndarray]` | `{"filled", "hollow"}` ink masks |
| `component_proposals` | `(working, origin, staff_space, config) -> list[NoteheadProposal]` | Filled-head proposals (with chord-row split) |
| `contour_proposals` | `(restored, band, origin, line_y, staff_space, config, ledger_y=None) -> list[NoteheadProposal]` | Legacy hollow-ring proposals; ledger rows excluded from fill |
| `hole_proposals` | `(original_band, origin, line_y, staff_space, ledger_y=None, clef_limit=0, all_line_y=None, config) -> list[NoteheadProposal]` | Ledger-aware hollow proposals seeded by enclosed background holes |
| `template_proposals` | `(restored, origin, staff_space, templates, config) -> list[NoteheadProposal]` | Multi-scale NCC proposals |
| `fuse_proposals` | `(proposals, staff_space, config) -> list[NoteheadCandidate]` | Clustered candidates with independent scores |
| `filter_candidates` | `(candidates, bands, config) -> (accepted, rejected)` | Shape/size/fill/ink/orientation/beam-fragment gates |
| `suppress_duplicates` | `(candidates, staff_space, config) -> (kept, rejected)` | Anisotropic NMS |
| `associate_candidates` | `(candidates, page, config) -> (accepted, rejected)` | Band + lattice gates, deterministic ownership |
| `detect_noteheads` | `(binary, page, config) -> list[Notehead]` | Sorted flat list; fills `staff.noteheads` |
| `detect_noteheads_debug` | `(binary, page, config) -> NoteheadDetectionResult` | Also returns proposals, fused candidates, bands and rejections |
| `notehead_table` | `(noteheads) -> list[dict]` | `to_dict()` rows |
| `draw_noteheads` | `(image, page, rejected=None, show_rejected=False) -> np.ndarray` | Detailed BGR overlay (bands, labels, rejection tags) |
| `render_noteheads` | `(image, page, *, staff_id=None, system_id=None, thickness=None) -> np.ndarray` | Clean overlay: boxes + centres only, solid filled / dashed hollow, selectable staff/system |
| `save_notehead_visualization` | `(image, output_path) -> Path` | Saved PNG |
| `save_notehead_debug` | `(result, image, page, output_dir) -> dict[str, Path]` | All seven debug PNGs |
| `save_notehead_clean_set` | `(image, page, output_dir="output/debug", prefix="notehead_clean") -> dict[str, Path]` | Clean page + per-staff + per-system PNGs |

**Data classes:** `NoteheadProposal` (raw per-channel hit), `NoteheadCandidate` (fused, scored, filtered), `RejectedCandidate` (reason + source), `NoteheadDetectionResult`.

### 3.12. Phase 04 tests and templates

- `tests/test_notehead_preprocessor.py` — 26 tests: band shape/offset/clipping, copy-only guarantees, line/ledger masks, stem/beam masks, suppression, row-limited restoration, debug files, validation, and five dense-row regressions (filled head on a line, beamed heads, hollow ring arcs, plain-line clearing, synthetic fixture).
- `tests/test_notehead_detector.py` — 89 tests: template loading, each channel, fusion/evidence (including hollow-template precedence), filters (including stem-fragment and beam-fragment rejection), anisotropic NMS plus containment-based duplicate suppression and chord preservation, association/ownership/lattice, end-to-end fixtures at `u = 6/12/16/24`, stems/beams/ledger/hollow, negatives (rests/dots/text/clefs/stem-only/beam-only), multi-system, serialization, tables, detailed/clean visualization and the seven debug PNGs. Step 5 adds hollow line/space/stem/broken-contour coverage, 0.5u/1u chord separation, multi-channel de-duplication, measure-boundary/overlapping-band ownership, inclusive bbox/`to_dict`, fusion precedence, clipped-band handling, and regression tests for the stem-width and containment fixes. Fix 2 adds nine beam/head tests. Fix 3 adds eleven: hole-channel hollow cases (no line, ledger, staff line, interrupted hole, stem, chord), filled-gap and extra-ledger negatives, split-hole merging, the narrow-loop split-cap guard, and a real-image GT[61]/GT[89]/GT[90] staff-ownership regression. Fix 4 adds eight numeral/text tests: tempo digits, stacked time-signature numerals, genuine heads near both, a ledger note under notation text, stacked and displaced chords at a measure start, and a hollow head at a measure start. Fix 5 adds nine beam-bar tests: slanted bars, sparse bars split by stem suppression, heads at four positions along one beam, a hollow head under a beam, a chord on one beam, a bar on a ledger line, a wide head merged with beam ink, and a narrow stem column.
- `tools/generate_notehead_templates.py` — renders U+1D158 (filled) and U+1D157 (hollow) from Segoe UI Symbol into trimmed `128 × 126` ink PNGs. Offline only; no runtime font dependency.

### 3.13. `src/notehead_evaluation.py` — independent ground-truth evaluation

**Responsibility:** Validate manual annotations, match predictions one-to-one by centre distance and report detection/classification metrics. It deliberately **does not import the detector**; prediction objects only need `center_x`, `center_y`, `staff_id` and `notehead_type` (the public `Notehead` satisfies this contract).

| Function / class | Signature / fields | Output / notes |
| --- | --- | --- |
| `GroundTruthNote` | `system_id`, `staff_id`, `center_x`, `center_y`, `notehead_type`, `comment=""` | Immutable annotation record; `to_dict()` |
| `GroundTruthSet` | `image`, `image_width`, `image_height`, `notes`, `scope_systems`, `status`, `annotator`, `annotated_at`, `schema_version`, `coordinate_system` | File metadata + notes; `is_ready_for_evaluation`, `counts_by_type`, `to_dict()`, `save()`, `from_dict()` |
| `load_ground_truth` | `(path) -> GroundTruthSet` | Reads and validates JSON; raises clear `FileNotFoundError` / `ValueError` |
| `MetricBlock` | `tp`, `fp`, `fn`, `precision`, `recall`, `f1` | `to_dict()` rounds floats |
| `MatchedPair` | GT/prediction indices, staff, types, coordinates, distance | `type_match` property |
| `PredictionRecord` | unmatched prediction location/type | False-positive record |
| `MissedAnnotation` | unmatched GT system/staff/location/type | False-negative record |
| `EvaluationReport` | tolerance, counts, detection/classification/filled/hollow blocks, matches, type errors, FPs, misses | `mean_match_distance`, `max_match_distance`, `to_dict()` |
| `evaluate_noteheads` | `(ground_truth, predictions, tolerance=3.5) -> EvaluationReport` | One-to-one same-staff matching |
| `format_evaluation_report` | `(report) -> str` | Deterministic text report with matched pairs, type errors, FP and missed locations |

Annotation statuses are `pending_manual_annotation`, `draft` and `complete`. Only `complete` with at least one note is evaluated. Matching requires the same `staff_id`, uses the configured centre-distance tolerance (default **3.5 px**), and consumes candidate pairs in ascending `(distance, ground_truth_index, prediction_index)` order so each side is used at most once. A type mismatch still counts as a detection match but is reported separately and never counts as a correct classification. Zero denominators return `0.0`.

### 3.14. `tools/annotate_noteheads.py` — manual annotation workflow

**Subcommands**

| Command | Behaviour |
| --- | --- |
| `init` | Writes an empty pending JSON template; refuses to overwrite an existing file without `--force`. |
| `preview` | Writes `output/annotation/annotation_reference.png`, enlarged per-system images (`annotation_system_01.png`, `annotation_system_02.png`) with staff/system boundaries and a coordinate grid, plus `README.txt`. |
| `annotate` | Opens a Matplotlib window showing the **original** image with Phase 02 system/staff overlays. No notehead detector is called. |

**Interaction:** left click adds a centre, right click deletes the nearest annotation, `f`/`h` select filled/hollow, `u` undoes, mouse wheel zooms, arrow keys pan, `0`/`1`/`2` focus the page or a system, `s` saves a draft, `c` marks complete, `q` saves a draft and closes. Clicks are stored directly in original-page coordinates. Staff ownership uses the same geometric rule as the detector (band + half-space lattice + `staff_id` tie-break) but is computed only from Phase 02 geometry.

`c` refuses to mark a file complete unless every scoped staff has at least one annotation. Closing the window saves a draft automatically. The tool preserves comments when editing an existing file and reverts a `complete` file to `draft` after any edit.

### 3.15. `tools/evaluate_noteheads.py` — real-image evaluation runner

- Loads the manual annotations and prints an explicit **PENDING** report (exit code 2) when the file is not `complete` or has no notes. It does not run detection in that case and never invents metrics.
- On a complete file it runs the production order `preprocess_image` → `detect_staff_geometry` → `detect_clefs` → `detect_noteheads`, validates the annotation systems/staff IDs against the page geometry, and filters predictions to the annotated `scope_systems`.
- Writes `output/evaluation/<name>_metrics.json`, `<name>_report.txt` and `<name>_overlay.png` (GT, matches, false positives, misses and type errors).
- `--tolerance` defaults to 3.5 px; `--image`, `--annotations`, `--output-dir`, `--name` and `--no-overlay` are configurable.

### 3.16. `tests/test_notehead_evaluation.py` — 37 independent tests

Covers exact/within/outside-tolerance matches, tolerance boundary and configuration, duplicate predictions, multiple possible matches, one-to-one reuse, deterministic equal-distance ties, different staff IDs, filled/hollow mismatches, per-type metrics, empty GT/predictions, zero-denominator metrics, prediction contract validation, the public `Notehead` contract, JSON round-trip, pending/draft readiness, malformed schemas, out-of-scope notes, duplicate locations, one staff in two systems and image-bound violations. Fixtures are defined independently of the detector.

### 3.17. `src/pitch_mapper.py` — Phase 05 pitch identification

**Responsibility:** Convert each detected notehead's vertical centre into a diatonic pitch using the staff's five-line lattice and its detected clef. It does not detect notes or modify geometry, and it never infers a clef from `position` (`upper`/`lower`).

Constants: `LETTERS = "CDEFGAB"`, `CLEF_BOTTOM_LINE_INDEX = {"treble": 30, "bass": 18}` (bottom lines `E4` and `G2`).

| Function / class | Signature / fields | Output / notes |
| --- | --- | --- |
| `PitchPosition` | `clef`, `letter`, `octave`, `pitch`, `diatonic_index`, `staff_steps`, `offset_steps`, `residual_steps`, `confidence`, `ambiguous`, `ledger_lines` | Pure vertical classification; `to_dict()` |
| `NotePitch` | notehead/staff/system/measure IDs, coordinates, type, staff position, plus all pitch fields | Notehead context + pitch; `to_dict()` |
| `classify_pitch` | `(center_y, staff, clef=None, config=DEFAULT_CONFIG)` | Maps one y coordinate; `clef` defaults to `staff.clef` |
| `pitch_for_notehead` | `(notehead, staff, config=DEFAULT_CONFIG)` | Validates association and returns `NotePitch` |
| `map_noteheads` | `(noteheads, page, config=DEFAULT_CONFIG)` | Maps an explicit sequence using page staves |
| `map_page_pitches` | `(page, config=DEFAULT_CONFIG)` | Maps every `staff.noteheads` entry |
| `pitch_table` | `(pitches)` | JSON-ready list of dictionaries |
| `pitch_summary` | `(pitches)` | Counts, clef/letter distributions, octave range, mean confidence |

**Algorithm:** with `bottom = staff.line_y[-1]` and `u = staff.staff_space`, `offset_steps = (bottom - center_y) / (u / 2)`. The integer position is `floor(offset_steps + 0.5)`; the diatonic index is `reference + steps`, letter is `index % 7` in `"CDEFGAB"`, and octave is `index // 7` (floor division also handles negative indices). `residual_steps = |offset - steps|`; a residual above `config.pitch_ambiguity_threshold_steps` (default `0.30`) marks the note `ambiguous`, and confidence falls linearly to `0.0` at half a step. Ledger count is `(steps - 8) // 2` above the top line and `(-steps) // 2` below the bottom line.

**Clef policy:** a missing or unsupported `staff.clef` raises `ValueError` unless the caller supplies `clef=` explicitly. This avoids the unsafe upper=treble/lower=bass assumption. The staff geometry must have at least two finite, strictly increasing line coordinates and a positive finite `staff_space`; noteheads must match the staff's `staff_id` and `system_id`.

### 3.18. `src/pitch_detector.py` — status-aware Phase 05 API

**Responsibility:** wrap the mapper's lattice arithmetic with the contract used by the pipeline: one explicit status per candidate, natural MIDI numbers, strict notehead/staff matching, and the pitch overlay. It never re-implements the lattice formula (it calls `classify_pitch`) and never infers a clef from staff position.

| Function / class | Signature / fields | Output / notes |
| --- | --- | --- |
| `PitchResult` (`src/models.py`) | `notehead_id`, `staff_id`, `system_id`, `status`, `step_index`, `step`, `octave`, `pitch`, `midi`, `accidental`, `confidence`, `vertical_error`, `normalized_error`, `clef`, `center_x`, `center_y`, `measure_index`, `notehead_type`, `ledger_lines`, `status_detail` | One row per candidate; `to_dict()` |
| `STATUS_*` / `PITCH_STATUSES` | `identified`, `unresolved`, `unsupported_clef`, `invalid_geometry` | Shared string constants |
| `midi_number` | `(step, octave)` | MIDI 0–127 for a natural; `C4 = 60`, `G2 = 43` |
| `identify_pitch` | `(notehead, staff, config=DEFAULT_CONFIG)` | One `PitchResult`; geometry/clef problems become statuses |
| `identify_pitches` | `(noteheads, staff_geometries, config=DEFAULT_CONFIG)` | Matches by `staff_id`, preserves input order, reports unknown staves instead of raising |
| `pitch_result_table` | `(results)` | JSON-ready rows |
| `pitch_result_summary` | `(results)` | Status, clef, letter, octave, MIDI and confidence counters |
| `draw_pitch_labels` | `(image, noteheads, pitch_results, config=DEFAULT_CONFIG, font_scale=None)` | New BGR canvas; centres, labels, status markers |
| `save_pitch_visualization` | `(image, output_path)` | Writes the overlay, creating parents |
| `save_pitch_report` | `(results, json_path, text_path=None)` | Summary + one row per candidate as JSON; optional readable table and unresolved reasons as text |

**Statuses:** `identified` carries `step_index`, letter, octave, `pitch`, `midi` and a confidence. `unresolved` means the centre is farther than `config.pitch_lattice_tolerance_u` from the nearest line/space: it keeps its centre, `vertical_error` (px) and `normalized_error` (in `u`) but carries **no** pitch, so a doubtful position is never silently rounded. `unsupported_clef` covers a missing clef and any clef outside treble/bass; `invalid_geometry` covers mismatched `staff_id`/`system_id`, a staff with fewer than two lines, non-increasing or non-finite lines, and a non-positive `staff_space`. Only a malformed notehead (no ids/centre) raises, because that is a caller bug rather than a detection outcome.

**Tolerance:** `pitch_lattice_tolerance_u = 0.20` (1.2 px at the sample's `u = 6`). The nearest lattice position is at most `0.25u` away, so a larger tolerance could never reject anything. The default was calibrated on the human annotations: 110/116 systems 1–2 centres and 171/171 systems 3–5 centres lie within `0.20u`; the six exceptions sit exactly at `0.25u`, halfway between two lattice positions at this resolution, where no mapping is correct.

**Confidence:** `1 - normalized_error / 0.25`, i.e. `1` on a line/space and `0` at the half-step midpoint. It is a documented localisation quality derived from the measured residual, not a probability that the musical pitch is right.

**Report:** `save_pitch_report` writes a JSON document with the aggregate summary and one row per candidate (unresolved rows keep `pitch: null`, their error and `status_detail`) and, when a text path is given, a tab-separated table preceded by the summary and followed by a "Non-identified candidates" block. `main.py` writes both files from the same results that feed the overlay.

**Visualization:** identified heads get their pitch string in green; `unresolved` gets an orange `?` and a ring; `unsupported_clef`/`invalid_geometry` get red/magenta markers. Labels are drawn above-left of the head, chord members are ranked top-to-bottom and placed above-right one text row higher, and all halos are painted before any coloured glyph so dense passages stay readable. The centre dot marks the measured position; the notehead itself is never painted over.

### 3.19. `tests/test_pitch_mapper.py` — 75 Phase 05 lattice tests

Covers the reference indices, all five lines and four spaces of both clefs, notes above and below each staff, one- and two-ledger positions, B→C octave boundaries and negative indices, nearest-position rounding, the ambiguity threshold and its configuration, the exact half-step tie, ±1 px errors at `u = 16` and `u = 6`, upper-bass/lower-treble clef use, explicit clef overrides, missing/unsupported clefs, invalid staff geometry, wrong staff/system association, output metadata, JSON serialization and summary edge cases.

### 3.20. `pytest.ini`

```ini
[pytest]
pythonpath = .
testpaths = tests
addopts = -q
```

Ensures `src` and `tests` are importable and only `tests/` is collected.

### 3.21. `src/pitch_evaluation.py` — manual validation and metrics

**Responsibility:** store the Phase 05 human-review file, choose a deterministic validation set, and compute accuracy only from reviewed expected pitches. It never derives an expected pitch from a prediction.

| Function / class | Signature / fields | Output / notes |
| --- | --- | --- |
| `PitchValidationEntry` | ids, centre, `predicted_pitch`, `predicted_status`, clef, `staff_line_y`, `staff_space`, `ledger_lines`, `selection_reason`, `expected_pitch`, `is_correct`, `comment` | One candidate; `to_dict()` |
| `PitchValidationSet` | image/size, `entries`, `scope_staves`, `status`, `selection_policy`, annotator/timestamp | `save`, `load`, `is_ready_for_evaluation` |
| `build_validation_set` | `(pitch_results, staves, image=..., per_staff=6)` | Copies predictions; blanks `expected_pitch`/`is_correct`; includes first/last, max-ledger, highest/lowest and densest-window candidates per staff plus every non-identified row |
| `parse_pitch` / `normalize_pitch` / `midi_for_pitch` | natural pitch strings | Rejects accidentals and MIDI outside 0–127 |
| `categorize_error` | `(predicted_pitch, expected_pitch)` | `correct`, `unresolved_prediction`, `pitch_class_error`, `octave_error`, `pitch_class_and_octave_error` |
| `evaluate_pitch_validation` | `(entries)` | Exact accuracy, correct/incorrect/unresolved, by clef, by staff, category counts |
| `verify_stored_predictions` | `(entries, pitch_results, tolerance_px=1.0)` | Stale-file guard: id, staff, centre, pitch and status must still match |
| `format_pitch_evaluation` | `(evaluation)` | Readable report; no values invented |

**File rules:** a complete file must have every `expected_pitch` filled; `is_correct` must equal `expected_pitch == predicted_pitch`. Unresolved predictions count as not correct but are reported in their own category, so `exact_accuracy = correct / reviewed` and wrong pitches never masquerade as unresolved.

### 3.22. `tools/validate_pitches.py` — review workflow

| Command | Behaviour |
| --- | --- |
| `build` | Runs the pipeline, writes `tests/ground_truth/pitch_validation.json` as `pending_manual_validation`, untouched original crops and `manifest.txt` under `output/validation/crops/`; refuses to overwrite without `--force`. |
| `list` | Prints candidates, clef, centre, prediction and review state; optional `--staff`, `--unreviewed`. |
| `show` | Writes `output/validation/inspect_staff_XX_id_YYYY.png`: an unmodified score crop, an orange locator ring and a side panel with clef, staff-line y, centre, predicted pitch/status/MIDI and ledger count. No prediction text is drawn on the score. |
| `record` | Stores a human-read `--expected` natural pitch and sets `is_correct` from the comparison. |
| `finish` | Marks the file `complete` only when every expected pitch is filled; records annotator and UTC timestamp. |

### 3.23. `tools/evaluate_pitches.py` — pitch evaluation runner

- Prints an explicit **PENDING** report and exits with code 2 for a pending, draft or partially reviewed file; no metrics are produced.
- On a complete file it re-runs `preprocess_image` → `detect_staff_geometry` → `detect_clefs` → `detect_noteheads_debug` → `identify_pitches`, checks the stored predictions with `verify_stored_predictions`, then evaluates the human answers.
- Writes `output/evaluation/pitch_validation_metrics.json` and `pitch_validation_report.txt`.

### 3.24. `src/accidental_detector.py` — Phase 06

**Responsibility:** read the ink immediately left of each Phase 04 notehead, classify a sharp/flat/natural glyph, associate it with one head, and apply the measure-scoped accidental state to Phase 05 results. It never moves or re-detects noteheads and never interprets key signatures.

| Function / class | Signature / fields | Output / notes |
| --- | --- | --- |
| `AccidentalGlyph` | `bbox`, `staff_id`, `kind`, `status`, `confidence`, `margin`, `scores`, `detail` | One candidate component; `to_dict()` |
| `AccidentalAssociation` | `notehead_id`, `staff_id`, `status`, `explicit_accidental`, `confidence`, `margin`, `bbox`, `candidate_count`, `detail` | One decision per notehead; `to_dict()` |
| `AccidentalDetectionResult` | `glyphs`, `associations` | Whole-page result; `to_dict()` |
| `accidental_search_region` | `(notehead, staff, image_shape=None, config)` | Inclusive page-space box left of the head |
| `clean_accidental_region` | `(region, staff_space, config, reference=None)` | Copy with full-width staff rows removed and vertical closing |
| `extract_accidental_glyphs` | `(binary, notehead, staff, templates=None, config, all_noteheads=None)` | Classified candidates for one head |
| `normalize_accidental_glyph` | `(glyph, config)` | 64×64 aspect-preserving canvas |
| `load_accidental_templates` | `(directory=None, config)` | `{kind: [font, geometric]}` banks |
| `classify_accidental_glyph` | `(glyph, templates, config)` | `(kind, score, margin, scores, detail)`; `kind=None` when uncertain |
| `detect_accidentals` | `(binary, noteheads, staff_geometries, config)` | Glyphs + one association per head in input order |
| `apply_accidental_state` | `(pitch_results, associations)` | New `PitchResult` list with sounding pitch/MIDI and explicit/effective fields |
| `sounding_pitch` | `(letter, octave, accidental)` | ASCII `F#4`, `Bb3`, `C4` |
| `accidental_table` / `accidental_summary` | `(associations)` / `(detection, sounding=None)` | JSON rows and counters |
| `draw_accidental_matches` / `save_accidental_visualization` | `(image, associations)` / `(image, path)` | BGR overlay and file writer |

**Statuses and rules:** glyph status is `classified` or `ambiguous`; association status is `associated`, `none`, `ambiguous` or `invalid_geometry`. Only a glyph between `0.45u` and `2.5u` left of a same-staff head, within `1.5u` vertically, with the head box not overlapping the glyph, can associate. A true near-tie between chord members is reported as `ambiguous`, not guessed. State is keyed by `(staff_id, measure_index, letter)`; explicit accidentals at one `x` are registered before simultaneous chord members are resolved, so an octave-doubled partner inherits correctly.

### 3.25. `tests/test_accidental_detector.py` — 74 Phase 06 tests

Four groups: candidate extraction/classification (template banks, normalization, search geometry, edge clipping, shape gates, dot/rest negatives, ambiguous glyphs, four `u` values, both clefs); association (nearest head, tight spacing, multiple symbols per measure, chord alignment, ambiguity, unrelated/other-staff heads, Phase 04 false-positive head); measure state (sharp/flat persistence, cross-octave, natural cancellation, barline reset, independent staves/systems, explicit vs inherited, MIDI shifts, chord octave duplicate, immutability, ordering, MIDI range); and fixture/regression/smoke (14-note and 28-note hand-authored fixtures, decoration negatives, no-accidental fixture, summary/JSON, real-sample contract). Expected labels and pitches are authored in the test/fixture, never produced by the implementation under test.

### 3.26. `src/annotator.py` — Phase 07

**Responsibility:** format the pitch fields already produced by Phase 05/06 into readable labels and place them near their noteheads with deterministic collision avoidance. It never calculates a pitch, never applies accidental state, and never mutates its input image or result objects.

| Function / class | Signature / fields | Output / notes |
| --- | --- | --- |
| `AnnotationPlacement` | `notehead_id`, `staff_id`, `label`, `center_x`, `center_y`, `position`, `initial_position`, `bbox`, `initial_bbox`, `status`, `displaced`, `offset_x`, `offset_y`, `notehead_bbox` | Frozen debug record; `to_dict()` |
| `format_pitch_label` | `(result, explicit_accidental=None)` | `C4`, `F♯4`, `B♭3`; `None` for unresolved/unsupported |
| `plan_annotations` | `(image, pitch_results, accidental_results=None, config=DEFAULT_CONFIG, *, staff_geometries=None, staff_space=None, noteheads=None, font_path=None)` | Per-label placement table without rendering |
| `annotate_notes` | same as `plan_annotations` plus `leader_lines=None` | New array with the same shape/dtype/channel order |
| `plan_and_annotate` | same arguments as `annotate_notes` | `(placements, new array)`; plans once for pipelines that need both outputs |
| `annotation_table` / `annotation_summary` | `(placements)` | JSON rows and placement counters |
| `save_annotated_image` | `(image, output_path)` | Creates parent directories; returns `Path` |
| `save_annotation_debug` | `(placements, output_path)` | UTF-8 JSON with trailing newline |

**Label rules:** the effective accidental wins, then the legacy `accidental`, then an ASCII symbol parsed from `pitch`, then an associated Phase 06 explicit glyph. A written natural is omitted, so `C4` rather than `C♮4`. Because Phase 06 `apply_accidental_state` already puts the sounding spelling in `pitch`, accidentals are never applied twice. If only `AccidentalAssociation` rows are supplied, their explicit symbol is shown but no measure state is invented. Unresolved, unsupported-clef and invalid-geometry results produce no label.

**Geometry:** every size is relative to the owning staff's `u`. The default font size is `1.8u`, gap `0.4u`, halo `0.15u`, collision padding `0.15u`, notehead clearance `0.2u`, horizontal search `±3u` in `0.7u` steps, and vertical search `3.6u` in `0.9u` tiers. Because `PitchResult` has no `u`, callers must pass a `PageGeometry`, staff geometry or explicit `staff_space`; missing geometry is a `ValueError` only when at least one label exists.

**Placement:** candidates start above the notehead (centred), then use horizontal nudges, below, left/right and higher vertical tiers. Every candidate is clamped inside the image. The search is deterministic (top-to-bottom, then x, then notehead id), and the score prioritises zero label-label overlap, then zero notehead overlap, then low ink coverage, low staff/barline coverage and short displacement. The selected status is `placed` (initial slot clean), `displaced` (clean but moved/clamped) or `least_obstructive` (no overlap-free candidate within the search limits). Chords keep one label per notehead; heads are never merged. Optional leader lines can connect displaced labels but are off by default because they can resemble stems.

**Rendering:** Pillow draws anti-aliased dark text with a white stroke halo. DejaVu Sans is preferred; the resolver checks the actual glyphs (`A–G`, digits, `♯`, `♭`, `♮`) and falls back to other system fonts or Pillow's default before raising. Grayscale, BGR and BGRA inputs keep their channel count; the input is copied and never modified.

### 3.27. `src/exporter.py` — Phase 08

**Responsibility:** serialize the existing Phase 02–07 results as a stable, readable UTF-8 JSON document. It is a serializer only: it never detects noteheads, recomputes pitches, applies accidental state or re-runs annotation placement. Every value is read from model `to_dict()` output or the model fields already produced upstream.

| Public name | Signature / fields | Output / notes |
| --- | --- | --- |
| `JSON_SCHEMA_VERSION` | `1` | Integer version stored at `metadata.schema_version` |
| `AnnotationExport` | `page`, optional `noteheads`, `pitch_results`, `accidental_results`, `annotation_placements`, `source` | Frozen input container; `None` means "phase output unavailable", `[]` means "supplied and empty" |
| `build_annotation_document` | `(AnnotationExport \| PageGeometry) -> dict` | Pure JSON-safe document builder |
| `export_annotation_json` | `(data, output_path, *, overwrite=False) -> Path` | Accepts `AnnotationExport`, `PageGeometry`, or an already-structured mapping |
| `export_annotation_result` | `(page, noteheads, pitch_results, accidental_results=None, annotation_placements=None, output_path="output/notes.json", *, source=None, overwrite=False) -> Path` | Convenience wrapper matching the Phase 04–07 output order |

**Input rules:** `PageGeometry` is mandatory because it supplies the page size, staff spacing, systems and staves. Noteheads come from the explicit sequence, or from `StaffGeometry.noteheads` when only a page is supplied. If `pitch_results` is `None`, pitch fields and pitch summary counts are `null`; if it is `[]`, they are zero. The accidental result may be an `AccidentalDetectionResult` or a sequence of `AccidentalAssociation` rows. The annotation result must be a sequence of `AnnotationPlacement`.

**Output document (fixed top-level key order):**

```json
{
  "metadata": {
    "schema_version": 1,
    "generator": "piano-note-detector/src/exporter.py",
    "source": "samples/score.png",
    "image": {"width": 717, "height": 861},
    "staff_space": 6.0,
    "coordinate_system": "original-page pixels, top-left origin, x right, y down",
    "notehead_bbox_convention": "inclusive (left, top, right, bottom)",
    "annotation_bbox_convention": "half-open (left, top, right, bottom)"
  },
  "summary": {
    "systems": 5, "staves": 10, "measures": 24,
    "noteheads": 316, "notehead_types": {"filled": 294, "hollow": 22},
    "identified_pitches": 309, "unresolved_pitches": 7,
    "pitch_status_counts": {"identified": 309, "invalid_geometry": 0, "unresolved": 7, "unsupported_clef": 0},
    "accidental_detection": { "...": "accidental_summary() or null" },
    "annotations": { "...": "annotation_summary() or null" }
  },
  "systems": [
    {"system_id": 1, "bbox": [20, 100, 700, 210], "barline_x": [20.0, 250.5],
     "staff_ids": [1, 2], "staff_count": 2, "measure_count": 3}
  ],
  "staves": [
    {"staff_id": 1, "system_id": 1, "position": "upper", "staff_space": 6.0,
     "line_y": [112.5, 118.5, 124.5, 130.5, 136.5], "bbox": [20, 106, 700, 143],
     "clef": "treble", "clef_confidence": 0.412, "clef_source": "template",
     "clef_conflict": false, "measures": [{"index": 1, "x_start": 20.0, "x_end": 250.5}],
     "ledger_lines": [], "measure_count": 3, "line_count": 5}
  ],
  "notes": [
    {"notehead_id": 1, "staff_id": 1, "system_id": 1, "measure_index": 1,
     "center_x": 85.0, "center_y": 122.0, "bbox": [82, 120, 88, 124],
     "width": 7, "height": 5, "notehead_type": "filled", "confidence": 0.696,
     "source": "fused", "evidence": {"component_score": 0.89},
     "pitch_status": "identified", "step_index": 5, "letter": "C", "octave": 5,
     "pitch": "C5", "midi": 72, "accidental": null,
     "explicit_accidental": null, "effective_accidental": null,
     "accidental_status": "none", "accidental_confidence": null,
     "natural_pitch": "C5", "natural_midi": 72, "pitch_confidence": 0.667,
     "vertical_error": 0.5, "normalized_error": 0.083, "clef": "treble",
     "ledger_lines": 0, "status_detail": null, "sounding_pitch": "C5",
     "annotation": {"label": "C5", "status": "displaced", "bbox": [72, 96, 89, 106]}}
  ],
  "accidentals": {"glyphs": [], "associations": []}
}
```

Key values above are abbreviated for readability; the actual file contains every model field returned by `to_dict()`. `systems[].bbox` is the system bounding box, not a note box.

**Note records:** there is exactly one record per physical `notehead_id`, produced by merging the notehead, pitch, accidental-association and annotation-placement rows that reference the same ID. A head is never omitted because another phase lacked data, and a row is never duplicated. If a pitch result exists without a notehead, it still yields a note record with `null` notehead/coordinate fields rather than being dropped. Records are sorted deterministically in musical reading order: `system_id`, `staff_id`, `measure_index`, `center_x`, `center_y`, `notehead_id` (missing values last). Original page coordinates are copied unchanged; no rendering or image-space transform is applied.

**Pitch and accidental semantics:** `letter` is `PitchResult.step`, `pitch` is the supplied spelling, `midi` is the supplied MIDI number, and `natural_pitch`/`natural_midi` are copied only when Phase 06 preserved them (`null` otherwise). `explicit_accidental` and `effective_accidental` remain separate: the explicit value comes from Phase 06 or, when Phase 06 state was never applied, from an `AccidentalAssociation` whose status is `associated`; the effective value comes only from the Phase 06 result. The exporter never calls `apply_accidental_state`, so an accidental is never applied twice. `sounding_pitch` is the supplied `pitch` when Phase 06 state was applied (or when no sharp/flat needs applying); otherwise it is `null` rather than a guessed spelling. Unresolved/unsupported/invalid-geometry notes keep their record with `null` pitch fields and `pitch_status` preserved. `AccidentalAssociation` rows alone supply a written-symbol fallback but never trigger measure-state calculation.

**Summary rules:** `systems`, `staves`, `measures`, `noteheads` and `notehead_types` are derived from the exported page and note records. `measures` counts notated measures per system (the largest staff measure count in that system), not per-staff measure rows. `identified_pitches`, `unresolved_pitches` and `pitch_status_counts` reuse `pitch_result_summary`; accidental counters reuse `accidental_summary(detection, pitch_results)`, so `sounding_changed` reflects the supplied sounding results; annotation counters reuse `annotation_summary`. When a phase output was not supplied, its summary value is `null`, not a fabricated zero. `accidentals` is `null` when no accidental result was supplied; otherwise it is the model's `to_dict()` payload with glyphs sorted by `(staff_id, bbox)` and associations by `notehead_id`.

**Writing:** `export_annotation_json` creates parent directories, writes UTF-8 with `ensure_ascii=False`, two-space indentation and a trailing newline, and refuses an existing file unless `overwrite=True`. Writes are atomic: a temporary file in the destination directory is flushed/`fsync`ed and then `os.replace`d. Validate-before-write catches unknown schema versions, missing top-level keys, duplicate model IDs, malformed geometry, unknown pitch/annotation statuses, non-finite numbers and NumPy arrays. A directory output path raises `IsADirectoryError`; other failures raise `OSError` naming the path. NumPy scalars are converted to Python scalars. There is **no timestamp field** because the project has no established export-timestamp policy.

**Determinism:** fixed document construction order and canonical note/accidental ordering make byte-identical output for the same inputs, including reordered input sequences. `metadata.source` is stored verbatim (the demo passes the relative path `samples/score.png`).

### 3.28. `src/pipeline.py` — Phase 09

**Responsibility:** Run the completed phases in dependency order through one public function; it contains no recognition algorithm.

```python
from src import annotate_sheet_music

result = annotate_sheet_music(
    "samples/score.png",
    "output",                 # output DIRECTORY, not a filename
    config=None,              # optional DetectionConfig
    debug=False,
    font_path=None,
    leader_lines=None,
    overwrite=False,
)
# result.page, result.noteheads, result.pitch_results,
# result.accidental_results, result.annotation_placements
# result.annotated_image_path, result.json_path, result.debug_paths
```

**Execution order:** `preprocess_image` → `detect_staff_geometry` → `detect_clefs` → `detect_noteheads` (or `detect_noteheads_debug` when debug is enabled) → `identify_pitches` → `detect_accidentals` → `apply_accidental_state` → `plan_and_annotate` → `save_annotated_image` → `export_annotation_result` → optional debug artifacts.

**Return type:** `PipelineResult` stores the input/output paths, the mutated `PageGeometry` (with clefs and noteheads), the Phase 04 head list, Phase 06 sounding `PitchResult` list, the accidental result, Phase 07 placements, and a keyword-to-path debug map. Its `summary` property returns compact counts; it does not perform detection again.

**Files:** `annotated_score.png` and `notes.json` directly under `output_path`; debug mode writes `debug/binary.png`, `staff_geometry.png`, `clefs.png`, the seven Phase 04 notehead images, `pitches.png`/`pitches.json`/`pitches_report.txt`, `sounding_pitches.png`, `accidentals.png` and `annotations.json`.

**Validation and errors:** missing input → `FileNotFoundError`; unreadable/undecodable image → `ValueError`; blank page/no staff lines → `PipelineError`; malformed `DetectionConfig` → `TypeError` or `ValueError`; existing primary outputs → `FileExistsError` unless `overwrite=True`; output path is a file → `NotADirectoryError`; image/JSON write errors propagate as `OSError`. A page with staves but no notes is valid and exports zero note records. The pipeline never writes to the input path and refuses an output path that resolves to the input.

**CLI:** `main.py` uses argparse and only calls the public function. Common user errors print `error: ...` to stderr and return status 1 without a traceback. `--debug`, `--overwrite`, `--font`, `--leader-lines`, `--threshold`, and `--otsu` map to the API/config.

---

## 4. Implementation Status

Last verified 2026-11-14. **Actual pytest result: 676 collected, 675 passed, 1 xfailed (known same-x 0.5u chord limitation).**

| Phase | Feature | Status | Implementation details | Remaining issues |
| --- | --- | --- | --- | --- |
| 00 | Environment and structure | Done | Python 3.12.7 venv; `src/`, `tests/`, `samples/`, `output/`, `src/templates/`, `tools/`; five direct dependencies pinned; `.gitignore`; Git repository | `tests/conftest.py` is not required by the current suite |
| 01 | Image loading | Done | `load_image()` with BGR output and `FileNotFoundError` | No unit test |
| 01 | Grayscale conversion | Done | `to_grayscale()` | No unit test |
| 01 | Binarization | Done | Fixed inverse threshold 200 by default; Otsu optional | Otsu loses 18/50 lines on the sample; no unit tests for values/dimensions |
| 01 | Preprocess pipeline | Done | Returns original/grayscale/binary dict | No intermediate validation; no debug artifact saving in this module |
| 01 | Binary image export | Done | `save_binary_image()` writes `255 - binary`, creates dirs | Inversion only documented in code |
| 01 | Visualization | Done | Pipeline debug mode saves `debug/binary.png`; the CLI prints a compact summary | No interactive Matplotlib demo after Phase 09 |
| 01 | Tests | Partial | Line retention covered indirectly by Phase 02 sample test; synthetic fixture exists | Loading, invalid path, grayscale, pixel values, export, dimensions untested |
| 02 | Horizontal line detection | Done | Opening `1 × 0.25W`, CC width filter, collinear merge | Thresholds tuned on one sample |
| 02 | Staff space estimation | Done | Smallest recurring rounded gap, refined by median | Page-wide single `u`, not per staff |
| 02 | Staff and system grouping | Done | Gap ≤ 3.5u same staff; systems paired when gap < 9u; missing-line repair; 5-line window | Assumes two staves per system; only warns otherwise |
| 02 | Barlines | Done | Column coverage ≥ 0.85 over full system; fallback to cross-staff agreement | Relies on grand-staff barlines or both-staff agreement |
| 02 | Measures | Done | Boundaries from barlines; min width 1.5u; right-edge clamp 3u | Indices reset per system; no global measure numbering |
| 02 | Ledger lines | Done (heuristic) | Separate short-run pass; attached to nearest staff | 119 segments on the sample; no ground-truth validation |
| 02 | Geometry models | Done | `PageGeometry`, `SystemGeometry`, `StaffGeometry`, `Measure`, `HorizontalLine` | `clef*` fields were placeholders until Phase 03 |
| 02 | Visualization | Done | Color per system, barlines, ledger lines, measure numbers | Output: `output/debug/staff_geometry.png` |
| 02 | Tests | Done | 16 tests | No test for cross-staff fallback or single-staff warning |
| 03 | Clef region extraction | Done | `5u` start region, coverage-based line removal, vertical closing | Assumes clef within the first `4u` |
| 03 | Clef candidate filtering | Done | Width `0.6–4.5u`, height `2.2–9u`, leftmost start ≤ `4u` | Key signatures are not modeled; brace excluded by width |
| 03 | F-clef dot attachment | Done | Merges a vertically aligned dot pair separated by ~1u | Only when dots are separate components; merged dots need no action |
| 03 | Template matching | Done | Normalize to 64×64, NCC, score ≥ 0.25 and margin ≥ 0.10 | Absolute scores on the sample are 0.265–0.416; thresholds provisional |
| 03 | Prior fallback and conflict | Done | Prior only when evidence fails; `clef_conflict=True` on contradiction | A wrong prior fallback is indistinguishable from a correct one without templates |
| 03 | Debug visualization | Done | Search region, candidate box, label + confidence | `output/debug/clefs.png`; labels overlap in dense layouts |
| 03 | Tests | Done | 21 tests | No fixture with a real non-Segoe clef font; no mid-system clef change |
| 04 | Staff-band preprocessing | Done | Band copy `top - 4u`…`bottom + 4u`; separate line/stem/beam masks; row repair gated by horizontal run length so noteheads survive dense rows; row-limited restoration; original untouched | No explicit in-band system-number/brace mask |
| 04 | CC / contour / NCC channels | Done | Filled CC after cleanup, hollow contour hierarchy, multi-scale NCC (`0.9u/1.0u/1.1u`) | Absolute NCC scores are font-dependent |
| 04 | Fusion and evidence | Done | Independent `component_score`/`contour_score`/`template_score`; missing keys omitted; `source` vocabulary enforced | — |
| 04 | Filters and NMS | Done | Size/aspect/fill/ink/orientation/beam/fragment gates; anisotropic `0.45u × 0.35u` suppression plus a `0.60u × 0.70u` containment pass (`≥0.40`) that keeps independent-evidence chord seconds at `dy ≥ 0.40u` | Same-x 0.5u seconds still merge; some beam/text fragments survive |
| 04 | Association and ownership | Done | Band + lattice hard gates; near-tie body distance (`0.20u`) resolved by lattice then `staff_id`; measure assignment; sorted output | Default `0.3u` lattice tolerance is non-binding on an exact `0.5u` lattice |
| 04 | Visualization and demo | Done | Detailed `draw_noteheads` retained; clean `render_noteheads` (boxes/centres only, solid vs dashed, staff/system selection); seven debug PNGs plus page/staff/system clean PNGs; the Phase 09 pipeline runs it in sequence | Detailed labels overlap in dense layouts; clean view is the inspection path |
| 04 | Tests | Done | 169 tests (26 preprocessor + 106 detector + 37 independent evaluation); current full suite 676 collected, 675 passed, 1 xfailed known limitation | Same-x 0.5u chord seconds merge; page-wide hollow classification outside systems 1–2 is unvalidated |
| 04 | Evaluation workflow | Done | Independent one-to-one evaluator (3.5 px default, same-staff, greedy minimum distance); annotation schema/loader; `init`/`preview`/`annotate` tool; guarded evaluation CLI with JSON/text/overlay outputs | Interactive GUI needs a human session; only smoke-tested headlessly |
| 04 | Real-sample accuracy | Measured (systems 1–2) | Human annotation of staff IDs 1–4 complete (116 notes: 110 filled, 6 hollow). After Fix 5: detection/classification P 0.975 / R 1.000 / F1 0.987, filled F1 0.991, hollow F1 0.923, type errors 0. Page counts after Fix 5: 311 heads (290 filled, 21 hollow); after Fixes 6–7: 316 heads (294 filled, 22 hollow) | Only systems 1–5 are annotated; residual beam/stem FPs remain and page-wide hollow classification outside the annotated systems is unvalidated |
| 05 | Pitch mapping | Done | `classify_pitch` uses each staff's bottom line, `staff_space`, and detected clef; `identify_pitch`/`identify_pitches` add explicit statuses (`identified`/`unresolved`/`unsupported_clef`/`invalid_geometry`); strict clef validation; ambiguity/confidence/ledger flags | Phase 05 is natural-only; Phase 06 layers explicit accidentals on top. Key signatures are not modelled; real pitch accuracy unmeasured |
| 05 | MIDI and octave | Done | `midi_number(step, octave)` for naturals; diatonic index `% 7` / `// 7` handles B→C and negative indices; validated against C4=60, C5=72, G2=43 | `midi_number` is natural-only; Phase 06 applies the ±1 semitone shift in `apply_accidental_state` |
| 05 | Lattice tolerance | Done | `pitch_lattice_tolerance_u = 0.20`; farther centres become `unresolved` with centre, `vertical_error` and `normalized_error` preserved | Calibrated on annotations at `u = 6`; six annotated centres sit exactly at `0.25u` |
| 05 | Chords and ledger notes | Done | One result per notehead, matched by `staff_id`, order preserved; chord seconds at `0.5u` stay separate; ledger positions extrapolate from the bottom line without consulting `ledger_lines` | Same-`x` touching chord seconds still merge in Phase 04 detection |
| 05 | Pitch overlay and report | Done | `draw_pitch_labels` draws centres, pitch strings and status markers; `save_pitch_report` writes JSON + text; `main.py` emits `output/debug/pitches.png`, `pitches.json` and `pitches_report.txt` | Dense passages still crowd labels at `u = 6` |
| 05 | Demo integration | Done | `src.pipeline` calls `identify_pitches` after Phase 04; debug mode writes pitch overlay and report | The CLI prints aggregate identified/unresolved counts |
| 05 | Tests | Done | 247 tests (75 lattice + 119 status/API/overlay/integration + 53 pitch-validation workflow): mapping, statuses, chords, overlay, validation schema/selection, metric math, stale-file guard and CLI | No verified real-image pitch ground truth; 0/58 validation entries reviewed |
| 05 | Manual pitch validation | Tooling ready, accuracy pending | 58-entry deterministic set with blank expected pitches; `show` crops unmodified score; `record`/`finish` require a human; `evaluate_pitches.py` refuses pending files (exit 2) | A human must review all 58 entries before accuracy exists; labels still crowd dense passages |
| 06 | Accidental detection | Done | `accidental_detector.py`: local glyph extraction, 64×64 font+geometric template banks, NCC score/margin gates, nearest-right association with chord ambiguity, `(staff_id, measure_index, letter)` state across octaves, explicit/effective reporting, MIDI shift, overlay and summary | Real sample is smoke-only (4/26 classified); no key signatures; no real accidental accuracy |
| 06 | Accidental tests | Done | 74 tests (candidate/classification, association, measure state, fixture/regression/smoke); Phase 06 suite at the time was 557 collected | Synthetic `u = 16` fixture; tight spacing only down to `1.1u`; real sample has no exhaustive inventory |
| 07 | Note annotation | Done | `annotator.py`: Pillow labels, effective-accidental formatting, per-staff `u` scaling, halo, deterministic candidate search, clamping, `placed`/`displaced`/`least_obstructive` statuses, debug table, save helpers; called by the pipeline | 7/309 real-sample labels are `least_obstructive`; no human readability score |
| 07 | Annotation tests | Done | 56 tests: basic rendering, grayscale/BGR/BGRA, accidentals/no double application, all image edges, adjacent/same-x/dense collisions, determinism, unresolved/empty/invalid inputs, missing geometry, bad fonts, file output and real-sample contract | Synthetic labels plus one real-sample contract smoke check; not a real-image readability measurement |
| 08 | JSON export | Done | `exporter.py`: schema version 1, metadata/summary/systems/staves/notes/accidentals, one record per notehead, explicit vs effective accidentals, unresolved notes preserved, atomic UTF-8 writer, deterministic ordering, NumPy-safe validation, model `to_dict()` reuse; called by the pipeline | No timestamp field; no musical accuracy claim from serialization |
| 08 | Exporter tests | Done | 25 tests: minimal/multi-system/multi-measure, filled/hollow, identified/unresolved, sharp/flat/natural, explicit vs effective, annotation statuses, coordinates, empties, Unicode, strict JSON, determinism, directories, invalid input, write failure, NumPy, one-record-per-head and model compatibility | Synthetic models plus one real-sample contract smoke check; no accuracy measurement |
| 09 | Main integration | Done | `src/pipeline.py` public `annotate_sheet_music()` + `PipelineResult`; Phase 01→08 order; annotated image and JSON; optional debug, config, font and leader lines; `main.py` argparse CLI with clear errors; 22 tests | No pitch/accidental accuracy claim |
| 10 | QA and optimization | Done | 16 edge-case tests; full suite 675 passed / 1 xfailed; audit and fixes documented; CLI 22.03 s → 6.05 s with byte-identical artifacts | Pitch/accidental accuracy remains pending human ground truth |
| 11 | Documentation & finalization | Done | `README.md`, synchronized `PROJECT_CONTEXT.md`/`to-do.md`/`PHASE11_REPORT.md`, five direct dependency pins, clean-environment install and verification | Musical-accuracy validation remains pending human review |

---

## 5. Technical Decisions and Algorithms

### 5.1. Image Loading and Validation

- **Chosen:** `cv2.imread` in BGR, `None` check, raise `FileNotFoundError` with the path.
- **Why:** OpenCV is the pipeline's core library; failing early with a clear message avoids downstream `None` errors.
- **Trade-off:** Does not distinguish missing file from unreadable/corrupt file.

### 5.2. Grayscale Conversion

- **Chosen:** `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`.
- **Why:** Required before thresholding; standard luminance conversion preserves antialiased glyph edges.
- **Trade-off:** None significant for this scope.

### 5.3. Binarization: Fixed Threshold vs Otsu

- **Chosen:** Fixed inverse threshold at 200 by default; Otsu available via `use_otsu=True`.
- **Why:** Measured on `samples/score.png`, Otsu selects 131 and classifies faint gray staff lines (~190) as background, leaving only **32 of 50** lines. A fixed threshold at 200 recovers **50 of 50**.
- **Trade-off:** A fixed threshold is less adaptive than Otsu across images with different exposure. The threshold is a parameter, not yet wired through `DetectionConfig`.
- **Rejected:** 3× upscaling before thresholding — it reduced line detection to 47/50.

### 5.4. Foreground/Background Pixel Convention

- **Chosen:** In-memory binary uses `255 = ink/foreground`, `0 = background`.
- **Why:** Makes morphology and coverage measurements direct (`binary > 0`).
- **Trade-off:** `save_binary_image()` writes `255 - binary` so the saved PNG has a white background for human inspection. The in-memory and on-disk conventions differ; this is a common source of confusion.

### 5.5. Morphological Staff-Line Detection

- **Chosen:** `cv2.morphologyEx(..., MORPH_OPEN, kernel=(0.25·W, 1))`, then connected components wider than `0.30·W`, then collinear merge (y within 1.5 px, horizontal gap ≤ 0.01·W).
- **Why:** Staff lines are long horizontal runs; opening with a very wide kernel removes noteheads, stems, text and beams. Component width filtering removes remaining short symbols.
- **Trade-off:** Kernel width is relative to page width, so a page with very short staves or a crop may miss lines. Ledger lines are intentionally excluded by the width filter and detected separately.

### 5.6. Staff Space Estimation

- **Chosen:** Round all line gaps to integers, take the smallest gap value that occurs at least twice, then use the median of gaps within ±40% of that value.
- **Why:** Within-staff gaps are the most frequent small distance. Larger gaps (6.5u staff pair, 11u system break) are integer multiples and do not win the recurrence test.
- **Trade-off:** One page-wide `u`; a score with genuinely different staff sizes on the same page is not supported. Missing lines can bias the estimate.

### 5.7. Staff and System Grouping

- **Chosen:** Sequential clustering by gap:
  - gap ≤ 3.5u → same staff
  - gap ≥ 3.5u and < 9u → next staff (paired into a system)
  - gap ≥ 9u → new system
- **Missing-line repair:** insert lines where a gap is an integer multiple of `u`; trim extras by selecting the 5-line window with the lowest gap standard deviation.
- **Why:** Derived from the sample: intra-staff gap 1u, staff-pair gap 6.5u, system gap 11u. The 5-line lattice handles faded or broken lines.
- **Trade-off:** Two consecutive missing lines can be reconstructed in the wrong place. A system with 3 staves (e.g. organ) is not modeled; it will warn rather than fail.

### 5.8. Music Spacing Achieved on the Sample

- `u` = 6 px.
- Treble→Bass gap = 39 px = 6.5u.
- System→System gap = 66 px = 11u.
- Result: 50 lines → 10 staves → 5 systems.
- Measures per system: `[3, 6, 5, 5, 5]` = 24, matching the printed system numbers 1/4/10/15/20.

### 5.9. Barline Detection by Column Coverage

- **Chosen:** For each system, compute the fraction of foreground pixels in each column between the top and bottom staff lines. Columns with coverage ≥ 0.85 are barlines. Clusters of adjacent columns are merged; width must be ≤ 1.5u.
- **Fallback:** If fewer than two system-wide barlines are found, detect per staff and keep only x positions present on both staves (tolerance 1.5u).
- **Why:** A grand-staff barline inks nearly the full system height (≈14.5u), so coverage is close to 1.0. Stems are ≈3.5–4u and cannot cover the whole band. The fallback handles editions that draw separate barlines per staff.
- **Critical fix:** The fallback is **not merged** into the primary result. Piano hands often align stems vertically, which previously created false barlines and inflated measure counts from 6 to 8 on system 2.
- **Trade-off:** If a score uses separate per-staff barlines and the two hands happen to align stems, the fallback can still produce false positives.

### 5.10. Measure Segmentation

- **Chosen:** Build boundaries from the staff left edge, interior barlines and the right edge. Ignore boundaries closer than 1.5u to an edge or to the previous boundary. Number left to right starting at 1.
- **Right-edge clamp:** If the last barline is within 3u of the staff-line end, use it as the true right boundary.
- **Why:** The sample prints a courtesy time signature after the final barline, so the staff lines extend past the music. Without the clamp, system 2 gained an extra measure.
- **Trade-off:** A genuinely narrow final measure (<3u) would be merged into the previous one; not observed in practice.

### 5.11. Ledger-Line Detection (Heuristic)

- **Chosen:** Separate morphological pass with a `2u` horizontal kernel. Keep runs with width 1.8u–4.5u, thickness ≤ 0.35u, and distance ≥ 0.9u from any staff line. Attach to the nearest staff within 3.5u above/below.
- **Why:** Ledger lines are short, thin horizontal runs outside the staff; the staff-line pass excludes them by width.
- **Verified result:** 119 segments on the sample, mostly above staff lines where the melody has high notes.
- **Limitations:** Beams can satisfy the shape filters; no ground truth exists; the result is informational only and is **not yet consumed** by any later phase. Pitch mapping in D9 derives pitch from y-position and does not require this list.

### 5.12. Shared Geometry Configuration

- **Chosen:** A frozen `DetectionConfig` dataclass with a module-level `DEFAULT_CONFIG`; every public detection function accepts `config=...`.
- **Why:** Keeps thresholds inspectable and overridable in tests without globals.
- **Trade-off:** `threshold` and `use_otsu` are currently dead fields, duplicating the defaults inside `image_processor.py`.

### 5.13. Clef Templates and Scale Normalization

- **Chosen:** Two fixed PNG templates (`src/templates/clef_treble.png`, `clef_bass.png`) rendered from Segoe UI Symbol by `tools/generate_clef_templates.py`. Every candidate glyph and every template is normalized to a 64×64 canvas: crop to the ink box, scale the longer side to 56 px with the aspect ratio preserved, center it.
- **Why:** Clef size scales with `u`, so raw-pixel matching would need a new template per resolution. Normalization makes the two shipped templates valid at any scale. The templates are independent of `samples/score.png`, so the real-sample test is not circular.
- **Template provenance:** Segoe UI Symbol was verified to contain U+1D11E and U+1D122 (Arial, Calibri and DejaVu Sans do not). The generator refuses to write a template when the font lacks the glyph and suggests Bravura.
- **Trade-off:** Font differences reduce the absolute NCC score on the sample to 0.265–0.416. The margin between classes, not the absolute score, is the reliable signal. Templates are binary ink masks, so antialiasing detail is discarded.

### 5.14. Staff-Line Removal for Clef Segmentation

- **Chosen:** Inside the clef search region, a row is erased when it is within `0.6u` of a known `line_y` **and** its ink covers ≥ 55% of the region. The erased glyph is then reconnected with a vertical closing whose kernel is `max(3, round(0.3u) | 1)`.
- **Why:** Staff lines connect the clef to the brace and time signature into one component. Removing them is required before connected-component analysis. Removing a fixed number of rows failed: staff lines are 1–3 px thick depending on rendering, and a 3-row removal at `u = 16` split the clef into strips that a 3 px closing could not bridge.
- **Trade-off:** The coverage assumption only holds inside this small region. Aggressive removal can still clip thin glyph strokes; the closing repairs 1–3 px gaps.

### 5.15. Clef Classification: Score, Margin, and Shape

- **Chosen:** `cv2.matchTemplate(..., TM_CCOEFF_NORMED)` on the normalized glyph. Accept when the best score ≥ 0.25, the lead over the other clef ≥ 0.10, **and** the glyph height is plausible (G clef ≥ 4u, F clef ≤ 4u).
- **Why:** NCC is invariant to brightness/contrast and directly measures shape agreement. A margin requirement protects against a template that happens to score moderately on both classes. The height check rejects confident but musically impossible matches (e.g. a 2.5u-tall bar scoring as a treble clef).
- **Measured separation on `samples/score.png`:**

| Class | Chosen template | Other template | Margin |
| --- | --- | --- | --- |
| Treble (5 staves) | 0.396 – 0.416 | 0.063 – 0.078 | ≈ 0.33 |
| Bass (5 staves) | 0.265 – 0.317 | 0.136 – 0.146 | ≈ 0.12 |

- **Trade-off:** Thresholds are provisional; the lowest bass score (0.265) is close to the 0.25 floor. Both values are configurable and validated by tests, including an ambiguity test that forces the fallback path.

### 5.16. F-Clef Dot Attachment

- **Chosen:** Small components immediately right of the selected glyph are merged **only** when two of them form a vertically aligned pair separated by 0.5–1.6u, with similar areas.
- **Why:** The F-clef symbol includes two dots. At some resolutions they are separate components and would otherwise be filtered out by the minimum-size rule, making the bass glyph look like a bare curl. Requiring the pair prevents absorbing fragments of the time signature, which sit further right and are separated by ≈2u.
- **Verified:** On the synthetic fixture (`u = 16`) the dots are separate and attachment lifts the bass score from 0.21 to 0.87. On the real sample (`u = 6`) the dots are already connected, so the step is a no-op.

### 5.17. Prior Fallback and Conflict Flagging

- **Chosen:** The piano prior (upper → treble, lower → bass) is used only when a candidate is missing, the match is ambiguous, or the shape check fails. A confident template result is always kept; if it contradicts the prior, `StaffGeometry.clef_conflict` is set and a `RuntimeWarning` is emitted. A single staff has no prior and becomes `"unresolved"`.
- **Why:** This satisfies the requirement never to assume the upper staff is treble. The prior breaks ties in degenerate cases, while conflicts remain visible instead of being silently “corrected”. `clef_source` records only the origin (`"template"`, `"prior"`, `"unresolved"`); conflict state lives in its own boolean.
- **Trade-off:** If template matching fails on a non-standard layout, the prior can still produce a wrong but unflagged result; a prior fallback is indistinguishable from a correct prior without external ground truth.

### 5.18. Phase 04 Hybrid Detection: Three Complementary Channels

- **Chosen:** fuse (a) connected components after line/stem suppression, (b) contour hierarchy with a child-hole test, and (c) multi-scale normalized cross-correlation with filled/hollow templates at `0.9u`, `1.0u`, `1.1u`.
- **Why:** At `u = 6 px` a head is about 8 × 6 px. Staff lines cut it, stems/beams attach to it, and hollow rings can split. No single cue is reliable: CC gives exact filled boxes, hierarchy proves hollow rings, and NCC survives fragmentation and attachment. Fusion makes the decision robust while keeping each channel's score independently inspectable.
- **Trade-off:** More candidate proposals and more tuning parameters. Absolute NCC scores are lower on real scans because the templates come from a different font; classification therefore uses channel agreement and shape gates, not the template score alone.

### 5.19. Evidence Preservation and `source` Semantics

- **Chosen:** store `component_score`, `contour_score` and `template_score` only when that channel proposed. A missing channel is **omitted**, never written as `0.0`. `source` is `"component"`, `"contour"`, `"template"` or `"fused"` and describes support only.
- **Why:** Zero-filling would silently turn “no opinion” into “strong disagreement” and make debugging or later re-scoring misleading. Keeping evidence independent lets Phase 05/06 and tests reason about which cue found a head.
- **Trade-off:** Consumers must use `.get()` or key-presence checks rather than assume all three keys exist.

### 5.20. Anisotropic NMS and Chord Policy

- **Chosen:** a two-pass NMS. Pass 1 suppresses only when `|dx| ≤ 0.45u` **and** `|dy| ≤ 0.35u`. Pass 2 examines a wider `0.60u × 0.70u` window. A pair at chord depth (`dy ≥ 0.40u`, `dx ≤ 0.45u`) is kept when **both** candidates carry independent (component/contour) evidence; otherwise bbox containment `≥ 0.40` suppresses the weaker candidate as a drifted duplicate. The chord exemption is evaluated before the containment rejection so a fused/fused chord second is never hidden behind overlapping boxes. Pass 2 iterates in pass-1 channel-richness order so a fused/contour candidate wins over a lone template duplicate.
- **Why:** Chord seconds differ by `0.5u` vertically and their boxes overlap by design. A circular or x-only radius would collapse them into one head. Drifted template matches on the same head can sit outside the tight pass-1 box while still overlapping heavily; a lone template window is exactly the artifact this pass must remove, whereas two independently evidenced candidates at chord depth are distinct heads.
- **Verified:** the reordered exemption changes no real-sample output (398 heads before and after) because every high-`dy` suppression on `samples/score.png` is a template-only window against a fused head, never fused/fused. The regression test uses two fused candidates with 0.53 bbox containment at `dy = 0.5u`; it fails if the exemption is moved back after the containment check.
- **Trade-off:** When two heads physically overlap in ink, the shared component may still merge before NMS sees two candidates; the row-projection splitter only recovers a clean two-lobe profile. A low-containment fragment that straddles two glyphs can still survive (one such hollow false positive remains on the sample).

### 5.21. Staff Association and Deterministic Ownership

- **Chosen:** both gates are mandatory: the centre must lie in `[staff.top - 4u, staff.bottom + 4u]` **and** satisfy `|y - (top + k·u/2)| ≤ 0.3u`. Among passing staves, find the minimum body distance `d_body`; any staff within `notehead_owner_tie_u = 0.20u` of that minimum is tied. Among tied staves, a detected ledger segment of that staff that spans the centre and lies within `notehead_owner_ledger_tolerance_u = 0.25u` in y wins the tie (Fix 6); members of a vertically aligned chord keep the old order. The remaining order is lattice error, then lower `staff_id`, and the head is written to exactly one staff.
- **Why:** The ±4u bands overlap by construction, so proximity alone is ambiguous. The lattice check rejects text/rests that happen to fall in the band. Integer bbox centres carry ±1 px quantisation, so a 1-px body-distance difference between adjacent staves is not evidence of ownership; the tie tolerance lets the musical lattice decide, and the staff-id rule keeps the result stable across runs. This is a local quantisation allowance, not a global relaxation of ownership.
- **Verified on GT[61]:** the hollow top note of the staff-3/staff-4 ledger chord sits at `y = 308.5` with the ownership boundary at `y = 309.0`. Its detected centre `(240.5, 309.5)` is 20 px below staff 3 and 19 px above staff 4, but both have the same lattice error, so the tie rule returns staff 3 as required by the human annotation.
- **Caveat:** on an exact `0.5u` lattice the maximum distance to a node is `0.25u`, so the default `0.3u` tolerance cannot reject an off-by-one-grid answer. The gate is still implemented and is exercised by a stricter-tolerance test.

### 5.22. Notehead Debug and Clean Images

- **Chosen:** keep the seven detailed debug PNGs (`notehead_band.png`, `notehead_line_mask.png`, `notehead_suppressed.png`, `notehead_restored.png`, `notehead_candidates.png`, `notehead_detected.png`, `notehead_rejected.png`) and add a clean set: `output/clean/notehead_clean_page.png`, `notehead_clean_staff_01..10.png`, and `notehead_clean_system_01..05.png`.
- **Why:** The first four prove preprocessing behaviour; the next three separate raw proposals, accepted heads and rejection reasons. At `u = 6 px`, labels in the detailed views overlap badly, so the clean view (bounding boxes and centres only, solid green for filled, dashed blue for hollow) is the practical inspection path. Per-staff/system files make it possible to review one line at a time.
- **Trade-off:** More output files per run. The clean view deliberately omits evidence and rejection reasons; the detailed view remains the diagnostic source.

### 5.23. Phase 04 Audit and Hardening (2026-11-11)

- **Scope:** audit the detector on `samples/score.png` before trusting its output, then fix only defects confirmed by high-zoom crops and per-stage measurements. Phase 05 was not started.
- **Confirmed root causes and fixes:**
  1. **All size-valid hollow contours were rejected.** The ring fill was measured on the raw contour bbox, which contains almost only stroke; 14/14 size-valid rings failed the `≤0.62` bound. Fix: measure on a 1-px-padded bbox and use `notehead_hollow_ring_max_fill = 0.55`. Three contour hollow proposals now survive; genuine hollows with `raw fill > 0.55` were measured below `0.55` after padding.
  2. **Fusion forced `filled` whenever a component proposal existed.** A hollow template can score higher on a ring whose hole was filled by staff-line removal. Fix: contour evidence wins as hollow; when both template class scores exist, the higher score wins; otherwise the lone class, or a filled component, wins. Bbox choice remains independent of the class decision.
  3. **Template-only stem/flag fragments were accepted.** A template window can lock onto a narrow/tall component while the window is mostly blank. Fix: reject a template-only candidate when the underlying component is tall (`>2.0u`) with window fill `<0.35`, or narrow (`<0.75u`), at least head-high (`>1.0u`), with fill `<0.30`.
  4. **Drifted duplicate matches survived NMS.** Two template scales could match one head at slightly different centres. Fix: the containment-based pass 2 described in 5.20.
  5. **The detailed overlay was too cluttered to audit.** Fix: add `render_noteheads` and `save_notehead_clean_set` without changing `draw_noteheads`.
- **Measured effect:** proposals `1906 → 1909` (the added three are contour rings), fused `584 → 584`, filter accepted `480 → 474` (rejected `104 → 110`), NMS accepted `442 → 398` (duplicate rejects `38 → 76`), association `442 → 398`. Final hollows `13 → 11`; visual review now finds 10 genuine hollows and 1 false, versus 7 genuine and 6 false before the fixes.
- **Bass-staff question:** the earlier "all five bass staves have zero hollow heads" result was wrong. Bass staves 4, 6 and 8 each contain one visually confirmed hollow head `(240,311)`, `(263,463)` and `(621.5,634)`. Bass staves 2 and 10 contain no detected hollow head in this image; their scans show none at the detector's scale. This was verified from high-zoom crops, not by lowering thresholds.
- **Residual limitations:** one false hollow remains at `(218,727)` (a template window straddling a flag/stem fragment and the upper-right edge of a filled head; its inner-background and ring-like score match a genuine tiny hollow, so no non-overfitting gate was added). Beam-line false positives remain around staff 7 `(349–362, 591/595)` and staff 8 `(81/84/87, 665)`, `(131/135/138, 669)`, `(153/156/159, 665)`. They are documented, not hidden.
- **Ground truth:** the controlled synthetic evaluation (14/14) remains a fixture check, not real accuracy. Real-image metrics were later measured on systems 1–2 against a human annotation file; see 5.26/5.27.

### 5.24. Phase 04 Step 5: Testing and Regression (2026-11-11)

- **Baseline:** before Step 5, `pytest -v` collected 104 items: 104 passed, 0 failed, 0 skipped, 0 errors. No correctness-relevant warnings.
- **Bug found and fixed (validated by measurement):** two filled heads stacked a third apart (`1u`, same `x`) were both lost. Staff lines join them into a tall run; the stem mask treated the shared ~0.81u-wide vertical run as a stem and erased the chord centre. Real stems measure ≤0.33u wide and fixture stems 0.19u. `notehead_stem_max_width_u` was tightened from `0.8` to `0.5`; the 1u chord now yields two heads and the real sample is unchanged at 398. The regression test (`test_stacked_third_is_detected_as_two_heads`) fails with 0 detections when the old value is restored.
- **Containment ordering corrected:** the chord-second exemption in pass 2 was originally unreachable because it sat after the `duplicate_containment ≥ 0.40` rejection. It now runs first and requires independent evidence on both sides. This is a defensive correctness fix; it leaves the real sample at 398 because all high-`dy` real suppressions are template-only duplicates.
- **Tests added:** 23 new items in `tests/test_notehead_detector.py` (46 → 69): hollow in space/on line/with stem/broken contour, hollow ring accepted by filters, fused chord-second preservation, template duplicate suppression at chord depth, displaced chord second, same-x 0.5u known limitation (`xfail(strict=True)`), stacked third, clef rejection after Phase 03, text/stem-only/beam-only/empty-staff negatives, measure boundaries and outside rejection, overlapping-band single ownership, exactly-one-staff ownership, deterministic sort, inclusive bbox, `to_dict` rounding/evidence omission, fusion filled precedence, `u = 6` filled heads, and clipped top band.
- **Final result:** 127 collected, 126 passed, 1 xfailed (the documented same-x 0.5u limitation), 0 failed, 0 skipped, 0 errors.
- **Real-sample pipeline:** `main.py` still reports 5 systems, 10 staves, 50 lines, 5 treble + 5 bass clefs; Phase 04 reports 398 heads (387 filled, 11 hollow), sources `component=1, fused=300, template=97`, and writes all seven debug PNGs plus the clean page/staff/system set.
- **Regression status:** the historical 442/429/13 and `fused=282/template=159` baseline predates the audit fixes and is intentionally not reproduced. The justified result at this audit stage was 398/387/11 with `fused=300/template=97`; Fix 1–5 later moved it to 311/290/21 (see §5.31).
- **Ground truth (as of Step 5):** no completed manual annotation dataset existed at that time. Step 6 built the workflow, and a human later completed the systems 1–2 annotation file, so real metrics now exist; see 5.27.

### 5.25. Phase 04 Step 6: Real-Image Ground-Truth Workflow (2026-11-11)

- **Scope:** build a reproducible manual-annotation and evaluation workflow for two complete systems of `samples/score.png` (both staves each). No detection algorithm, threshold or public detector API was changed. No ground truth was generated from predictions.
- **Annotation format:** versioned JSON (`schema_version = 1`) with `status`, `image`, image dimensions, `coordinate_system`, `scope_systems`, optional `annotator`/`annotated_at`, and `notes[]`. Each note stores `system_id`, `staff_id`, `center_x`, `center_y`, `notehead_type` (`filled`/`hollow`) and an optional `comment`. Coordinates are notehead centres in original-page pixels (origin top-left, y down), never cropped-staff coordinates.
- **Status policy:** `pending_manual_annotation`, `draft` or `complete`. Only a `complete`, non-empty set is evaluated. The loader rejects malformed keys, unknown types/statuses, unsupported schema versions, notes outside `scope_systems`, duplicate locations on one staff, one staff assigned to two systems, and centres outside declared image bounds.
- **Annotation file:** shipped by `init` as an empty `pending_manual_annotation` template; a human then annotated both systems by hand (`status="complete"`, 116 notes: 110 filled, 6 hollow, covering staff IDs 1–4). Nothing was generated from predictions. The format and workflow are documented in `tests/ground_truth/README.md`.
- **Annotation workflow:** `tools/annotate_noteheads.py init` writes the template without overwriting existing work; `preview` writes `output/annotation/annotation_reference.png` plus `annotation_system_01.png`/`annotation_system_02.png` at 4× with staff/system boundaries and a pixel grid; `annotate` opens the original image in Matplotlib with Phase 02 overlays. Left click adds, right click deletes the nearest, `f`/`h` selects the type, `u` undoes, wheel zooms, arrows pan, `0`/`1`/`2` focus, `s` saves a draft, `c` marks complete and `q` saves and closes. Clicks are stored as page coordinates.
- **Staff ownership during annotation:** the tool uses only Phase 02 geometry and replicates the detector's geometric rule — band distance, half-space lattice error, then `staff_id`. It never calls `detect_noteheads`, so annotations remain independent of predictions.
- **Complete-file guard:** `c` requires at least one annotation on every staff in `scope_systems`. This prevents an accidentally partial file from being treated as verified.
- **Evaluator:** `src/notehead_evaluation.py` does not import the detector. It accepts any objects exposing `center_x`, `center_y`, `staff_id`, `notehead_type`. Matching is one-to-one by centre distance, restricted to the same `staff_id`; all candidates within tolerance are sorted by `(distance, ground_truth_index, prediction_index)` and consumed greedily. Default tolerance is **3.5 px**, configurable. Matching ignores type.
- **Metrics:** detection counts any location match as TP, unmatched predictions as FP and unmatched annotations as FN. Classification counts only same-type matches as TP, so a type mismatch contributes both FP and FN and is listed as a type error. Per-type metrics use same-type matches as TP, predictions of that type as the FP denominator and annotations of that type as the FN denominator. Precision/recall/F1 return `0.0` on a zero denominator.
- **Reports:** matched pairs with distances and types, mean/max distance, type errors, false-positive locations and missed-GT locations. The CLI writes JSON, text and an overlay PNG with GT circles, match lines, red FP crosses, orange missed crosses and yellow type-error rings.
- **Pending behaviour:** `tools/evaluate_noteheads.py` checks status before detection and prints an explicit PENDING report (exit code 2). It does not produce metrics or an overlay for an empty/draft file.
- **Tests:** `tests/test_notehead_evaluation.py` adds 37 independent tests covering exact/within/outside tolerance, the inclusive boundary, configurable tolerance, duplicate predictions, multiple possible matches, one-to-one reuse, deterministic equal-distance ties, different staff IDs, type mismatch, per-type metrics, empty GT/predictions, zero-denominator edge cases, contract validation (including the public `Notehead`), JSON round-trip/readiness and malformed annotation documents.
- **Test result (at Step 6):** 164 collected, 163 passed, 1 xfailed (the pre-existing same-x 0.5u chord limitation), 0 failed/skipped/errors. The GUI was smoke-tested headlessly through its edit/save/complete-guard methods; a human GUI session has not been recorded.
- **Complete-file CLI smoke test:** a temporary, independently generated synthetic fixture with four notes (two filled, two hollow) produced TP=4, FP=0, FN=0, precision/recall/F1=1.000, and the JSON, text and overlay files were written correctly. This validates the reporting path only; it is not real-image accuracy.
- **Real evaluation status:** **completed** for systems 1–2 after the human annotation; the pre-fix baseline and the post-Fix-1 metrics are recorded in 5.27 and in `output/evaluation/`. No threshold was tuned against the annotation set.
- **Step 6 execution check (2026-11-11, later superseded):** at the time of the check the file was still the empty `pending_manual_annotation` template and the evaluator was deliberately not run. It was subsequently filled by a human and evaluated; see 5.27.

### 5.26. Phase 05: Pitch Identification (2026-11-11)
- **Model:** a diatonic index with `C0 = 0`, `D0 = 1`, … `B0 = 6`, `C1 = 7`, … . The bottom staff line is the reference: treble `E4 = 30`, bass `G2 = 18`.
- **Geometry:** `offset_steps = (bottom_line_y - center_y) / (staff_space / 2)`. The rounded position is `floor(offset_steps + 0.5)`; index = reference + position. Letter is `"CDEFGAB"[index % 7]`; octave is `index // 7` (floor division gives correct negative indices).
- **Clef source:** `StaffGeometry.clef`, filled by Phase 03. The code does **not** use `position` (`upper`/`lower`) as a clef prior. Missing or unsupported clefs raise `ValueError` unless an explicit `clef=` is supplied. This is stricter than the D10 prior fallback and avoids silently mis-pitching an unusual score.
- **Above/below staff:** the lattice is uniform, so one and two ledger lines above/below are ordinary positions. `NotePitch.ledger_lines` reports how many ledger lines the position needs (`0` inside the staff or in the adjacent space).
- **Rounding and ambiguity:** `residual_steps = |offset - rounded|`. A residual above `pitch_ambiguity_threshold_steps` (default `0.30`) marks the result `ambiguous`; confidence is `max(0, 1 - residual / 0.5)`. The pitch is still returned, so downstream stages always receive a value, but ambiguous notes are visible in `NotePitch.ambiguous` and the demo summary. Exact half-step ties round upward and are flagged (confidence `0.0`).
- **Validation:** staff geometry must have at least two finite, strictly increasing line coordinates and a positive finite `staff_space`; noteheads must expose the required fields and match the staff's `staff_id` and `system_id`.
- **Demo output:** `main.py` called `map_page_pitches(page)` after Phase 04 and printed the pitch count, ambiguous/ledger counts, clef and letter distributions, octave range, mean confidence and ten sample records. At delivery it drew no pitch overlay; §5.36 adds the status-aware API and `output/debug/pitches.png`.
- **Real-sample result (at Phase 05 delivery):** 398 pitches were produced from the then-398 detected heads; clef split 150 treble / 248 bass, 151 ambiguous, 140 ledger-line notes, octaves 1–6. Fixes 1–5 later changed the page-wide count to 311 heads and 311 pitches (150 treble / 161 bass, 96 ambiguous, 94 ledger-line); see §5.31 and §11.4. These are geometry outputs, **not accuracy measurements**; no manual pitch ground truth exists.
- **Tests:** `tests/test_pitch_mapper.py` adds 75 tests (see 3.19). Full suite at that delivery was 239 collected, 238 passed, 1 xfailed known limitation; the current suite is 676 collected / 675 passed / 1 xfailed (see §7.4).
- **Limitations:** Phase 05 itself remains natural-only (explicit accidentals are layered on by Phase 06's separate API), key signatures are not modelled, there is no duration/voice logic, and there is no real-image pitch accuracy claim. At `u = 6 px` a 1 px centre error is 0.33 step, so honest ambiguity flagging is important; the high real-sample ambiguous count reflects that, not a detection failure.

### 5.27. Phase 04 Real-Image Error Analysis and Fix 1 (2026-11-11)

- **Annotation used:** `tests/ground_truth/score_systems_1_2.json`, human-completed, `status="complete"`, 116 notes (110 filled, 6 hollow) covering staff IDs 1–4. It was **not** modified by this work, and no ground truth was taken from predictions.
- **Pre-fix baseline:** 138 predictions in scope (136 filled, 2 hollow). Detection TP 106 / FP 32 / FN 10 → P 0.768, R 0.914, F1 0.835. Classification F1 0.819. Filled F1 0.837. Hollow F1 0.250 (TP 1, FP 1, FN 5). Mean matched centre distance 1.28 px.
- **Error analysis:** `output/evaluation/score_systems_1_2_error_analysis.md` (with evidence crops in `output/evaluation/crops/`) classifies every error by pixel-level instrumentation: **C1** line-mask row erasure (7 filled FN on staff 1), **C2** hollow chord on ledger lines at x ≈ 240 (3 FN and 2 type errors), **C3** slanted beam wedges (25 of 32 FP), plus 3 text/numeral FP and 1 ambiguity flagged for human review.
- **Fix 1 (this change) — root cause:** `build_line_mask` wrote `mask[neighbour, :] = 255`, erasing whole rows near a staff line. In the dense 16th-note passage of staff 1, rows 119–123 reach 35–45 % ink coverage, so the `≥ 0.30` repair gate masked rows 119–124 across the full band width and deleted six heads before any channel saw them (0 ink pixels left in `StaffBand.restored`), with a seventh surviving only as two 2-row fragments.
- **Fix 1 — implementation:** the row repair is now gated per pixel by horizontal run length (`_horizontal_run_lengths`; threshold `notehead_line_kernel_u · u`, the same length scale used to detect a line). A staff line or beam is a long run and is still masked; a compact notehead is not and survives. The ledger block, `build_stem_mask`, `build_beam_mask`, `restore_notehead_ink` and every detector gate are untouched, as are all thresholds and the evaluation tolerance.
- **Post-fix metrics:** 151 predictions in scope (149 filled, 2 hollow). Detection TP 113 / FP 38 / FN 3 → P 0.748, R 0.974, F1 0.846. Classification F1 0.831. Filled F1 0.849 (TP 110, FP 39, FN 0). Hollow F1 0.250 (unchanged). Mean matched centre distance 1.247 px.
- **Delta (measured, not estimated):** +7 TP, −7 FN (all seven staff-1 filled misses recovered; filled FN is now 0), +6 FP, 0 FP removed. Six new FPs are new detections, not shifts of recovered notes, and visual inspection at 10× shows all six sit on the thick slanted 16th-note beams of staff 1 at `(199.0, 122.0)`, `(220.5, 124.5)`, `(233.0, 126.0)`, `(380.0, 122.0)`, `(401.5, 124.5)`, `(413.0, 126.0)` (18–23 px from the nearest annotated head). Detection precision −0.020, recall +0.060, F1 +0.011; classification F1 +0.012.
- **Remaining errors after Fix 1:** 3 hollow ledger-line FN (240.0, 308.5), (241.0, 315.0), (241.0, 322.0); 2 type errors; 38 FP. Beam-wedge rejection (C3), text/time-signature filtering and hollow/ledger line-awareness are deliberately **out of scope** for Fix 1. Fix 2 later removed 7 of those 38 FPs; see 5.28.
- **Tests:** 5 new regressions in `tests/test_notehead_preprocessor.py` (26 tests total) using independent drawn fixtures: a filled head on a line keeps its off-line ink, beamed heads survive a high-coverage row, a hollow ring crossed by a line keeps its arcs and its hole, plain staff rows are still cleared, and the synthetic fixture still has its lines removed with a byte-identical binary. Full suite: 244 collected, 243 passed, 1 xfailed.
- **Evidence paths:** `output/evaluation/score_systems_1_2_metrics.json`, `score_systems_1_2_report.txt`, `score_systems_1_2_overlay.png`, `score_systems_1_2_error_analysis.md`, plus Fix 1 crops (`fix1_context_A.png`, `fix1_context_B.png`, `fix1_fp_*.png`).

### 5.28. Phase 04 Fix 2: Beam-Related False Positives (2026-11-11)

- **Scope:** detector-side rejection of beam ink only. Fix 1 preprocessing, hollow classification, ledger handling, text/time-signature filtering, every existing threshold and the annotation file are untouched.
- **Root cause of the six staff-1 FPs:** stem suppression cuts each slanted 16th-note beam into short bars. Two of them are long enough to be recognised as bars (`comp_width_u = 3.0`, `comp_aspect = 3.6`) but sat just under the old `beam` gate (`comp_width_u > 2.8` **and** `comp_aspect > 4.0`), so they passed as noteheads. The other four are 7×5 px pieces of the same beams whose local shape is head-sized, i.e. genuinely ambiguous by shape alone at `u = 6`.
- **Fix:** a local, component-level gate in `filter_candidates`, reason `beam_fragment`. A candidate is rejected when the restored component under its window is a thin stroke spanning several head widths: `comp_width_u >= 2.0` **and** `comp_width_u >= 1.5 × window_width_u` **and** `comp_height_u <= 1.2` **and** `comp_aspect >= 2.2`. It is evidence about the candidate's own ink, not about nearby beams: a head contributes a head-sized component (window ratio ≈1.0), a head sharing ink with a beam keeps a component taller than a stroke, and a chord pair keeps `aspect < 2.2`.
- **Measured selectivity before changing behaviour:** across all 411 accepted detections, no matched head had `ratio ≥ 1.5` with `aspect ≥ 2.2` and `comp_height_u ≤ 1.2`; the widest matched head had ratio 1.60 at `aspect 1.14`. The gate therefore fires only on thin elongated bars.
- **Result:** predictions in scope 151 → 144; FP 38 → **31** (7 removed: the four bar fragments at (220.5, 124.5), (233.0, 126.0), (401.5, 124.5), (413.0, 126.0), plus three slanted-beam FPs below staff 4 at (88.0, 355.0), (92.0, 354.0), (575.0, 354.0)); TP unchanged at **113**; FN unchanged at 3; recall unchanged at 0.974. Detection P 0.748 → **0.785**, F1 0.846 → **0.869**. Classification F1 0.831 → **0.854**. Filled F1 0.849 → **0.873** (TP 110, FP 32, FN 0). Hollow F1 0.250 unchanged. Mean matched distance 1.247 px.
- **Regression checks:** all seven heads recovered by Fix 1 (GT[0], GT[3], GT[5], GT[12], GT[15], GT[17], GT[18]) remain matched; the three hollow ledger misses and both type errors are unchanged; page-wide detections 411 → 386.
- **Not eliminated (documented, not force-fixed):** the two 7×5 px beam stubs at (199.0, 122.0) and (380.0, 122.0). Their component is exactly head-sized (`1.167u × 0.833u`, aspect 1.4), so no local shape test distinguishes them from a notehead at `u = 6` without risking genuine heads; they are left as known FPs. The 23 remaining slanted wedges below staff 4 (aspect 1.67, `comp_height_u = 1.0`) likewise pass every conservative gate.
- **Tests:** 9 new in `tests/test_notehead_detector.py` (78 total): horizontal-beam head, slanted-beam head, head touching stem and beam, two heads on one beam, chord seconds, beam wedge negative, bar-fragment negative, a filter-level fragment/head pair drawn at identical scale, and a `u = 6` beamed row on a staff line (Fix 1 + Fix 2 together). Full suite: 253 collected, 252 passed, 1 xfailed.
- **Debug image:** `output/evaluation/fix2_beam_fragment_rejections.png` marks every `beam_fragment` rejection (red) over the current detections (green) for systems 1–2.

### 5.29. Phase 04 Fix 3: Ledger-Aware Hollow-Notehead Detection (2026-11-12)

- **Scope:** the hollow ledger chord at `x ≈ 240` (GT[61] on staff 3; GT[89]/GT[90] on staff 4) and the related two type errors and ownership error. Fix 1 preprocessing, Fix 2 beam rejection, filled-head detection, chord-second policy, the annotation file and Phase 05 were untouched.
- **Root cause:** three defects combined. (1) `_line_aware_fill` excluded staff rows but not ledger rows, so the shared ledger inflated hollow-ring fill. (2) The legacy hollow channel read only the suppressed/restored band; line erasure and closing destroyed the hole, two rings merged into one blob, and the top head's outer contour spread into the next chord head. (3) Ownership used exact `(d_body, lattice_error, staff_id)`; the detected top-head centre `(240.5, 309.5)` was 20 px below staff 3 and 19 px above staff 4, so a 1-px quantisation difference gave the head to staff 4.
- **Fix:** a new `hole_proposals` proposal source (tagged as the contour channel) reads the **unsuppressed** band and treats an enclosed background region as the primary hollow cue. Hole fragments separated only by known staff/ledger rows are merged when their union is at most `1.8u` wide. Every staff and ledger row on the page is excluded from fill/interior/wall measurements. A wall search may use ring strokes within `1.0 px` of a line, but the chosen top/bottom walls must be short strokes (`≤1.5u` run), and a candidate must have a head-sized box, an open interior, at least three inked ring sides, and adequate short-wall ink. A line-crossed head uses the higher `0.85` split fill cap. Fusion prefers the hole-measured bbox over a legacy outer contour for the same hollow head.
- **Ownership:** all band/lattice-passing staves are retained. A staff within `notehead_owner_tie_u = 0.20u` of the minimum body distance is tied; among tied staves a covering ledger segment (0.25u y-tolerance) decides first, then lattice error, then lower `staff_id`. Heads that are vertically aligned with a deeper head of the competing staff (a chord) skip the ledger step, so cross-staff chords keep their voice assignment. The rule is local pixel-quantisation handling, not a global threshold relaxation.
- **Files changed:** `src/notehead_detector.py`, `src/notehead_preprocessor.py` (public `horizontal_run_lengths`), `src/config.py` (13 new fields), `tests/test_notehead_detector.py` (11 new tests). The ground-truth file was not modified.
- **Before / after (frozen 116-note annotation set, 3.5 px):** predictions 144 (142F/2H) → 146 (139F/7H); detection TP/FP/FN 113/31/3 → **116/30/0**; detection P/R/F1 0.785/0.974/0.869 → **0.795/1.000/0.885**; classification F1 0.854 → **0.885**; type errors 2 → **0**; filled F1 0.873 → **0.884** (110/29/0); hollow F1 0.250 → **0.923** (6/1/0); mean matched distance 1.247 → 1.222 px.
- **Recovery and no regression:** GT[61] is matched on staff 3 as hollow at `(240.5, 309.5)`, d = 1.12 px; GT[89]/GT[90] are matched on staff 4 as hollow. All 110 filled GT notes remain matched (filled FN = 0). Page-wide detections changed 386 → 388 (375F/11H → 367F/21H). The extra page-wide hollow classifications are outside the annotated systems and are not human-validated.
- **Remaining limitations:** 30 FPs in scope (29 filled, 1 hollow at `(131.0, 316.0)`), dominated by slanted beam wedges below staff 4, the two staff-1 beam stubs, and two numeral/text FPs. The page-wide hollow count is 21 but only the 7 in systems 1–2 were evaluated (6/6 GT plus 1 FP). Systems 3–5 are now annotated and evaluated too (§5.32–5.33). The same-`x` `0.5u` chord-second limitation remains the single strict `xfail`.
- **Tests:** 11 new (78 → 89 detector tests): hollow without a line, crossed by a ledger, crossed by a staff line, interrupted hole, attached stem, every head of a hollow chord, filled-gap negative, extra-line negative, split-hole merge, narrow-loop fill-cap guard, and the real-image GT[61]/GT[89]/GT[90] regression. Full suite: 264 collected, 263 passed, 1 xfailed.
- **Evidence:** `output/evaluation/score_systems_1_2_report.txt`, `score_systems_1_2_metrics.json`, `score_systems_1_2_overlay.png`, and `crops/fix3_chord_x241.png`, `crops/gt_staff3_240_309.png`, `crops/fix3_chord_context.png`.

### 5.30. Phase 04 Fix 4: Tempo/Time-Signature Numeral Guard (2026-11-12)

- **Scope:** the three numeral false positives inside the annotated systems - the tempo digit `(92.0, 90.5)` on staff 1 and the time-signature `2` digits `(617.0, 275.0)` on staff 3 and `(618.0, 338.0)` on staff 4 - plus the page-wide `4/4` numeral `(66.0, 492.0)` on staff 6, which lies outside the annotated systems. Fix 1-3 behaviour, all existing thresholds, hollow/filled classification, ledger handling, the annotation file and Phase 05 were left unchanged. Slanted beam wedges were out of scope.
- **Root cause:** no notation-text exclusion existed. Tempo digits sit inside the 4u band margin above the top staff, where the band clip makes the digit's component end at the band top; time-signature numerals are stacked, so the component under a candidate is narrow (0.83-1.5u) but 2.33-3.67u tall. Both passed the head-size shape windows. Digit glyphs and heads are too similar in isolation to separate with a global shape gate, and rejecting everything left of a staff would delete genuine measure-start notes.
- **Fix (two local, region-based guards, both reported as `reason="numeral"`):**
  1. `tempo_text_regions` searches only the band rows above the top staff of an upper/single staff (up to `1.0u` above the first line). Small glyphs (`0.25-2.2u` tall, `<=2.5u` wide) that are **not** supported by a staff or ledger line are grouped into horizontal rows (`>=3` glyphs, `<=1.0u` gaps). A candidate whose bbox intersects such a row is a digit or metronome glyph. Genuine high notes sit on a ledger line and are therefore never grouped.
  2. `time_signature_regions` looks only at the first `3.0u` of each measure (after the clef for measure 1 when a clef is known). A column qualifies when **every** inter-line space has ink, adjacent columns merge across `<=0.5u` stroke gaps, the column is `3 px...2.0u` wide and its ink spans `>=3.2u` of the staff body. Inside such a column, a candidate is rejected only when its own restored component is `>=1.35u` tall and `<=1.6u` wide (stretched like stacked numerals, unlike a head). Barlines and stems are too narrow to form a column; chords, beams, rests and accidentals never ink every space at one x.
- **Selectivity before changing behaviour:** on the sample, columns were found on staves 1, 2, 3, 4, 5 and 6 (clef columns at measure 1 and time-signature columns), and **no matched notehead fell inside any of them**. Synthetic chord fixtures (same-x third, displaced second, three-note stack) produce no column at all, so the guard cannot delete a chord. An earlier trial that required ink in only three spaces produced a false column on a genuine staff-4 chord at `x ~ 497`; that variant was discarded.
- **Files changed:** `src/notehead_detector.py` (`tempo_text_regions`, `time_signature_regions`, `reject_numeral_candidates`, wired after `filter_candidates` and before NMS), `src/config.py` (13 new `notehead_tempo_*` / `notehead_numeral_*` fields), `tests/fixtures.py` (`draw_glyph`, `draw_time_signature`, `draw_tempo_marking`), `tests/test_notehead_detector.py` (8 new tests). The ground-truth file was not modified.
- **Before / after (frozen 116-note annotation set, 3.5 px):** predictions `146 (139F/7H) -> 143 (136F/7H)`; detection TP/FP/FN `116/30/0 -> 116/27/0`; detection P/R/F1 `0.795/1.000/0.885 -> 0.811/1.000/0.896`; classification F1 `0.885 -> 0.896`; filled F1 `0.884 -> 0.894` (110/26/0); hollow F1 `0.923` unchanged (6/1/0); type errors `0`; mean matched distance `1.22 px` (max 2.69 px). Page-wide detections `388 -> 384` (367F/21H -> 363F/21H), and the `numeral` rejection count is exactly 4.
- **Exact numerals removed:** `(92.0, 90.5)` tempo `7` (staff 1), `(617.0, 275.0)` time-signature `2` (staff 3), `(66.0, 492.0)` `4/4` (staff 6, outside the annotated systems), `(618.0, 338.0)` time-signature `2` (staff 4). GT[61], GT[89] and GT[90] remain matched (staff 3 hollow at `(240.5, 309.5)`, staff 4 hollow at `(240.5, 315.5)` and `(240.5, 321.5)`); filled FN stays 0, so no genuine head was lost.
- **Remaining limitations:** 27 FP in scope (26 filled, 1 hollow at `(131.0, 316.0)`). 22 are slanted beam wedges below staff 4, 2 are the staff-1 beam stubs `(199.0, 122.0)` / `(380.0, 122.0)`, and 3 more beam/elbow fragments sit on staves 2-4. They are documented rather than force-fixed; removing them needs a beam-aware (not numeral) change. Systems 3-5 remain unannotated, page-wide hollow classification outside systems 1-2 is unvalidated, and the same-`x` `0.5u` chord-second limitation remains the single strict `xfail`.
- **Tests:** 8 new (`tests/test_notehead_detector.py`, 89 -> 97): tempo digits rejected; time-signature numerals rejected; a genuine head after a time signature; a genuine head below a tempo marking; a ledger note under notation text; a stacked same-x chord at a measure start; a displaced chord second at a measure start; a hollow head at a measure start. Full suite: **272 collected, 271 passed, 1 xfailed**.
- **Evidence:** `output/evaluation/score_systems_1_2_report.txt`, `score_systems_1_2_metrics.json`, `score_systems_1_2_overlay.png`, and the numeral crops `output/evaluation/fix4_dbg_tempo_raw.png`, `output/evaluation/fix4_dbg_end_system2_raw.png`.

### 5.31. Phase 04 Fix 5: Beam-Bar False-Positive Reduction (2026-11-12)

- **Scope:** detector-side rejection of beam-ink false positives only: the 22 slanted beam wedges below staff 4, the 3 other filled beam/elbow fragments on staves 2-4, and the same beam-ink class elsewhere on the page. Fix 1-4 behaviour, every pre-existing threshold, hollow/filled classification, the annotation file and Phase 05 were untouched. The two staff-1 beam stubs and the one hollow false positive were out of scope.
- **Diagnosis:** stem suppression cuts a slanted beam into short bars whose window is head-sized, which is why they survived the Fix 2 gate (that gate needs `comp_width_u >= 2.0` and a window ratio of 1.5). Measured on the frozen set, all 22 wedges have a restored component 1.67-2.0u wide and 0.83-1.17u tall, while no matched head exceeded 1.50u width. The ink through each wedge's own middle rows is one continuous stroke of 1.67-2.0u, whereas every matched head measured at most 1.33u. Some bars are split by suppression into a sparse component (density 0.43) with short runs, which is why the density branch exists. The staff-2 fragment is a 0.5u-wide, 2.33u-tall column; the staff-3 false positive is a 1.33u x 0.5u flat bar.
- **Fix (three local branches in `filter_candidates`, all component-level):**
  1. **Beam bar** (`reason="beam_fragment"`): reject when the component is at most `1.25u` tall, at least `1.55u` wide, and either its middle-row ink run is at least `1.5u` or its component density is at most `0.6`. A genuine head keeps a head-wide, dense component even where a beam crosses its window, so sharing ink with a beam never triggers this branch.
  2. **Flat bar** (`reason="beam_fragment"`): reject when the component is at least `1.2u` wide, at most `0.6u` tall and at least `1.8` in aspect. No notehead component is that flat.
  3. **Narrow column** (`reason="fragment"`): reject when the component is at most `0.65u` wide and at least `1.6u` tall. Every head component measured at least `0.83u` wide.
- **Selectivity before accepting the rule:** across the 116 matched notes the widest component was `1.50u` (a filled head and the hollow GT[61]), the longest middle-row run was `1.33u`, and no head was narrower than `0.83u`; the three branches therefore fire on zero matched heads. `_middle_run_u` reads the restored band so suppressed stems do not count, and the run is measured per pixel, so a bar extending past the candidate window is still seen in full.
- **Files changed:** `src/notehead_detector.py` (`_middle_run_u` and the three branches in `filter_candidates`), `src/config.py` (9 new `notehead_beam_bar_*` / `notehead_flat_bar_*` / `notehead_narrow_column_*` fields), `tests/test_notehead_detector.py` (9 new tests). No fixture or evaluation code changed; the ground-truth file was not modified.
- **Before / after (frozen 116-note annotation set, 3.5 px):** predictions `143 (136F/7H) -> 119 (112F/7H)`; detection TP/FP/FN `116/27/0 -> 116/3/0`; detection P/R/F1 `0.811/1.000/0.896 -> 0.975/1.000/0.987`; classification F1 `0.896 -> 0.987`; filled F1 `0.894 -> 0.991` (110/2/0); hollow F1 `0.923` unchanged (6/1/0); type errors `0`; mean matched distance `1.22 px` (max 2.69 px). Recall is unchanged and FN stays 0.
- **Page-wide effect:** detections `384 -> 311` (363F/21H -> 290F/21H). Exactly 73 filled candidates were removed and none was added: staff 2: 1, staff 3: 1, staff 4: 22, staff 6: 15, staff 7: 5, staff 8: 14, staff 9: 3, staff 10: 12. Seven zoomed crops of dropped candidates on staves 6, 7, 8, 9 and 10 were inspected; every one is beam ink (slanted or flat bars), and the genuine heads beside them remain detected. The annotated systems keep all 116 notes, so the page-wide reduction is beam false positives, not lost notes; staves 5-10 remain unannotated, so this page-wide claim rests on the geometry measurement and the visual check, not on ground truth.
- **Remaining limitations:** 3 FP in scope: the two staff-1 beam stubs `(199.0, 122.0)` / `(380.0, 122.0)` and the hollow `(131.0, 316.0)`. The stubs are exactly head-sized (`1.17u x 0.83u`, density 0.83) and carry the same stem-mask evidence as a genuine head, so no conservative local test separates them at `u = 6`; the hollow case is the documented false hollow from Fix 3. Systems 3-5 are still unannotated and the same-`x` `0.5u` chord-second case remains the single strict `xfail`.
- **Tests:** 9 new (`tests/test_notehead_detector.py`, 97 -> 106): slanted beam bar rejected; sparse bar split by suppression rejected; heads at four positions along one beam kept; hollow head under a beam kept; chord on one beam kept; bar on a ledger line rejected; a wide head merged with beam ink kept; a wide shallow bar rejected while a head survives; a narrow stem column rejected. The Fix 1-4 regressions, the numeral tests and the strict `xfail` are unchanged. Full suite: **281 collected, 280 passed, 1 xfailed**.
- **Evidence:** `output/evaluation/score_systems_1_2_report.txt`, `score_systems_1_2_metrics.json`, `score_systems_1_2_overlay.png`, and the visual checks `output/evaluation/fix5_drop_st6_209_515.png`, `fix5_drop_st7_352_595.png`, `fix5_drop_st9_zoom.png`, `fix5_drop_st10.png`.

### 5.32. Ground-Truth Coverage for Systems 3–5 (annotated 2026-11-13)

- **Annotation:** `tests/ground_truth/score_systems_3_5.json` is a human-completed
  file (`status: complete`, `scope_systems: [3, 4, 5]`) with **171 notes**
  (158 filled, 13 hollow) on staff IDs 5–10, SHA-256
  `5C966BAB…096561790`. It was built from the prepared materials below plus the
  review crops; no detector prediction was copied into it.
  `score_systems_1_2.json` is unchanged (116 notes, SHA-256 `08572566…D14F59A`).
- **First evaluation (before Fix 1):** 192 predictions in scope, detection
  TP/FP/FN **167/25/4**, P **0.870**, R **0.977**, F1 **0.920**; filled
  156/22/2 (F1 0.929); hollow 11/3/2 (F1 0.815); 0 type errors; mean matched
  distance 1.078 px. Artefacts: `output/evaluation/score_systems_3_5_report.txt`,
  `_metrics.json`, `_overlay.png`.
- **Prepared materials retained:** `output/annotation/systems_3_5/` still holds
  the six 8x staff crops, `manifest.json` (page bbox, scale, click-to-page
  formula), 4x previews, `HOWTO.txt` and the separated detector candidates
  (`candidates/`, labelled NOT GROUND TRUTH). `tools/make_annotation_crops.py`
  regenerates them and never writes ground truth.
- **Error analysis:** `ERROR_ANALYSIS_SYSTEMS_3_5.md` and
  `output/evaluation/errors_systems_3_5/` classify the 4 FN / 25 FP set:
  22 beam/stem fragments, 2 dot artifacts, 2 staff-ownership halves (one head),
  3 line-mask erasures (FN-02/03/04 on staff 9). The line-mask category is fixed
  in 5.33; beam/stem, ownership and dot categories remain open.
- **Page geometry:** system 3 = staff 5 (`y` 418.5–442.5) and staff 6
  (481.5–505.0); system 4 = staff 7 (571.5–595.5) and staff 8 (634.5–658.0);
  system 5 = staff 9 (724.5–748.5) and staff 10 (787.5–811.0). `u = 6 px`;
  image 717 x 861.

### 5.33. Fix 1 — Pixel-Level Line Mask (line-mask overpaint regression)

- **Root cause (confirmed in code):** `build_line_mask()` in
  `src/notehead_preprocessor.py` selected horizontal opened components by their
  bounding-box width/thickness, then painted the whole box
  (`mask[y:y + h, x:x + w] = 255`). On staff 9 one opened component spans
  `x` 33–683, `y` 734–737 (651 x 4 px, `u = 6`): the stroke rows are the staff
  line plus beam runs, but rows 734/735/737 also carry notehead ink. Filling the
  box erased that ink across the page, leaving only flat bars that the detector
  rejected as `beam_fragment`, producing FN-02 `(263.0, 734.0)` filled,
  FN-03 `(349.5, 733.5)` hollow and FN-04 `(520.0, 733.5)` filled.
- **Change:** the component's bbox is still used only as the *selection* test
  (width >= `notehead_line_min_width_u`, height <=
  `notehead_line_max_thickness_u`); the mask now receives the component's own
  pixels (`mask[labels == index] = 255`). Actual horizontal-stroke pixels are
  removed exactly as before; short runs inside the same bbox (notehead ink,
  beam wedge tips) survive. No dilation/closing was added, `band` is not
  modified, no threshold or detector code changed, and the known-row
  run-length repair and ledger handling are untouched.
- **Tests:** 9 new cases in `tests/test_notehead_preprocessor.py`
  ("Pixel-level line mask" block): bbox not filled; filled head keeps non-line
  ink; hollow ring keeps enough wall pixels; short marks/compact ink untouched;
  four staff spacings (6, 10, 16, 20); `band` byte-identical. Full suite:
  **290 collected, 289 passed, 1 xfailed**.
- **Systems 3–5 after the fix:** 198 predictions in scope, TP/FP/FN
  **170/28/1**, P **0.859**, R **0.994**, F1 **0.921**; filled 158/23/0
  (F1 0.932); hollow 12/5/1 (F1 0.800); 0 type errors; mean distance 1.05 px.
  All three line-mask FN are recovered (GT[121]/[127]/[132], distances
  0.50/0.71/0.71 px). The only remaining FN is the staff 5/6 ownership case
  `(263.5, 462.5)`, fixed in §5.34.
- **Systems 1–2 after the fix:** 120 predictions in scope, TP/FP/FN
  **116/4/0**, P **0.967**, R **1.000**, F1 **0.983**; filled 110/3/0
  (F1 0.987); hollow 6/1/0 (F1 0.923); mean distance 1.22 px. No match was lost.
- **Regression audit:** exactly the three FN became matches; no previously
  matched head was lost. Five new FPs appear on ink the old mask had erased —
  `(651.0, 290.5)` staff 3; `(80.5, 736.5)`/`(83.5, 739.5)` from one 8 x 4
  staff-9 wedge component; `(157.0, 750.0)`/`(157.5, 756.0)` from one 8 x 10
  staff-9 beam component — and one old FP `(159.0, 755.0)` disappears. All are
  beam/slanted-stroke fragments (the open beam/stem category), not heads;
  recovering head ink necessarily restores the wedge ink beside it. Net:
  +4 FP (one in systems 1–2), -3 FN; detection F1 0.987 -> 0.983 (1–2) and
  0.920 -> 0.921 (3–5); hollow F1 0.815 -> 0.800 (3–5) because two of the new
  FPs are hollow proposals on the wedge.
- **Verdict:** the defect and its fix are line-mask-only and verified; the
  residual FPs belong to the still-open beam/stem and ownership fixes, which
  were not touched. Evidence: `output/evaluation/`
  `score_systems_1_2_after_line_mask_fix_*.{txt,json,png}`,
  `score_systems_3_5_after_line_mask_fix_*.{txt,json,png}`,
  `errors/systems_1_2_after_line_mask_fix/`,
  `errors/systems_3_5_after_line_mask_fix/`, and the mask comparisons
  `line_mask_fix_debug/staff_09_line_mask_before_after.png` and
  `staff_03_line_mask_before_after.png`. Error-analysis tool change: `--name`
  now drives the output directory and overlay titles (bug fix; no analysis
  logic changed).

### 5.34. Fix 6 — Ledger-Aware Staff Ownership

- **Defect (confirmed):** GT[34] is a hollow head at `(263.5, 462.5)` in the
  staff 5/6 gap and belongs to staff 6. Both bands reach it (staff 5 bottom
  442.5 -> 20 px; staff 6 top 481.5 -> 19 px), both lattice errors are 1 px
  (0.17u), and the old tie-break `(lattice_error, staff_id)` picked staff 5.
  That produced one FP on staff 5 and one FN on staff 6. The head is drawn on
  staff 6's detected ledger segment `y = 463.5, x = 258–271`.
- **Rule before:** hard band gate (`4u`) and lattice gate (`0.3u`); among
  eligible staves, the `0.20u` body-distance tie band; then lattice error, then
  lower `staff_id`.
- **Rule after:** gates unchanged. Within the tied set only, a staff is
  preferred when one of its `StaffGeometry.ledger_lines` covers the candidate
  x and satisfies `|line.y - center_y| <= 0.25u`
  (`notehead_owner_ledger_tolerance_u`). If no tied staff has such a segment,
  or several do, the old `(lattice_error, staff_id)` order decides. A head
  vertically aligned (dx <= 0.35u) with another head 0.75u–3.5u away that lies
  deeper inside that staff is treated as a chord member and skips the ledger
  step: cross-staff chords are annotated by voice, and in that shape the ledger
  ink belongs to the lower chord notes. The head is still written to exactly
  one staff; the candidate records `owner_ledger_support` for debugging.
- **Why the chord guard exists:** a first attempt with a 0.35u tolerance and no
  guard moved the existing cross-staff chord top head GT[61] `(240, 308.5)`
  from staff 3 to staff 4, because that shape (head on the lower staff's top
  ledger, 19 vs 20 px from the staves) is geometrically identical to the defect.
  The guard keeps GT[61] on staff 3; `test_ownership_keeps_a_chord_top_note_...`
  and the pre-existing sample test both enforce it.
- **Files changed:** `src/notehead_detector.py` (`_ledger_support`,
  `_chord_member_on_staff`, tie-break, diagnostic), `src/config.py`
  (`notehead_owner_ledger_tolerance_u = 0.25`),
  `tests/test_notehead_detector.py` (9 new tests). No detector channel,
  classification, confidence, NMS, measure, line-mask or ground-truth change.
- **Tests:** 9 new (exact `(263.5, 462.5)` case; upper-staff ledger symmetry;
  no ledger fallback; equal ledger evidence; chord guard; band-gate rejection;
  lattice-gate rejection with a ledger present; ordinary in-body heads; real
  sample owner check). Full suite: **299 collected, 298 passed, 1 xfailed**.
- **Systems 3–5 after Fix 6:** 198 predictions in scope, TP/FP/FN
  **171/27/0**, P **0.864**, R **1.000**, F1 **0.927**; filled 158/23/0
  (F1 0.932); hollow 13/4/0 (F1 0.867); 0 type errors; mean distance 1.04 px
  (max 2.55 px).
- **Systems 1–2 after Fix 6:** unchanged at 120 predictions, TP/FP/FN
  **116/4/0**, P **0.967**, R **1.000**, F1 **0.983**; filled 110/3/0
  (F1 0.987); hollow 6/1/0 (F1 0.923); distance 1.22 px.
- **Verification:** GT[34] now matches a prediction on staff 6 at distance
  0.00 px; the removed FP set is exactly `(263.5, 462.5)` and the gained match
  exactly GT[34]. No match was lost in either scope, and no new FP or FN
  appeared. Evidence: `output/evaluation/score_systems_{1_2,3_5}_after_ownership_fix_*.{txt,json,png}`.
- **Remaining:** 27 FP in systems 3–5 (23 filled, 4 hollow) on beam/stem and
  dot ink; two of the hollow ones were removed by the dot/artifact gate in
§5.35 (25 FP remain, all beam/stem ink).

### 5.35. Fix 7 — Dot / Notch Artifact Gate

- **Defect:** two hollow false positives sit in the notch between a stem and
  the edge of a real head: `(464, 403)` beside the hollow head at
  `(459.5, 406.5)`, and `(218, 727)` beside the filled head at
  `(214.5, 731)`. Both are template-only windows of 7 x 5 px (1.17 x 0.83u)
  whose centre is background; the template reads the two strokes as a small
  hollow ring (hollow score 0.399 / 0.382). Neither is a dot: they are
  windows placed partly on a neighbouring glyph, so the "two heads" are one
  head plus the stem/flag beside it.
- **Why size and hole tests were rejected:** the existing dot gate only fires
  below 0.45u, and these windows are 1.17 x 0.83u. Requiring an enclosed hole
  or a compact shape also rejects real heads: GT[127] `(349.5, 733.5)` is a
  hollow head whose ring the staff-line mask cut into two arcs, and the
  u = 12 fixture head is split into left/right arcs by the same thinning
  (elongation 2.16, above the 2.0 the notch reaches at 2.85). Shape alone
  cannot separate them.
- **Rule:** a candidate is rejected as `artifact` when all three hold:
  1. its only evidence is the template channel (`channels == ("template",)`);
  2. its kind is `hollow`;
  3. its restored window holds more than one ink stroke **and** its bbox
     overlaps another candidate's bbox in a different column
     (`|dx| >= 0.4u`).
  Two heads in different columns never overlap boxes (they are at least a
  head apart), and same-column chord notes are exempt, so the second
  condition means the window straddles a neighbouring glyph. No new numeric
  threshold, template or preprocessing change.
- **Files changed:** `src/notehead_detector.py` (`_window_ink_components`,
  `_window_overlaps_another_head`, one gate in `filter_candidates`),
  `tests/test_notehead_detector.py` (12 tests). `src/config.py` unchanged
  (the experimental elongation knob was removed once the contextual rule
  replaced it).
- **Tests:** 12 new (two notch patterns; split hollow ring cut by a staff
  line; genuine small hollow and filled heads; adjacent heads; hollow chord
  second at 0.5u; head with augmentation dot; head with staccato dot;
  template-only genuine hollow; the two real artifacts rejected; the staff-6
  ledger owner still on staff 6). Full suite: **311 collected, 310 passed,
  1 xfailed**.
- **Systems 3–5 after Fix 7:** 196 predictions in scope, TP/FP/FN
  **171/25/0**, P **0.872**, R **1.000**, F1 **0.932**; filled 158/23/0
  (F1 0.932); hollow 13/2/0 (F1 0.929); 0 type errors; mean distance 1.04 px.
- **Systems 1–2 after Fix 7:** unchanged at 120 predictions, TP/FP/FN
  **116/4/0**, P **0.967**, R **1.000**, F1 **0.983**; filled 110/3/0
  (F1 0.987); hollow 6/1/0 (F1 0.923).
- **Verification:** the removed FP set is exactly `(464.0, 403.0)` and
  `(218.0, 727.0)`; no match was lost in either scope and no new FP or FN
  appeared. GT[34] `(263.5, 462.5)` is still a staff-6 hollow head. The gate
  also rejects `(85, 735)`, a duplicate fused window on the same wedge ink as
  two already-duplicated proposals, which was never a prediction; the
  beam-stub and wedge false positives are untouched.
- **Remaining:** 25 FP in systems 3–5 (23 filled, 2 hollow), all beam/stem
  ink; beam/stem rejection is not started.

### 5.36. Phase 05 completion: statuses, MIDI and pitch overlay (2026-11-13)

**Scope:** additive completion of Phase 05. No Phase 04 detection rule, threshold, template, ownership decision, ground-truth file or evaluation metric was changed. Phase 06 was not part of this change (it is implemented separately; see 5.38). `map_page_pitches`/`NotePitch` remain available unchanged for callers that want the nearest-pitch view.

**Files:**

- `src/models.py` — `PITCH_STATUSES` and the `PitchResult` dataclass (one row per candidate, `to_dict()`).
- `src/pitch_detector.py` — `identify_pitch`, `identify_pitches`, `midi_number`, `pitch_result_table`, `pitch_result_summary`, `draw_pitch_labels`, `save_pitch_visualization`, `save_pitch_report`, and the `STATUS_*` constants.
- `src/pitch_mapper.py` — additive public `ledger_line_count`; `classify_pitch` still performs the lattice arithmetic (single source of truth).
- `src/config.py` — `pitch_lattice_tolerance_u = 0.20`.
- `main.py` — Phase 04 → `identify_pitches` → status report + `output/debug/pitches.png`.
- `tests/test_pitch_detector.py` — 119 new tests.

**Statuses:** every candidate is one of `identified`, `unresolved`, `unsupported_clef` or `invalid_geometry`. Only `identified` carries `step_index`, letter, octave, `pitch` and `midi`. An `unresolved` row keeps its measured centre, `vertical_error` (px) and `normalized_error` (in `u`) but no pitch, so a doubtful vertical position is never silently rounded. A missing clef and any non-treble/bass clef are `unsupported_clef`; a mismatched staff/system, fewer than two lines, non-increasing or non-finite lines, or a non-positive `staff_space` are `invalid_geometry`. Malformed notehead objects still raise `ValueError`, because that is a caller bug rather than a detection outcome.

**Why `0.20u`:** the nearest line/space is at most `0.25u` away, so a tolerance such as the `0.30u` in early drafts could never reject anything. The value was calibrated on the human annotations using the same detected geometry: 110/116 systems 1–2 centres and 171/171 systems 3–5 centres lie within `0.20u`, while the six exceptions sit exactly at `0.25u` — halfway between two lattice positions at `u = 6 px`, where no mapping can be correct. At `u = 6 px`, `0.20u` is 1.2 px, which absorbs the half-pixel centre quantisation instead of rejecting genuine notes. `pitch_ambiguity_threshold_steps = 0.30` remains the separate musical-review flag used by `classify_pitch`; it no longer shares a value with the status tolerance because the two answer different questions.

**MIDI:** `midi = 12 * (octave + 1) + {C:0,D:2,E:4,F:5,G:7,A:9,B:11}[step]`, validated against `C4 = 60`, `C5 = 72` and `G2 = 43`. Values outside 0–127 raise. `accidental` is always `None`.

**Chords:** `identify_pitches` matches each notehead to exactly one staff by `staff_id` and returns results in input order. Nothing is grouped by `x`; a `0.5u` second produces two rows with adjacent `step_index` values and distinct ids. In the overlay, chord members are ranked top-to-bottom and staggered vertically so their labels do not stack.

**Report artifacts:** `save_pitch_report` writes `output/debug/pitches.json` (summary + one row per candidate, including unresolved rows with `pitch: null` and their `status_detail`) and `output/debug/pitches_report.txt` (the same summary as text, a tab-separated row table and a list of non-identified candidates). The pitch overlay is `output/debug/pitches.png` and the same image is the third figure panel.

**Real-sample measurement (geometry only, not accuracy):** 316 detected candidates → **309 identified, 7 unresolved, 0 unsupported clef, 0 invalid geometry**; 147 on treble staves and 162 on bass staves; 90 ledger-line notes; octaves 2–6; MIDI 41–88; mean localisation confidence 0.646. The seven unresolved rows are the measured off-lattice positions, not a filter for Phase 04 false positives: pitched output still contains the documented beam/stem FPs, and a missed head has no row at all.

**Tests:** `tests/test_pitch_detector.py` adds 119 tests covering both clefs' lines/spaces, above/below staff, one-to-three ledger lines, B→C octave transitions, the MIDI reference table, spacings `u = 6/12/16/24`, uneven lines, sub-pixel and out-of-tolerance centres, configurable/invalid tolerance, missing/unsupported/normalised clefs, every invalid-geometry branch, malformed noteheads, two- and three-note chords, `0.5u` seconds, same-`x` independence across staves, batch ordering and unknown staves, serialization, summary counters, overlay immutability/colours/grayscale input/chord ranking, file output, JSON/text report contents (including unresolved rows and an empty page), and five real-pipeline integration checks (one result per head, owning staff/clef, MIDI consistency, no accidental strings, Phase 05 mutating nothing). Full suite after Phase 06: **557 collected, 556 passed, 1 xfailed** (the pre-existing same-`x` `0.5u` chord-second limitation).

**Limitations:** no real-image pitch ground truth, so the 309 identified pitches are deterministic geometry outputs, not an accuracy claim. `unresolved` reflects vertical localisation, not notehead validity. At `u = 6 px` dense beamed passages still crowd the overlay labels. Mid-system clef changes and non-treble/bass clefs remain unsupported by design.

### 5.37. Phase 05 validation tooling (2026-11-14)

**Scope:** validation tooling only. No detector, threshold, status rule, Phase 04 behaviour, existing test or pitch report was changed. Phase 05 remains **pending validation**; Phase 06 was not part of this change (it is implemented separately; see 5.38).

**Artifact inspection (measured, not accuracy):**

- All 7 `unresolved` centres are exactly `0.250u` (1.5 px at `u = 6`) from the nearest lattice position: staff 1 `(637.5, 90.0)`; staff 7 `(509.5, 606.0)` and `(644.0, 597.0)`; staff 9 `(137.0, 744.0)`, `(157.0, 750.0)`, `(157.5, 756.0)` and `(231.0, 744.0)`. High-zoom inspection shows genuine-looking heads whose centre is biased in the staff 1 and staff 7 cases; the staff 9 pair at `(157–157.5, 750–756)` sits on a double beam below the staff, so those are plausible Phase 04 false positives. This is why a human must decide.
- 90 identified candidates have `ledger_lines > 0` (maximum 3); 9 same-`x` groups remain separate results (C4/G3, E3/C5, C4/E4, F2/F3, G2/G3, C4/C5, F2/F3, G2/G3), i.e. chords were not merged.
- Label boxes: 45 overlapping pairs at `u = 6`, concentrated in beamed 16th-note passages on staves 3, 4, 6, 7 and 8; no label is clipped at the page edge. This is a readability limitation of the overlay, not a pitch error.
- Large adjacent diatonic leaps in the report mostly coincide with wide chords/cross-staff writing (for example staff 3 `E3`/`C5` at the same `x = 240`); no geometry violation was found, but only human review can confirm the musical reading.

**Validation set:** `build_validation_set` selects, per staff, the first and last candidate by `x`, the candidate with the most ledger lines, the highest and lowest identified candidates and a member of the densest 50-px window, plus every non-identified candidate. On the sample this yields **58 entries across all 10 staves** (both clefs, 19 ledger-line entries, all 7 unresolved entries). `expected_pitch` and `is_correct` are blank in every entry; `predicted_pitch` is machine output and is never treated as ground truth.

**Review workflow:** `tools/validate_pitches.py build` writes the pending file and 58 untouched crops; `show` writes an inspection panel that locates the head with an orange ring while keeping the score crop free of predictions; `record` stores a human-read natural pitch; `finish` refuses to mark the file complete until all 58 are reviewed. `tools/evaluate_pitches.py` re-runs the pipeline, rejects stale files when an id/staff/centre/pitch/status changed, and otherwise writes JSON/text metrics.

**Current status:** the shipped file is `pending_manual_validation`, 0/58 reviewed. There is **no** real-image pitch accuracy value. `tools/evaluate_pitches.py` was run and printed PENDING with exit code 2, as designed.

**Tests:** `tests/test_pitch_evaluation.py` adds 53 tests for the pitch schema, blank-field and consistency rules, deterministic selection, error categories, accuracy/grouping math, stale-prediction detection, report formatting, and the record/finish/pending CLI behaviour. No test asserts a real-score pitch or accuracy.

### 5.38. Phase 06 completion: accidental detection and measure scope (2026-11-14)

**Scope:** Phase 06 only. Phase 04 detection rules/thresholds, Phase 05 geometry/status rules, existing tests and ground-truth files were not changed. Key signatures remain out of scope. Phase 06 is now called by the Phase 09 pipeline.

**Pipeline:** `detect_accidentals(binary, noteheads, staves)` reuses Phase 04 heads and Phase 05 staves. For each head it crops `≤2.5u` left (`0.35u` gap from the centre, clipped to the head's left ink column), removes full-width staff rows, reconnects vertical strokes, runs 8-connected components and applies width/height/area/fill gates. Each surviving component is normalized to 64×64 and scored against font and geometric template banks for sharp, flat and natural; it must reach `0.45` NCC and lead the runner-up by `0.08`, otherwise it is `ambiguous`. One association is emitted per head, in input order.

**Association:** same staff only; horizontal gap `0.45u…2.5u`; vertical offset `≤1.5u`; the head's box must not sit on the glyph (Phase 04 sometimes reports an accidental as a head). Near-equidistant chord members are reported as `ambiguous`. At most one glyph per head; competing glyphs also make the head `ambiguous`.

**Measure state:** `apply_accidental_state(pitch_results, associations)` reads rows in `(staff, system, measure, x, y)` order and keys state by `(staff_id, measure_index, letter)`. A sharp/flat/natural applies to all octaves of that letter in that staff and measure; a natural cancels prior state; a new measure starts empty. Explicit accidentals printed at the same `x` are registered before simultaneous chord members are resolved. Notes with `measure_index=None` receive only their own explicit symbol. Output does not mutate the input; `natural_pitch`/`natural_midi` preserve Phase 05 values.

**Hardening found while testing:** crop ends at `head_box[0] - 2`; per-component notehead-overlap rejection replaced blanket masking; association rejects glyph-overlapping heads (`accidental_head_overlap_tolerance_u = 0.15`); edge-clipped boxes are ordered/non-negative; chord registration precedes resolution. Config gained `accidental_max_notehead_overlap = 0.50` and `accidental_head_overlap_tolerance_u = 0.15`.

**Fixture:** `tests/fixtures.make_accidental_score()` is independent of the runtime templates. One system has 14 notes in 5 measures with 6 explicit accidentals (3 sharp, 2 flat, 1 natural), 3 inherited notes and a distant dot/rest pair; two systems repeat the same material. Tests assert every authored `natural_pitch`, `explicit_accidental`, `effective_accidental`, `sounding_pitch` and `measure_index`.

**Verified results:** 1 system → 14/14 notes matched, 6 glyphs, 6 explicit, 8 sounding changes, 3 inherited (Phase 04 reports 15 heads because one glyph is also an accidental-shaped head; Phase 06 assigns the real glyph correctly). 2 systems → 28/28, 12 glyphs, 12 explicit, 16 sounding changes, 6 inherited, no cross-system leakage. Full suite **557 collected, 556 passed, 1 xfailed**.

**Real sample (smoke only):** 316 heads → 26 candidates, 4 classified (1 sharp, 3 flat), 22 ambiguous, 4 associated, 6 sounding changes, 2 inherited. The sample has no authoritative accidental inventory, so no accidental precision/recall/accuracy is claimed. The suspected sharp near `x≈240, y≈305` is actually two stacked hollow chord noteheads.

**Artifacts:** `tests/test_accidental_detector.py` (74 tests); `src/templates/accidental_{sharp,flat,natural}[_geometric].png`; `tools/generate_accidental_templates.py`; debug images under `output/debug/` (`accidentals.png`, `pitches_with_accidentals.png`, `accidentals_fixture_two_systems.png`, `pitches_accidentals_fixture_two_systems.png`, `sample_system2_bass_zoom.png`).

**Limitations:** no key signatures; conservative classification at `u = 6`; no chord-column sharing beyond the explicit-symbol-before-resolution rule; real accuracy unmeasured; Phase 05 pitch validation remains 0/58 reviewed.

### 5.39. Phase 07 completion: note annotation (2026-11-14)

**Scope:** Phase 07 only. Phases 01–06 algorithms, thresholds, ground-truth files and existing tests were not changed. Phase 07 is now called by the Phase 09 pipeline. Phase 08 was implemented separately after this phase; see §5.40.

**Input contract:** `annotate_notes(image, pitch_results, accidental_results=None, config=DEFAULT_CONFIG, *, staff_geometries=None, staff_space=None, noteheads=None, font_path=None, leader_lines=None)`. `PitchResult` has centres but no staff spacing, so geometry is explicit: a `PageGeometry`, an iterable of `StaffGeometry`, or a page-wide `staff_space`. The module copies the input image, preserves shape/dtype/channel count, and returns grayscale, BGR or BGRA in the same convention.

**Labels:** `format_pitch_label` uses `step` + `octave` and the effective accidental, falling back to the legacy `accidental`, an ASCII symbol in `pitch`, then an associated explicit glyph. `sharp`/`#` → `♯`, `flat`/`b` → `♭`, `natural`/`♮` → omitted. Unresolved and unsupported results return `None`. `apply_accidental_state` is never called, so the sounding spelling is not shifted twice. When only Phase 06 associations are supplied, their explicit symbol can be displayed, but no measure state is inferred.

**Placement:** all dimensions use the owning staff's `u`. Candidates are generated above the head first (centred, then horizontal nudges), then below, to the sides, and in higher vertical tiers, with every box clamped to the image. Deterministic ordering is top-to-bottom, then x, then notehead id. The score prioritises zero label-label overlap, then zero notehead overlap, then low ink, line/barline coverage and displacement. If no clean candidate exists inside the search limits the least-obstructive candidate is used and marked. Chords retain one placement per notehead. Optional leader lines are available but off by default because a thin vertical connector can be mistaken for a stem.

**Rendering and fonts:** Pillow draws anti-aliased dark text with a white stroke halo. DejaVu Sans is preferred; candidates are checked for every character actually used (`A–G`, digits, `♯`, `♭`, `♮`) before selection. An explicit missing font is a `FileNotFoundError`; no usable font is a `RuntimeError`. Default values are `annotation_font_size_u = 1.8`, gap `0.4u`, halo `0.15u`, collision padding `0.15u`, notehead clearance `0.2u`, horizontal search `±3.0u` in `0.7u` steps and vertical search `3.6u` in `0.9u` tiers.

**Tests:** `tests/test_annotator.py` adds **56 tests** in six groups: basic rendering/dimensions/input immutability (including grayscale, BGR and BGRA); label text and accidental precedence (sharp, flat, natural, inherited/effective, association fallback, no double application); edge placement; collision handling (adjacent notes, same-`x` chord seconds, dense beamed passage, four overlapping initial slots, deterministic repeat runs); unresolved/empty/invalid image/geometry/font inputs; and file/debug output plus a real-sample contract smoke check.

**Verified results at Phase 07 delivery:** full suite was **613 collected, 612 passed, 1 xfailed** (39.2 s; the xfail is the pre-existing same-`x` 0.5u chord limitation). The 56 new tests pass; the current suite is 676 collected / 675 passed / 1 xfailed. Test assertions cover shape preservation, byte-identical inputs, label strings, inside-image boxes, non-overlap, determinism, meaningful exceptions and UTF-8 debug output.

**Real sample:** `python -m src.annotator` runs Phases 01→06 and annotates `samples/score.png` at `u = 6 px`: 316 pitch candidates → 309 labels (309 identified, 7 unresolved unlabelled). Statuses: 71 `placed`, 231 `displaced`, 7 `least_obstructive`; 6 labels carry an accidental symbol. No pair of label boxes overlaps in the final run. Labels are 11 px DejaVu Sans with a 1 px halo. The output is `output/annotated_score.png`; the full placement table is `output/debug/annotations.json`. Zoomed crops were inspected under `output/debug/annotated_zoom_*.png`.

**Visual limitations:** at the sample's very small `u`, dense beamed passages and chords require many labels to move below or beside their heads; 7 labels could not avoid all notehead ink and are marked `least_obstructive`. Labels can still sit over staff lines, beams or ledger lines (the halo keeps the text readable), and some displaced labels are less immediately associated with their head than a human would place them. A pitch error inherited from Phase 05/06 is displayed as-is; this phase does not verify musical accuracy. No human readability or label-accuracy score exists. The Phase 09 pipeline calls `plan_and_annotate()`, which uses the same planning/rendering path in one pass.

### 5.40. Phase 08 completion: JSON export (2026-11-14)

**Scope:** Phase 08 only. Phases 01–07 algorithms, thresholds, ground-truth files and existing tests were not changed. The public `annotate_sheet_music()` API was added afterward in Phase 09 and now calls this exporter.

**Implementation:** `src/exporter.py` builds one JSON document from `PageGeometry`, `Notehead`, `PitchResult`, `AccidentalDetectionResult`/`AccidentalAssociation` and `AnnotationPlacement`. It calls the existing model `to_dict()` methods and the existing summary helpers (`pitch_result_summary`, `accidental_summary`, `annotation_summary`); it contains no detection, pitch, accidental-state or label-placement logic. One note record is emitted per physical `notehead_id`; noteheads, pitch rows, association rows and placement rows are merged by ID. Unresolved notes are preserved with `null` pitch fields. Notes are sorted in musical reading order, so the file is independent of the caller's sequence order.

**Schema:** version `1` (matching the existing ground-truth `schema_version` convention). Top-level keys are `metadata`, `summary`, `systems`, `staves`, `notes`, `accidentals`, in that fixed order. Metadata records the generator, source label, image size, page staff space and both bbox conventions; there is no export timestamp. `systems` stores compact staff references; `staves` reuses the staff `to_dict()` minus nested `noteheads`; `notes` is the single authoritative note list. Accidental detection is `null` when unavailable, otherwise the model payload. Full field descriptions are in §3.27.

**Accidental rules:** the exporter never applies accidentals. `explicit_accidental` is the written symbol already produced by Phase 06 (or an associated glyph when state was not applied), and `effective_accidental` is Phase 06's measure-scoped result. `natural_pitch` remains `null` unless Phase 06 preserved it. `pitch` is the supplied spelling; `sounding_pitch` is reported only when Phase 06 state was applied or no sharp/flat needs applying, and is otherwise `null` rather than a second application or a guess. Anchor association rows alone never calculate measure state.

**Writer contract:** `export_annotation_json(data, output_path, *, overwrite=False)` accepts an `AnnotationExport`, a `PageGeometry`, or an already-structured mapping with the required top-level keys. It creates parent directories, validates model IDs/geometry/statuses/JSON values, writes UTF-8 with `ensure_ascii=False`, two-space indentation and a trailing newline, and replaces the destination atomically through a temporary file plus `os.replace`. An existing file is refused unless `overwrite=True`. NumPy scalars are converted; NumPy arrays, non-finite floats and unsupported objects are rejected rather than serialized approximately.

**Tests:** `tests/test_exporter.py` adds **25 tests**. They cover a minimal document; multiple systems/staves; multiple measures; filled/hollow heads; identified pitches; unresolved pitches with `null`s; sharp/flat/natural accidentals; explicit vs effective separation and no double application; annotation `placed`/`displaced`/`least_obstructive` statuses; original coordinates; empty collections; unescaped `♯`/`♭`/`♮`; `json.loads` validity and strict re-encoding; deterministic bytes for reordered inputs; parent-directory creation; invalid input; write failures; NumPy scalars and rejected arrays; no duplicated or omitted heads; and compatibility with existing `to_dict()` output. Expected values are authored from independent synthetic models, not from exporter output.

**Verified results at Phase 08 delivery:** the module had 25 passing tests; the full suite was **638 collected, 637 passed, 1 xfailed**. The current suite is 676 / 675 / 1 after Phase 10. `python -m src.exporter` exports the real sample to `output/notes.json` (~809 KB): 5 systems, 10 staves, 24 measures, 316 note records, 309 identified / 7 unresolved, 294 filled / 22 hollow, 26 accidental glyph candidates (4 classified, 22 ambiguous, 4 associated), 6 sounding changes, 2 inherited notes, and 309 annotation placements (71 `placed`, 231 `displaced`, 7 `least_obstructive`, 6 with accidentals). The file round-trips through `json.loads`.

**Limitations:** serialization proves structure, not musical correctness. Every pitch, accidental and annotation value is inherited from Phases 04–07, so a wrong value is exported faithfully. There is no timestamp, no schema migration mechanism, and schema version `1` is an internal convention rather than a published standard. A `PageGeometry`-only export records `null` pitch/annotation summaries and `null` per-note pitch fields, which is deliberate but means partial exports are distinguishable only by those nulls. The exporter refuses NumPy arrays by design, so caller-added masks/images cannot be embedded. The real sample has no authoritative pitch/accidental ground truth; the contract smoke check is not an accuracy measurement. The Phase 09 pipeline now calls this exporter.

### 5.41. Phase 09 completion: end-to-end integration (2026-11-14)

**Scope:** Phase 09 only. Phases 01–08 algorithms, thresholds, ground-truth files and existing tests were not changed. No recognition algorithm was added. Phase 10 was not started.

**Implementation:** `src/pipeline.py` orchestrates the existing public phase functions in dependency order: preprocess, staff/system/measure geometry, clefs, noteheads, natural pitches, accidental detection, measure-scoped state, label planning/rendering, annotated-image save and Phase 08 JSON export. It does not duplicate detection or alter Phase 01–08 values. `src/__init__.py` re-exports `annotate_sheet_music`, `PipelineResult` and `PipelineError`.

**Public contract:**

```python
annotate_sheet_music(
    image_path,
    output_path=None,       # directory; defaults to "output"
    config=None,            # DetectionConfig
    *,
    debug=False,
    font_path=None,
    leader_lines=None,
    overwrite=False,
) -> PipelineResult
```

`output_path` is deliberately a directory because two primary artifacts and optional per-phase debug files are produced. `overwrite=False` refuses existing primary outputs or a non-empty debug directory before detection starts. The input path is never modified; an output target resolving to the input is rejected.

**Artifacts:** `annotated_score.png` and `notes.json` in the output directory. With `debug=True`, the pipeline also writes `debug/binary.png`, `staff_geometry.png`, `clefs.png`, all seven Phase 04 notehead debug images, `pitches.png`, `pitches.json`, `pitches_report.txt`, `sounding_pitches.png`, `accidentals.png` and `annotations.json`. Every returned path exists and is non-empty.

**CLI:** `main.py samples/score.png --output output` calls only `annotate_sheet_music()`. It supports `--debug`, `--overwrite`, `--font`, `--leader-lines`, `--threshold` and `--otsu`. Missing files, unreadable images, missing staves, bad configuration, existing outputs and write failures print an `error:` message and return status 1; they do not produce an unexplained traceback. `argparse` still handles invalid flags/usage conventionally.

**Tests:** `tests/test_pipeline.py` adds **22 tests**. Coverage includes the public API on a synthetic score and the real 5-system page; nested output-directory creation; annotated image dimensions and input immutability; JSON structure and consistency with every returned note record; page-only `null` conventions; debug enabled/disabled; optional `DetectionConfig` behavior and invalid configuration; missing/unsupported/blank input; staves with no notes; overwrite protection; non-directory output; propagation of a mid-pipeline failure; the accidental fixture through sounding pitches; a direct result-for-result comparison with Phases 01–08 run separately; CLI success; CLI error handling without a traceback. Tests use `tmp_path` and repo-relative fixture paths; no machine-specific path is asserted.

**Verified results:** Phase 09 tests **22 passed**. Full suite **660 collected, 659 passed, 1 xfailed** in 67.86 s (10 pre-existing warnings plus 28 warnings from synthetic fixtures that omit a clef). The real-sample CLI run returns 5 systems, 10 staves, 316 noteheads, 309 identified / 7 unresolved, 26 accidental glyph candidates and 309 labels; it writes `output/annotated_score.png` and `output/notes.json`. This proves integration and structural consistency only: musical accuracy remains unmeasured.

**Limitations:** no pitch/accidental accuracy is claimed; detector, pitch and accidental errors are faithfully propagated. Key signatures, rhythm, rests and mid-system clef changes remain unsupported. The CLI exposes only a threshold/Otsu subset, not every `DetectionConfig` field. The pipeline is synchronous and has no progress reporting for large pages. Debug mode writes many intermediate images and is intended for inspection, not batch throughput. No README exists yet.

### 5.42. Phase 10 completion: QA and optimization (2026-11-14)

**Scope:** Phase 10 only. No recognition algorithm, ground-truth file or expected detection result was changed. Phase 11 was not started.

**Baseline:** at clean commit `5008107`, the full suite was **660 collected / 659 passed / 1 xfailed** in 63.43 s; the real CLI took 22.03 s and wrote an 81,053-byte PNG plus an 809,120-byte JSON file. The baseline artifacts have SHA-256 `dd554a97…b0b05` (PNG) and `24a5526d…3ecf059` (JSON).

**Confirmed bugs:** (1) a debug run could overwrite an input image located under `<output>/debug/`; `_prepare_outputs()` now rejects any input inside the debug directory before detection, with a regression test proving the input bytes remain unchanged. (2) `annotate_sheet_music()` planned annotations and then `annotate_notes()` planned them a second time; the new public `plan_and_annotate()` plans once and returns both placements and pixels.

**Audit:** normal-path input mutation, duplicate/missing records, invalid page bboxes, JSON/schema inconsistencies and coordinate-conversion errors were not reproducible. Empty, nearly blank, tiny and 4-system/8-staff pages, three staff spacings, write failures and CLI errors are now covered by 16 deterministic tests. Remaining risks are documented in `PHASE10_REPORT.md`: no rollback for a PNG written before a failed JSON export, a non-atomic PNG writer, partial up-front config validation, stale debug files, and no inter-process output lock.

**Performance:** stage time fell from **17.644 s to 4.740 s** (**73.1%**); annotation planning/rendering fell from **16.349 s to 3.374 s** (**79.4%**). Three-run median in-process CLI time fell from **20.527 s to 4.617 s** (**77.5%**). Actual CLI wall time fell from **22.034 s to 6.049 s** (**72.5%**). `cProfile` calls fell from 102.4M to 21.0M. Peak working set was 76.7 MiB → 77.1 MiB, effectively unchanged. The PNG and JSON produced after optimization are byte-identical to the baseline.

**Final tests:** **676 collected / 675 passed / 1 xfailed / 56 warnings**. The original Phase 10 run reported 43.81 s; the resume verification re-ran the full suite in 46.14 s. Both runs have identical pass/fail counts.

**Resume performance verification (2026-11-14):** three fresh CLI runs of the committed Phase 09 tree in `output/phase10_head` and three of the current tree produced medians of **22.108 s → 5.424 s** (**75.5%**). A separate instrumented stage run produced a stage sum of **20.003 s → 4.481 s** (**77.6%**) and annotation planning/rendering of **18.818 s → 3.250 s** (**82.7%**). All six PNG/JSON pairs matched the same SHA-256 values above. The method was one process per run, wall-clock timing around `python main.py samples/score.png --output <dir> --overwrite`; the stage run wrapped each pipeline function with `perf_counter`. The final tree was also re-validated with debug mode (16 non-empty artifacts), missing/corrupt inputs (exit 1, no traceback) and a JSON reload (316 unique records, 309 identified, 7 unresolved with null pitch/MIDI/annotation). The xfail remains the strict same-`x` `0.5u` chord-second limitation.

### 5.43. Phase 11 completion: documentation and finalization (2026-11-14)

**Scope:** Phase 11 only. No recognition algorithm, threshold, ground-truth file or test expectation was changed. No Phase 12 was started. The only implementation change is the dependency pin set in `requirements.txt`.

**Documentation:** created `README.md` with the actual pipeline, module responsibilities, Mermaid flow, supported input characteristics, installation for PowerShell and Linux/macOS, the complete CLI flag set, the real `annotate_sheet_music()` signature, a tested API example, output/schema documentation, debug artifacts, dependency strategy and limitations. Updated `PROJECT_CONTEXT.md` and `to-do.md`; created `PHASE11_REPORT.md`.

**Dependencies:** audited actual imports and pinned only the five direct packages: `opencv-python==5.0.0.93`, `numpy==2.5.4`, `matplotlib==3.11.2`, `Pillow==13.0.0` and `pytest==9.2.0`. Matplotlib is both the DejaVu Sans font source and the interactive annotation tool dependency. Transitive packages are intentionally not pinned.

**Clean environment:** created `output/phase11_clean_venv` with Python 3.12.7, installed only `requirements.txt`, and ran `pip check` (no broken requirements). All imported packages resolved from that environment's `site-packages`. The full suite passed **676 collected / 675 passed / 1 xfailed** in 69.28 s. The CLI exited 0 and wrote a readable 717 × 861 RGB PNG (81,053 bytes) and 809,120-byte JSON (schema version 1). Both SHA-256 values match the Phase 10 baseline exactly: `dd554a97…b0b05` and `24a5526d…3ecf059`. The input sample hash remained `8a1b2f1e…0b1e82c`.

**Structural validation:** 5 systems, 10 staves, 24 measures, 316 unique note records, 294 filled / 22 hollow, 309 identified / 7 unresolved, 26 accidental candidates and 309 labels. All seven unresolved records have null pitch, MIDI and annotation. The README API example ran successfully, and a clean-environment debug run wrote all 16 expected non-empty artifacts.

---

## 6. Configuration and Constants

### 6.1. `DetectionConfig` (`src/config.py`)

| Name | Value | Purpose | Used by |
| --- | --- | --- | --- |
| `threshold` | `200` | Binarization threshold | `annotate_sheet_music` → `preprocess_image` |
| `use_otsu` | `False` | Otsu switch | `annotate_sheet_music` → `preprocess_image` |
| `line_kernel_fraction` | `0.25` | Horizontal opening kernel width as fraction of page width | `detect_horizontal_lines` |
| `line_min_width_fraction` | `0.30` | Minimum component width as fraction of page width | `detect_horizontal_lines` |
| `line_merge_gap_fraction` | `0.01` | Max horizontal gap for merging collinear segments | `detect_horizontal_lines` |
| `line_merge_y_px` | `1.5` | Max y difference for merging segments | `detect_horizontal_lines` |
| `same_staff_max_gap_u` | `3.5` | Max gap (in `u`) that keeps lines in one staff | `_cluster_into_staves` |
| `system_break_gap_u` | `9.0` | Gap at or above which a new system starts | `_pair_into_systems` |
| `expected_staff_lines` | `5` | Lines per staff | `_cluster_into_staves` |
| `ledger_min_width_u` | `1.8` | Minimum ledger-line width | `detect_ledger_lines` |
| `ledger_max_width_u` | `4.5` | Maximum ledger-line width | `detect_ledger_lines` |
| `ledger_max_thickness_u` | `0.35` | Maximum ledger-line thickness | `detect_ledger_lines` |
| `ledger_min_distance_u` | `0.9` | Minimum distance from a staff line | `detect_ledger_lines` |
| `ledger_max_attach_u` | `3.5` | Max distance for attaching a ledger to a staff | `_attach_ledger_lines` |
| `barline_coverage` | `0.85` | Required column ink coverage for a barline | `_positions_from_coverage` |
| `barline_max_width_u` | `1.5` | Maximum barline cluster width | `_positions_from_coverage` |
| `barline_merge_u` | `2.5` | Merge distance for double/repeat barlines | `detect_barlines` |
| `brace_margin_u` | `1.5` | Left margin tolerance when filtering barlines | `detect_barlines` |
| `measure_min_width_u` | `1.5` | Minimum measure width | `segment_measures` |
| `measure_edge_tolerance_u` | `3.0` | Right-edge clamp distance | `segment_measures` |
| `clef_search_width_u` | `5.0` | Search-region width from `staff.left` | `clef_search_region` |
| `clef_vertical_margin_u` | `3.5` | Margin above/below the staff | `clef_search_region` |
| `clef_max_start_u` | `4.0` | Max distance of a candidate from `staff.left` | `select_clef_candidate` |
| `clef_min_width_u` | `0.6` | Minimum candidate width (rejects the brace) | `find_clef_candidates` |
| `clef_max_width_u` | `4.5` | Maximum candidate width | `find_clef_candidates` |
| `clef_min_height_u` | `2.2` | Minimum candidate height | `find_clef_candidates` |
| `clef_max_height_u` | `9.0` | Maximum candidate height | `find_clef_candidates` |
| `clef_dot_max_area_u2` | `0.5` | Max area of a dot blob (u²) | `attach_clef_dots` |
| `clef_dot_max_size_u` | `1.6` | Max dot width/height | `attach_clef_dots` |
| `clef_dot_max_gap_u` | `1.2` | Max gap between glyph and dots | `attach_clef_dots` |
| `clef_dot_band_u` | `0.5` | Vertical tolerance around the glyph | `attach_clef_dots` |
| `clef_dot_min_separation_u` | `0.5` | Min vertical dot separation | `attach_clef_dots` |
| `clef_dot_max_separation_u` | `1.6` | Max vertical dot separation | `attach_clef_dots` |
| `clef_dot_align_u` | `0.6` | Max horizontal misalignment of the pair | `attach_clef_dots` |
| `clef_treble_min_height_u` | `4.0` | Minimum plausible G-clef height | `classify_clef` |
| `clef_bass_max_height_u` | `4.0` | Maximum plausible F-clef height | `classify_clef` |
| `clef_line_band_u` | `0.6` | Rows this close to a staff line may be erased | `remove_staff_lines` |
| `clef_line_coverage` | `0.55` | Required row ink coverage to count as a staff line | `remove_staff_lines` |
| `clef_close_kernel` | `3` | Minimum vertical closing kernel (px) | `remove_staff_lines` |
| `clef_template_size` | `64` | Canonical template/glyph canvas | `normalize_glyph`, `load_clef_templates` |
| `clef_min_score` | `0.25` | Minimum NCC score (**provisional**) | `classify_clef` |
| `clef_min_margin` | `0.10` | Minimum lead over the other clef (**provisional**) | `classify_clef` |
| `clef_prior_confidence` | `0.20` | Confidence assigned to a prior fallback | `detect_clefs` |
| `pitch_ambiguity_threshold_steps` | `0.30` | Residual (in diatonic steps) above which a pitch is flagged ambiguous | `classify_pitch` |
| `pitch_lattice_tolerance_u` | `0.20` | Residual (in `u`) above which `identify_pitch` returns `unresolved` instead of a pitch | `pitch_detector._tolerance` |

### 6.2. Other Constants

| Constant | Location | Value / purpose |
| --- | --- | --- |
| `DEFAULT_CONFIG` | `src/config.py` | `DetectionConfig()` |
| `_PALETTE` | `src/staff_detector.py` | 8 BGR colors for per-system visualization |
| `_TEMPLATE_DIR` | `src/clef_detector.py` | `<package>/templates` |
| `_TEMPLATE_FILES` | `src/clef_detector.py` | `{"treble": "clef_treble.png", "bass": "clef_bass.png"}` |
| `_CLEF_COLOURS` | `src/clef_detector.py` | Green for treble, blue for bass, red for conflicts/unknown |
| `LETTERS` | `src/pitch_mapper.py` | `"CDEFGAB"` diatonic letter order |
| `CLEF_BOTTOM_LINE_INDEX` | `src/pitch_mapper.py` | Treble `E4 = 30`; bass `G2 = 18` |
| `PITCH_STATUSES` | `src/models.py` | `("identified", "unresolved", "unsupported_clef", "invalid_geometry")` |
| `SEMITONES` | `src/pitch_detector.py` | Natural-letter semitone offsets `C0 D2 E4 F5 G7 A9 B11` |
| `_STATUS_COLOURS` | `src/pitch_detector.py` | Green identified, orange unresolved, red unsupported clef, magenta invalid geometry |
| `CLEF_CODEPOINTS` | `tools/generate_clef_templates.py` | U+1D11E (G clef), U+1D122 (F clef) |
| `DEFAULT_FONT` | `tools/generate_clef_templates.py` | `C:/Windows/Fonts/seguisym.ttf` |
| Template canvas | `src/templates/*.png` | 128 px longest side, ink = 255 |
| Default binarization threshold | `src/image_processor.py` | `200`, duplicated from config but independent |
| Inversion on save | `src/image_processor.py` | `255 - binary` for the saved PNG |
| `pythonpath` | `pytest.ini` | `.` |
| `testpaths` | `pytest.ini` | `tests` |
| `addopts` | `pytest.ini` | `-q` |

No other numeric constants are shared across modules.

**Phase 04:** the `notehead_*` fields below exist in `DetectionConfig` and are all `u`-relative lengths or dimensionless ratios.

### 6.3. Phase 04 `notehead_*` Configuration

| Name | Current default | Purpose |
| --- | --- | --- |
| `notehead_band_margin_u` | `4.0` | Band extent above/below the staff |
| `notehead_line_max_thickness_u` | `1.2` | Max row thickness treated as a line |
| `notehead_stem_kernel_u` | `2.0` | Vertical opening kernel for stems |
| `notehead_stem_min_height_u` | `1.6` | Minimum vertical run treated as a stem |
| `notehead_stem_max_width_u` | `0.5` | Maximum stem width; rejects stacked-chord runs |
| `notehead_beam_min_width_u` | `1.5` | Minimum beam length |
| `notehead_beam_max_height_u` | `1.5` | Maximum beam thickness |
| `notehead_beam_min_aspect` | `2.4` | Minimum beam width/height |
| `notehead_beam_max_fill` | `0.70` | Max bbox fill for a slanted beam |
| `notehead_cleanup_width_u` / `_height_u` | `0.5` / `0.35` | Ellipse-opening cleanup kernel |
| `notehead_min_width_u` / `_max_width_u` | `0.75` / `2.7` | Head width bounds |
| `notehead_min_height_u` / `_max_height_u` | `0.55` / `1.8` | Head height bounds |
| `notehead_min_area_u2` / `_max_area_u2` | `0.35` / `3.2` | Head ink-area bounds |
| `notehead_min_fill_ratio` | `0.45` | Minimum filled-head fill |
| `notehead_chord_max_height_u` | `2.2` | Tallest merged chord component |
| `notehead_chord_valley_ratio` | `0.80` | Row-valley threshold for chord split |
| `notehead_chord_min_lobe_u` | `0.35` | Minimum lobe height |
| `notehead_ledger_max_height_u` | `0.35` | Max height of a ledger-only stroke |
| `notehead_rest_min_height_u` | `1.7` | Height above which a glyph is rest-like |
| `notehead_rest_max_aspect` | `2.2` | Maximum plausible head aspect |
| `notehead_max_orientation_sin` | `0.80` | Max vertical dominance for template-only hits |
| `notehead_template_min_score` | `0.38` | Minimum NCC peak |
| `notehead_template_scales` | `(0.9, 1.0, 1.1)` | Multi-scale template factors |
| `notehead_template_min_ink_u2` | `0.22` | Minimum ink for a template-only window |
| `notehead_max_component_width_u` | `2.8` | Max underlying component width for a template hit |
| `notehead_beam_component_aspect` | `4.0` | Min component aspect to call it beam residue |
| `notehead_beam_fragment_min_span_u` | `2.0` | Min component width (in `u`) for the beam-fragment gate |
| `notehead_beam_fragment_window_ratio` | `1.5` | Min component width ÷ candidate window width |
| `notehead_beam_fragment_max_height_u` | `1.2` | Max component height (in `u`) for a thin stroke |
| `notehead_beam_fragment_min_aspect` | `2.2` | Min component aspect for the beam-fragment gate |
| `notehead_hollow_ring_max_fill` | `0.55` | Max padded ring fill for a hollow contour |
| `notehead_hollow_ring_pad_px` | `1` | Padding used when measuring ring fill |
| `notehead_hollow_max_hole_u2` | `0.60` | Max enclosed-background area treated as a head hole |
| `notehead_hollow_hole_margin_u` | `0.75` | Wall-search margin around a hole centroid |
| `notehead_hollow_min_interior_gap` | `0.12` | Min open-interior fraction on non-line rows |
| `notehead_hollow_max_wall_run_u` | `1.5` | Max horizontal run for a ring wall (rejects beams/lines) |
| `notehead_hollow_min_ring_side_fill` | `0.33` | Min ink fraction for a box side to count as a ring wall |
| `notehead_hollow_min_ring_sides` | `3` | Min inked sides for hole evidence |
| `notehead_hollow_split_max_gap_px` | `3` | Max gap between hole fragments cut by one line |
| `notehead_hollow_split_max_width_u` | `1.8` | Max union width when merging split hole fragments |
| `notehead_hollow_split_min_interior_width_u` | `0.60` | Hole width at which the split fill cap applies |
| `notehead_hollow_ring_max_fill_split` | `0.85` | Higher ring-fill cap for line-crossed/split holes |
| `notehead_hollow_wall_line_tolerance_px` | `1.0` | Rows this close to a line cannot be chosen as a wall |
| `notehead_fragment_max_width_u` | `0.75` | Narrow-component fragment gate |
| `notehead_fragment_min_narrow_height_u` | `1.0` | Minimum height for the narrow-fragment gate |
| `notehead_fragment_max_height_u` | `2.0` | Tall-component fragment gate |
| `notehead_fragment_max_window_fill` | `0.35` | Max blank-window fill for a tall fragment |
| `notehead_fragment_narrow_window_fill` | `0.30` | Max blank-window fill for a narrow fragment |
| `notehead_nms_dx_u` | `0.45` | Anisotropic NMS x tolerance |
| `notehead_nms_dy_u` | `0.35` | Anisotropic NMS y tolerance |
| `notehead_duplicate_dx_u` / `_dy_u` | `0.60` / `0.70` | Wider duplicate-window for containment pass |
| `notehead_duplicate_containment` | `0.40` | Containment at which near-coincident boxes are one head |
| `notehead_chord_min_dy_u` | `0.40` | Minimum vertical separation for the chord exemption |
| `notehead_lattice_tolerance_u` | `0.30` | Staff lattice gate |
| `notehead_owner_tie_u` | `0.20` | Body-distance tie tolerance before ledger/lattice/staff-id resolution |
| `notehead_owner_ledger_tolerance_u` | `0.25` | Vertical tolerance for a staff ledger segment to support a tied head |
| `notehead_containment_ratio` | `0.80` | Duplicate/overlap containment |
| `notehead_min_confidence` | `0.30` | Minimum accepted confidence |

The exact field names are authoritative in `src/config.py`; this table is a navigation aid, not a second source of truth.

### 6.4. Phase 06 `accidental_*` Configuration

| Name | Current default | Purpose |
| --- | --- | --- |
| `accidental_search_left_u` | `2.5` | Search extent left of the head centre |
| `accidental_search_vertical_u` | `1.5` | Vertical half-band searched around the centre |
| `accidental_note_gap_u` | `0.35` | Minimum gap between the crop and the head centre |
| `accidental_line_kernel_u` | `1.5` | Documented staff-line kernel scale |
| `accidental_close_kernel_px` | `7` | Vertical closing kernel after row removal |
| `accidental_min_width_u` / `_max_width_u` | `0.35` / `1.40` | Candidate width bounds |
| `accidental_min_height_u` / `_max_height_u` | `0.90` / `1.95` | Candidate height bounds |
| `accidental_min_area_u2` / `_max_area_u2` | `0.25` / `2.50` | Candidate ink-area bounds |
| `accidental_min_fill_ratio` / `_max_fill_ratio` | `0.08` / `0.90` | Candidate bbox fill bounds |
| `accidental_template_size` | `64` | Canonical template/glyph canvas |
| `accidental_min_score` | `0.45` | Minimum NCC score |
| `accidental_min_margin` | `0.08` | Minimum lead over the runner-up |
| `accidental_association_gap_u` | `2.5` | Maximum horizontal gap to the head |
| `accidental_association_vertical_u` | `1.5` | Maximum vertical offset to the head |
| `accidental_chord_dx_u` | `0.50` | Horizontal window for chord competitors |
| `accidental_chord_dy_tie_u` | `0.30` | Vertical tie tolerance before reporting ambiguity |
| `accidental_max_notehead_overlap` | `0.50` | Component-area fraction inside a head box that marks it as a head |
| `accidental_head_overlap_tolerance_u` | `0.15` | Glyph/head box overlap tolerated during association |
| `annotation_font_size_u` | `1.8` | Pillow font em size in staff spaces |
| `annotation_label_gap_u` | `0.40` | Gap between the label and its notehead |
| `annotation_halo_width_u` | `0.15` | White text outline thickness |
| `annotation_collision_padding_u` | `0.15` | Extra label-label separation |
| `annotation_notehead_clearance_u` | `0.20` | Extra clearance around every notehead box |
| `annotation_edge_margin_u` | `0.10` | Minimum distance from the image border |
| `annotation_horizontal_step_u` / `_max_u` | `0.70` / `3.00` | Horizontal nudge step and limit |
| `annotation_vertical_step_u` / `_max_u` | `0.90` / `3.60` | Vertical tier step and limit |
| `annotation_leader_line` | `False` | Draw connectors for displaced labels |

No other numeric constants are shared across modules.

---

## 7. Testing

### 7.1. Framework and Layout

- Framework: **pytest 9.2.0**.
- Config: `pytest.ini` (`pythonpath = .`, `testpaths = tests`, `addopts = -q`).
- Files:
  - `tests/__init__.py` (empty package marker)
  - `tests/fixtures.py` (synthetic image + clef + notehead + accidental generator)
  - `tests/test_staff_detector.py` (16 tests)
  - `tests/test_clef_detector.py` (21 tests)
  - `tests/test_notehead_preprocessor.py` (26 tests)
  - `tests/test_notehead_detector.py` (106 tests)
  - `tests/test_notehead_evaluation.py` (37 tests)
  - `tests/test_pitch_mapper.py` (75 tests)
  - `tests/test_pitch_detector.py` (119 tests)
  - `tests/test_pitch_evaluation.py` (53 tests)
  - `tests/test_accidental_detector.py` (74 tests)
  - `tests/test_annotator.py` (56 tests)
  - `tests/test_exporter.py` (25 tests)
  - `tests/ground_truth/` (annotation + pitch-validation README, 116-note notehead annotation and a pending 58-entry pitch-validation file)
- No `tests/conftest.py` exists.

### 7.2. Test Coverage

**Phase 02 — staff, system and measure geometry (16 tests)**

| # | Test | Covers |
| --- | --- | --- |
| 1 | `test_detects_ten_staff_lines_for_one_system` | 10 lines found for a synthetic grand staff; all lines are long |
| 2 | `test_estimates_staff_space` | `u` = 16 on synthetic image |
| 3 | `test_staff_space_tolerates_different_resolutions` | `u` = 12/16/24 within 5% |
| 4 | `test_single_system_has_two_staves` | One system, upper + lower, 5 lines each |
| 5 | `test_multiple_systems_are_separated` | 3 systems, 6 staves, 30 lines, IDs 1–3 |
| 6 | `test_missing_staff_line_is_repaired` | Erasing a line still yields 5 evenly spaced lines |
| 7 | `test_ledger_line_is_not_a_staff_line` | Ledger line detected separately and attached |
| 8 | `test_raises_on_blank_image` | Blank image raises `ValueError` |
| 9 | `test_measures_are_segmented_left_to_right` | 4 measures, contiguous and ordered, ≥ 4 barlines |
| 10 | `test_barlines_span_and_are_detected_on_both_staves` | 3-measure fixture detects barlines within bounds |
| 11 | `test_vertical_stem_is_not_a_barline` | Stem does not create a measure boundary |
| 12 | `test_geometry_is_json_serializable` | `to_dict()` survives `json.dumps`/`loads` |
| 13 | `test_draw_and_save_visualization` | Drawing preserves shape; nested output path is created and saved |
| 14 | `test_real_sample_page_structure` | Sample: 50 lines, 10 staves, 5 systems, `u` ≈ 6, 2 staves/system |
| 15 | `test_real_sample_staff_spacing_is_consistent` | All staff gaps match page `u` within 0.75 px |
| 16 | `test_real_sample_measure_counts_match_printed_numbers` | Measure counts `[3, 6, 5, 5, 5]`, total 24 |

**Phase 03 — clef identification (21 tests)**

| # | Test | Covers |
| --- | --- | --- |
| 1 | `test_search_region_wraps_the_staff_start` | Region starts at `staff.left`, spans `5u`, extends above/below |
| 2 | `test_search_region_is_clipped_to_image_bounds` | Off-image box is clipped and the origin is returned |
| 3 | `test_remove_staff_lines_reconnects_a_cut_glyph` | Line removal plus vertical closing keeps one 50-px-tall component |
| 4 | `test_candidates_reject_brace_and_far_right_glyphs` | Thin brace rejected; leftmost eligible candidate selected |
| 5 | `test_attach_clef_dots_joins_nearby_blobs` | An aligned dot pair widens the candidate and increases its area |
| 6 | `test_select_returns_none_without_candidates` | Empty candidate list → `None` |
| 7 | `test_normalize_glyph_preserves_aspect_and_centers` | 64×64 canvas, 56 px long side, centered, aspect preserved |
| 8 | `test_normalize_glyph_rejects_empty_input` | Ink-free glyph raises `ValueError` |
| 9 | `test_templates_load_as_normalized_pair` | Two 64×64 templates keyed `treble`/`bass` |
| 10 | `test_template_matching_prefers_the_correct_clef` | Self-score ≈ 1.0 and beats the other class by > 0.2 |
| 11–12 | `test_synthetic_clefs_are_classified_from_the_glyph` (2 params × 2 staves) | Printed treble/bass classified from the glyph; swapped fixture keeps the result, sets `clef_conflict`, warns |
| 13 | `test_missing_clef_falls_back_to_the_piano_prior` | No glyph → `source="prior"`, confidence `0.20`, no conflict |
| 14 | `test_ambiguous_margin_falls_back_to_the_prior` | An impossible margin forces the prior path even for a perfect glyph |
| 15 | `test_unknown_glyph_falls_back_to_the_prior` | Implausible 2.5u bar → prior on a piano staff |
| 16 | `test_unknown_glyph_on_single_staff_is_unresolved` | No prior for `"single"` → `clef=None`, `source="unresolved"` |
| 17 | `test_detect_clefs_returns_the_same_page` | Pipeline mutates and returns the same `PageGeometry` |
| 18 | `test_detect_clefs_ignores_a_page_without_systems` | Empty page passes through unchanged |
| 19 | `test_clef_table_and_json_include_clef_metadata` | Table keys; `to_dict()` exposes clef, confidence, source, conflict |
| 20 | `test_draw_and_save_clef_visualization` | BGR overlay shape; nested output directory created |
| 21 | `test_real_sample_assigns_five_treble_and_five_bass_staves` | Sample: 5 treble + 5 bass, all `source="template"`, scores ≥ 0.25, no conflicts |

**Phase 04 — notehead preprocessing, detection and evaluation (152 tests)**

Preprocessing (`test_notehead_preprocessor.py`, 26 tests): band extent/offset/clipping, copy-only guarantees, line and ledger masks, stem and slanted-beam masks, combined suppression, row-limited restoration, debug image files, invalid input and shape mismatches. Fix 1 adds five dense-row regressions: a filled head on a staff line keeps its off-line ink, beamed heads in a high-coverage row survive, a hollow ring crossed by a line keeps its arcs **and** its hole, plain staff rows are still cleared, and the synthetic fixture's lines are still removed while its binary stays byte-identical.

Detection (`test_notehead_detector.py`, 106 tests): template loading, each of the three channels, fusion and evidence omission, filled/line/space/ledger/stem/beam/hollow/whole-note fixtures, chord thirds and separated seconds, anisotropic NMS duplicates, association band/lattice gates, near-tie ownership, end-to-end detection at `u = 6/12/16/24`, multi-system, rests/dots/text/clefs/stem-only/beam-only negatives, binary immutability, JSON, tables, detailed/clean drawing and the seven debug PNGs. Seven audit regressions were added previously: padded ring fill, template-margin classification, stem-fragment rejection, containment duplicate suppression, clean-view style, staff/system selection, and clean-set file names. Step 5 adds 23 items; Fix 2 adds nine beam/head tests; Fix 3 adds eleven hole-channel tests covering no line, ledger crossing, staff-line crossing, interrupted holes, attached stems, hollow chords, filled-gap and extra-line negatives, split-hole merging, the narrow-loop fill-cap guard, and the real-image GT[61]/GT[89]/GT[90] regression. Fix 4 adds eight numeral/text tests (tempo digits, stacked time-signature numerals, genuine heads and a ledger note near both, stacked and displaced chords at a measure start, and a hollow head at a measure start). Fix 5 adds nine beam-bar tests (slanted and sparse bars, heads along a beam, a hollow head under a beam, a chord on a beam, a bar on a ledger line, a head merged with beam ink, and a narrow stem column).

Evaluation (`test_notehead_evaluation.py`, 37 tests): exact, within-tolerance, outside-tolerance and inclusive-boundary matches; configurable tolerance; duplicate predictions; multiple possible matches; one-to-one reuse; deterministic equal-distance ties; different staff IDs; filled/hollow mismatch; per-type metrics; empty GT/predictions; zero-denominator metrics; input-contract validation including the public `Notehead`; JSON round-trip and readiness; malformed schemas, out-of-scope notes, duplicate locations, one staff in two systems and image-bound violations. All fixtures are independent of the detector.

**Phase 05 — pitch identification (75 tests)**

`tests/test_pitch_mapper.py` builds exact synthetic `StaffGeometry`/`Notehead` instances and checks: both clef reference indices; all five lines and four spaces of treble and bass; notes in the space above/below and on one/two ledger lines; B→C octave boundaries; negative diatonic indices; nearest-position rounding; residual/confidence; the ambiguity threshold and its configuration; exact half-step ties; ±1 px errors at `u = 16` and `u = 6`; upper-bass/lower-treble clef selection; explicit clef overrides; missing/unsupported clefs; too few/non-increasing lines; invalid staff space; non-finite centres/lines; wrong staff/system association; output metadata; JSON serialization; summary and empty-input behavior. No real-image annotation is used.

**Phase 05 — status-aware API and overlay (119 tests)**

`tests/test_pitch_detector.py` covers every treble/bass line and space, notes above/below both staffs, one to three ledger lines, B→C octave transitions, the MIDI reference values (including `G2 = 43` and rejection outside 0–127), staff spacings 6/12/16/24 px, slightly uneven lines, sub-pixel and out-of-tolerance centres, the configurable tolerance and its invalid values, missing/unsupported/normalised clefs, every `invalid_geometry` branch, malformed noteheads, two- and three-note chords, `0.5u` seconds, same-`x` heads on different staves and different `x` on one staff, notehead-type independence, batch ordering and unknown staves, duplicate staff ids, JSON records and summary counters, overlay immutability/colour codes/grayscale input/chord ranking/file output, and five integration checks against the real pipeline. The integration checks assert contracts only (one result per detected head, owning staff and clef, MIDI consistent with the pitch string, no accidental strings, detections unchanged), never a pitch-accuracy metric.

**Phase 05 — manual pitch validation workflow (53 tests)**

`tests/test_pitch_evaluation.py` covers natural-pitch parsing (accidentals, malformed strings and MIDI range), entry/schema round-trips and validation rules (blank manual fields, status consistency, non-increasing staff lines, duplicate ids, count mismatches, centres outside the image), deterministic selection (first/last, ledger, extremes, dense passage, both clefs, every unresolved row, preserved coordinates/predictions), error categorization, exact accuracy and grouped counts, the stale-file guard (changed pitch/status/staff/centre, missing detection), report formatting, and the `record`/`finish`/PENDING CLI behaviour. Expected pitches in tests are test-authored synthetic values; no real-score pitch or accuracy is asserted.

**Phase 06 — accidental detection and measure scope (74 tests)**

`tests/test_accidental_detector.py` covers template loading (font + geometric banks), search-region geometry/clipping, row-based line removal, glyph normalization, classification of each symbol from an independent primitive, low-score/near-tie/blank rejection, detection at normal (`1.6u`) and tight (`1.1u`) spacing and at `u = 6/12/16/24`, both clefs, dot/rest negatives, ambiguous glyph reporting, shape gates, page-coordinate boxes, nearest-right association, multiple notes and multiple symbols per measure, chord alignment and ambiguity, unrelated/other-staff heads, a Phase 04 accidental-shaped false-positive head, preservation of head positions, status vocabulary, one association per head, empty input, sharp/flat persistence, natural cancellation in both directions, cross-octave inheritance, barline reset, independent staves/systems, explicit-vs-inherited fields, MIDI ±1 and range errors, chord octave duplicates, no input mutation, output ordering, all `sounding_pitch` formats, the 14-note and 28-note hand-authored fixtures, decoration and natural-score regressions, summary counters, JSON fields, extraction-contract errors, and a real-sample contract smoke test. Expected values are authored in the test/fixture, never derived from the detector. No real-image accidental accuracy is asserted.

**Phase 08 — JSON export (25 tests)**

`tests/test_exporter.py` builds independent synthetic `PageGeometry`/`Notehead`/`PitchResult`/`Accidental*`/`AnnotationPlacement` instances and asserts exact document values. Coverage: a minimal populated document; multiple systems and staves with relationship checks; multiple measures and per-system counts; filled and hollow heads; identified pitch fields and sounding pitch; unresolved pitches retaining `null`s; sharp/flat/natural serialization; explicit-vs-effective separation before and after `apply_accidental_state` with no double application and no input mutation; all three annotation statuses and labels; original page coordinates and bbox conventions; empty staves/notes/accidentals; unescaped Unicode labels; strict `json.loads`/re-encoding with no `NaN`/`Infinity`; byte-identical determinism including reordered inputs; automatic parent-directory creation; refusal to overwrite without `overwrite=True`; invalid types, schema version and missing keys; duplicate IDs and broken geometry; directory-as-output `OSError`; NumPy scalar conversion plus array and non-finite rejection; one record per notehead with no duplicates or omissions; page-only export from `StaffGeometry.noteheads`; structured-document round-trip; compatibility with every existing `to_dict()` field; and a real-sample contract smoke test. Expected values are authored in the test, not read back from exporter output.

### 7.3. How to Run

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m pytest -v
```

Or activate the venv first, then use `python -m pytest`.

### 7.4. Actual Results

Verified on 2026-11-14 after Phase 10:

```
collected 676 items

675 passed, 1 xfailed
```

The single `xfail(strict=True)` is the known limitation where two same-`x` heads `0.5u` apart overlap into one component with no projection valley; it is reported as expected, not as a pass. Engraved chord seconds (horizontally displaced) are detected as two heads.

**Controlled Phase 04 evaluation (not part of pytest):** 14 notes across 2 synthetic systems and both staves (filled, hollow, stemmed, beamed, ledger) → TP=14, FP=0, FN=0, precision=1.000, recall=1.000, F1=1.000. This is synthetic fixture validation, not real-sample accuracy. Real-sample detection counts are 316 heads (294 filled, 22 hollow); real precision/recall/F1 is measured only for the annotated systems (116 + 171 notes) and is reported in §5.27–§5.31.

**Real-image evaluation workflow:** `tools/annotate_noteheads.py preview` writes reference images under `output/annotation/`; `tools/evaluate_noteheads.py` prints an explicit PENDING report (exit code 2) for an empty/draft file. `tests/ground_truth/score_systems_1_2.json` is a human-completed set (116 notes, staff IDs 1–4), so the evaluator wrote `score_systems_1_2_metrics.json`, `score_systems_1_2_report.txt` and `score_systems_1_2_overlay.png` under `output/evaluation/`. Metric values are in §5.27–§5.29.

**Complete-file CLI smoke test (synthetic, not real accuracy):** a temporary independent fixture with four notes produced TP=4, FP=0, FN=0, P/R/F1=1.000 and wrote JSON, text and overlay outputs successfully. This proves the reporting path only.

**Phase 05 pitch mapping (not accuracy):** the status-aware API produced 309 identified pitches from 316 detected candidates: 147 on treble-clef staves and 162 on bass-clef staves; 7 candidates were `unresolved`, none had a missing/unsupported clef or invalid geometry, and 90 identified notes required ledger lines; octaves spanned 2–6, MIDI 41–88, mean localisation confidence 0.646. The legacy `map_page_pitches` still returns a nearest pitch for all 316 heads. These are deterministic geometry outputs from the existing detections, not a pitch-accuracy measurement.

**Phase 05 pitch validation (PENDING):** `tools/validate_pitches.py build` produced `tests/ground_truth/pitch_validation.json` with 58 entries (all 10 staves, both clefs, 19 ledger entries, all 7 unresolved candidates) and left every `expected_pitch`/`is_correct` blank. `tools/evaluate_pitches.py` therefore printed PENDING and exited 2, writing no metrics. As of this verification, 0/58 entries are human-reviewed, so **no pitch accuracy value exists** and Phase 05 must remain pending validation.

**Phase 06 accidental fixture and smoke test (not accuracy):** the independent `make_accidental_score` fixture produced 14/14 notes matched with 6 classified glyphs (3 sharp, 2 flat, 1 natural), 6 explicit associations, 8 sounding changes and 3 inherited notes in one system; two systems produced 28/28 notes, 12 glyphs, 12 explicit, 16 sounding changes and 6 inherited with no state leakage. The real sample produced 316 heads, 26 glyph candidates, 4 classified (1 sharp, 3 flat), 22 ambiguous, 4 associated, 6 sounding changes and 2 inherited. These are contract/geometry outputs; the sample has no authoritative accidental inventory, so **no accidental accuracy is claimed**.

**Phase 07 annotation tests and real-sample output (not readability accuracy):** `tests/test_annotator.py` adds 56 tests; at Phase 07 delivery the full suite was **613 collected, 612 passed, 1 xfailed** (the current suite is 676 / 675 / 1 after Phase 10). The real-sample command produced 309 labels from 309 identified results (7 unresolved unlabelled): 71 `placed`, 231 `displaced`, 7 `least_obstructive`, 6 accidental labels. No pair of final label boxes overlaps. `output/annotated_score.png` is 717 × 861 and the placement table is `output/debug/annotations.json`. The output was inspected at normal size and in 3× crops; some labels sit over staff lines/beams and 7 are `least_obstructive`. Pitch accuracy remains unverified, so annotation correctness inherits every Phase 05/06 error.

**Phase 08 JSON export (not accuracy):** `tests/test_exporter.py` adds 25 tests; at Phase 08 delivery the full suite was **638 collected, 637 passed, 1 xfailed** (now 676 / 675 / 1 after Phase 10). `python -m src.exporter` exports the real sample to `output/notes.json` (809,120 bytes; schema version 1): 5 systems, 10 staves, 24 measures, 316 note records (one per detected head), 309 identified / 7 unresolved, 294 filled / 22 hollow, 26 accidental glyph candidates (4 classified, 22 ambiguous, 4 associated), 6 sounding changes, 2 inherited, and 309 annotation placements (71 `placed`, 231 `displaced`, 7 `least_obstructive`, 6 with accidentals). The file is UTF-8 with readable `♯`/`♭`/`♮`, ends with a newline, and reloads through `json.loads`. This proves serialization only; pitch, accidental and annotation values are inherited from earlier phases and no new accuracy claim is made.

**Phase 09 end-to-end integration:** `tests/test_pipeline.py` adds 22 tests; at Phase 09 delivery the full suite was **660 collected, 659 passed, 1 xfailed**. The real page run through `python main.py samples/score.png --output output --overwrite` returned 5 systems, 10 staves, 316 noteheads, 309 identified / 7 unresolved, 26 accidental glyph candidates and 309 labels, and wrote `output/annotated_score.png` plus `output/notes.json`. The JSON reloads with 316 note records, 309 identified and 7 unresolved, matching the returned models. Debug mode produced all Phase 01–07 artifacts; the page-only export retained the documented `null` pitch/annotation summaries. Integration does not add a musical accuracy measurement.

**Phase 10 QA and optimization:** `tests/test_phase10_edge_cases.py` adds 16 tests; the final suite is **676 collected / 675 passed / 1 xfailed** (43.81 s original run, 46.14 s resumed run). A debug-path input-overwrite bug was reproduced and fixed, single-pass `plan_and_annotate()` removed duplicate label planning, and the measured hot leaf `_intersection_area()` was simplified without changing results. Real CLI time fell from 22.03 s to 6.05 s (resumed medians 22.108 s → 5.424 s); PNG and JSON are byte-identical to the baseline. Full details are in `PHASE10_REPORT.md`.

### 7.5. Important Untested Cases

- The `tools/validate_pitches.py show --window` display path (GUI only) is exercised by writing the inspection PNG, not by a human clicking; the record/finish CLI flow is unit-tested with synthetic pitch values.
- Every function in `src/image_processor.py`: loading, invalid path, grayscale shape/range, binary dimensions/values, `save_binary_image`.
- `preprocess_image` invalid-image handling.
- Single-staff-system warning path.
- Cross-staff barline fallback (the primary path is always taken on both fixtures and the sample).
- Ledger-line false positives from beams.
- Overlapping chord seconds that share ink at the same `x` (tracked by a strict `xfail`); diagonal/displaced seconds are tested.
- Dense real-score chords, beamed groups and text/system numbers.
- Dedicated Phase 04 accidental-glyph false-positive fixture (Phase 06 now covers accidental-shaped components and dot/rest negatives, and the accidental fixture contains one accidental-shaped Phase 04 head).
- Key signatures (not modeled; a busy key signature adjacent to the clef is untested). Phase 06 handles explicit accidentals only.
- Real-image accidental accuracy: the sample has no authoritative inventory, only a contract smoke test with 4/26 candidates classified.
- Accidental association at `u < 6` and at spacings below `1.1u`; the synthetic fixture is rendered at `u = 16`.
- Clef matching on a font other than Segoe UI Symbol (no Bravura fixture).
- A clef change in the middle of a system; only the staff-start clef is examined.
- Key signatures (not modeled; a busy key signature adjacent to the clef is untested).
- Hollow detection at `u = 6` now has the systems 1–2 ledger-chord regression, but page-wide hollow classification outside those systems has no human annotation; resolutions above `u = 24` are untested.
- Real two-system notehead ground truth exists only for the two annotated systems (staff IDs 1–4). Hollow detection is now 6/6 on that set, but page-wide hollow classification outside it is unvalidated (See §5.29).
- Real-image pitch accuracy: Phase 05 was checked only against exact synthetic geometry and the real pipeline's contracts. No human-verified `(notehead, pitch)` ground truth exists, and the 309 identified sample pitches are not an accuracy claim.
- Accidental and key-signature effects on pitch: Phase 06 applies explicit `#`/`b`/`♮` through the Phase 09 pipeline, but key signatures are never interpreted.
- Mid-system clef changes, non-treble/bass clefs (alto, tenor, percussion) and scores where `detect_clefs` returns `None`; pitch mapping rejects those rather than guessing.
- Pitch mapping inherits Phase 04 detection errors: a false-positive head still receives a geometric pitch, and a missed head has no pitch.
- The interactive annotation window on a real GUI backend and the full human workflow (click accuracy, zoom/pan, save/complete) have not been exercised end-to-end; only the headless edit/save path was smoke-tested.
- Annotation-file operations on a completed human file (re-edit, status reversion to draft, comments preservation) are covered by code paths but not by a real human artifact.
- Real-sample beam-line false positives and the residual `(218,727)` hollow false positive (documented, not quantified).
- Phase 07 human readability: placements are judged by deterministic geometry (inside-image, non-overlap, determinism), not by a human readability score or a label-to-head association study. The 3× crops were inspected manually but not scored.
- Phase 07 labels at very dense real chords/beams: 7/309 are `least_obstructive`; no rule was added to merge chord labels or add shared chord labels, because that would violate the one-label-per-notehead contract.
- Phase 07 with a custom `font_path`, a non-DejaVu font, and exotic Unicode coverage beyond `A–G`, digits and `♯`/`♭`/`♮` is not exercised against real score images.
- Phase 07 at `u` values outside the synthetic `u = 16`/sample `u = 6` range, and with per-staff `u` that differs strongly within one page, is untested.
- Phase 08 export of a page whose systems/staves are structurally valid but semantically wrong (e.g. a wrongly paired system) is not detected; the exporter validates structure and IDs, not musical consistency.
- Phase 08 schema migration: only version `1` is accepted, and no upgrader/converter exists. A future schema change must decide whether to bump the version or add optional fields.
- Phase 08 export with a caller-supplied custom mapping is accepted only when it carries the required top-level keys and schema version `1`; arbitrary extra nested objects are validated only for JSON safety, not for schema conformance.
- Phase 08 export of very large pages/head counts and concurrent writers targeting the same path are untested; the writer is atomic per file but there is no inter-process lock.
- Phase 08 timestamp/source policy: `metadata.source` is whatever the caller supplies, and there is intentionally no `exported_at`; reproducibility depends on the caller.
- Phase 09 CLI argument combinations beyond the covered success/error paths (custom font, leader lines and every threshold/Otsu combination) are not all exercised against real pages.
- Phase 09 concurrent runs targeting the same output directory: primary outputs are overwrite-checked, but there is no inter-process lock.
- Phase 09 failure cleanup: if an image or JSON write fails, already-written artifacts are not rolled back.

---

## 8. Known Issues and Limitations

### 8.1. Verified Issues

These were confirmed from the files or from live execution.

- `README.md` exists and is synchronized with the current CLI, API, outputs and limitations.
- The project is a Git repository with a `.gitignore`. Phase 10 is committed as `2b28e70`; the working tree contains the uncommitted Phase 11 README, dependency pins and documentation changes. No Phase 11 commit was created.
- `requirements.txt` pins the five direct dependencies and includes both Pillow and pytest; transitive packages are not pinned.
- A fresh requirements-only environment was verified with the full suite, the CLI, the Python API and all 16 debug artifacts.
- `DetectionConfig.threshold` and `DetectionConfig.use_otsu` are consumed by `annotate_sheet_music()` when it calls `preprocess_image`; direct module demos still use their own defaults.
- `tests/conftest.py` does not exist, despite being listed in the plan.
- `annotate_sheet_music()` exists in `src/pipeline.py`; Phases 06–08 are now called by it and by `main.py`.
- After Phase 02, `StaffGeometry.clef` is `None` and `clef_source` is `"unknown"`; Phase 03 is what fills them in.
- Clef NCC scores on the real sample are low in absolute terms (bass 0.265–0.317, treble 0.396–0.416) because the templates come from a different font than the printed score. Classification relies on the ≈0.12–0.33 class margin.
- `clef_min_score = 0.25` sits only 0.015 below the lowest real bass score (staff 10, 0.265); the value is provisional.
- Clef identification only inspects the staff start. A clef change mid-system would be ignored.
- Notehead rejection of clef glyphs depends on Phase 03 having labelled the staves. Running `detect_noteheads` directly on a page without `detect_clefs` leaves bass-clef-region false positives on the sample (329 detections versus 316 in the production order); `main.py` always runs Phase 03 first. This dependency is covered by a test.
- Key signatures are not detected, so a dense key signature near the clef is not explicitly excluded from the search region (the ≤ `4u` start limit is the only guard).
- Ledger detection returns 119 segments on the sample; it is heuristic and unvalidated.
- `main.py` is now a non-interactive argparse CLI; it no longer shows a Matplotlib window.
- The sample has **no key signature** and only a few inline accidentals. Phase 06 classifies 4 of 26 candidate glyphs (1 sharp, 3 flat) and marks 22 ambiguous; no exhaustive accidental inventory exists. The suspected sharp near `x≈240, y≈305` is actually two stacked hollow chord noteheads. Real accidental accuracy is therefore unmeasured.
- The sample is low resolution: `u` = 6 px, 1 px staff lines, roughly 8 × 6 px noteheads.
- Phase 04 real ground truth is complete for both scopes: systems 1–2 (staff IDs 1–4, 116 notes: 110 filled, 6 hollow) and systems 3–5 (staff IDs 5–10, 171 notes: 158 filled, 13 hollow). Both JSON files are human-completed; neither was generated from predictions. Systems 3–5 were annotated from the prepared crops in `output/annotation/systems_3_5/`; the separated detector candidates were never copied in (§5.32).
- `tools/evaluate_noteheads.py` still exits with an explicit PENDING status (code 2) for any non-`complete` or empty annotation file; this is expected, not a failure. The shipped file is `complete`, so a normal run produces metrics.
- The interactive annotation GUI requires a desktop backend. It was smoke-tested headlessly through its event/save methods, but no full human GUI session or completed annotation artifact exists yet.
- A `complete` annotation file can be re-opened and edited; edits revert its status to `draft`, so evaluation cannot accidentally use stale verification.
- The sample now yields 21 hollow classifications. Only the 7 in systems 1–2 are validated: 6/6 hollow GT plus one FP at `(131.0, 316.0)`. The other 14 lie outside the annotated systems and are not human-validated. A known pre-existing hollow FP at `(218,727)` on staff 9 remains: the template window straddles a stem/flag fragment and the upper-right edge of a filled head, producing a ring-like inner-background score. It is not separable by the current evidence without an unvalidated context gate.
- Residual beam-line false positives remain near staff 7 `(349–362, 591/595)` and staff 8 `(81/84/87, 665)`, `(131/135/138, 669)`, `(153/156/159, 665)`. NMS collapses each run but at least one box per run can survive. They are documented rather than hidden by a beam-specific gate.
- The earlier claim that all five bass staves have zero hollow heads was incorrect: bass staves 4, 6 and 8 contain genuine hollow heads. Bass staves 2 and 10 contain none in this image; no threshold was lowered to force detections.
- Overlapping chord seconds at the same `x` can merge before NMS because the shared ink forms one component; the row-projection splitter needs a clear two-lobe valley. This is the single strict `xfail`; displaced engraver-style seconds are detected.
- Hollow detection at `u = 6` remains difficult: the real sample yields 21 hollows, but only the 7 in systems 1–2 were evaluated (6 GT matches plus 1 FP), and one further known FP at `(218,727)` is outside the annotated systems. Filled heads at `u = 6` are covered by tests.
- The default lattice tolerance (`0.3u`) cannot reject an off-lattice answer on an exact `0.5u` lattice (maximum error `0.25u`). The gate is implemented and tested with a stricter tolerance.
- There is no explicit in-band mask for system numbers, tempo text or the brace; exclusion relies on band cropping and shape filters.
- Phase 05 pitch mapping is implemented but has no real-image pitch ground truth. It assigns a pitch to every Phase 04 detection, including documented false positives, so pitch counts inherit detection errors.
- Pitch mapping is strict about clefs: `staff.clef=None` or an unsupported clef raises unless an explicit `clef=` is supplied. It never assumes upper=treble/lower=bass. This is safer but means a page with unresolved clefs cannot be pitched automatically.
- At `u = 6 px`, a 1 px centre error is 0.33 diatonic step. The 0.30-step ambiguity threshold therefore flags 86 of 316 sample pitches. Flagged notes still receive their nearest pitch; the flag is a review signal, not a silence. The status-aware API instead rejects only centres beyond `0.20u`, which are 7 of 316.
- Ledger support is derived from the uniform half-space lattice and the `staff_space` estimate; the `StaffGeometry.ledger_lines` list is not consulted, so a missing/extra detected ledger segment does not change the pitch.
- Explicit accidental symbols are applied through `src/accidental_detector.py` (`apply_accidental_state`); `main.py` and `src.pipeline` use the sounding results. Key signatures are never applied.
- Phase 06 is conservative on the real sample: 22/26 candidate glyphs are `ambiguous`, and 4 are associated. The synthetic fixture at `u = 16` classifies 6/6, so the gap is a resolution/limit-of-evidence issue, not a claimed real-image result.
- Phase 06 state application covers the explicit-symbol-before-chord-resolution rule, but a separate accidental printed for each member of a wide chord column is not modelled beyond the local search windows.
- Phase 07 is called by `src.pipeline`; after Phase 10 the pipeline uses `plan_and_annotate()` so placement is computed once. `python -m src.annotator` remains a standalone module demo.
- Phase 07 labels are only 11 px at the sample's `u = 6`: 231/309 are `displaced`, and 7 are `least_obstructive` because no overlap-free candidate exists within the search limits. The halo keeps the text legible over staff ink, but association between a displaced label and its head can be non-obvious. No human readability score exists.
- Phase 07 displays whatever pitch Phase 05/06 produced. A wrong pitch is rendered confidently; annotation correctness inherits every upstream detection/pitch/accidental error.
- `AnnotationPlacement` records box placements but no leader-line geometry; leader lines are optional and off by default because a thin vertical connector can resemble a stem.

### 8.2. Documentation Drift and Synchronization Notes in `to-do.md`

Verified drift between the roadmap text and the implementation:

- D1 says `u` is measured **per staff**; the code measures one page-wide `u`.
- D3 says barlines use a vertical `1 × 3u` opening with height ≥ 4u; the code uses **column coverage ≥ 0.85** over the system band.
- D3 says ledger lines are short runs `< 8u`; the code uses **1.8u–4.5u**.
- D7 listed `pipeline.py` and `conftest.py` as not existing; `src/pipeline.py` now exists, while `tests/conftest.py` still does not.
- `to-do.md` §04.0 is the approved Hybrid Detection baseline and is now implemented; §04.6 records the verified evidence and the two open items (real ground truth and overlapping chord seconds). Keep them synchronized if the implementation changes.

Resolved drift (kept here only as history): the earlier Phase 03 template-construction wording was superseded by canonical 128 px templates plus per-glyph normalization. The earlier "sample has no accidentals" claim was replaced first by "at least one inline sharp observed", and that suspected sharp was later shown to be two stacked hollow chord noteheads. The current accurate wording is "no key signature, no authoritative accidental inventory, real accidental accuracy unmeasured", as recorded in §8.1 and `to-do.md` §06.6.

The implementation is authoritative. Update the roadmap when those areas are touched.

### 8.3. Potential Risks (not observed, but plausible)

- A system with three staves (organ-style) or an odd staff count is paired incorrectly; only a warning is emitted.
- Two consecutive missing staff lines could be reconstructed at the wrong position.
- Per-staff barlines plus vertically aligned stems could still create false barlines in the fallback.
- The 3u right-edge clamp could merge a genuinely narrow final measure.
- Page-wide `u` breaks if staff sizes differ within one image.
- Ledger detection may classify short beams or beam fragments as ledger lines.
- Barline thresholds were tuned on one sample and one synthetic generator.
- Clef matching uses one font (Segoe UI Symbol); a score printed with a different music font may score below `clef_min_score` and silently fall back to the piano prior.
- The F-clef dot attachment could absorb unrelated small blobs that happen to form a ~1u vertical pair inside the search region.
- With no key-signature model, a missing clef leaves the key signature as the leftmost candidate, which will then be classified (and likely rejected) as a clef.
- `clef_conflict` only compares against the piano prior; it cannot detect a wrong classification that happens to agree with the prior.
- Phase 04 hybrid fusion can count one physical head several times (component, contour and template proposals); the anisotropic NMS plus containment pass must merge them without collapsing chord seconds. A low-containment fragment straddling two glyphs can still evade both passes.
- Removing a 1 px staff line through a 6 px head can split or notch it; if the template channel is weak, the head may be missed or mistyped. The original binary must therefore stay available for line-aware fill measurement.
- A row-limited closing can still fill a hollow ring and flip `filled` vs `hollow`; the class is reported with confidence, and the centre should remain usable.
- The ellipse opening is cleanup only: residual stems, beams, flags or line fragments can survive and inflate a candidate, so morphology alone must never justify acceptance.
- The ±4u staff bands overlap by design; the deterministic `(d_body, lattice_error, staff_id)` rule assigns each head once, but a genuine cross-staff or midpoint ledger note may be owned by the nearer staff and should be flagged rather than duplicated.
- Chord seconds (`0.5u`) can merge into one component at `u = 6 px`; anisotropic NMS plus template peaks reduce but do not eliminate misses.
- The Phase 02 `ledger_lines` heuristic (119 noisy segments) may add spurious rows to the line mask; ledger rows must remain optional support, never a mandatory filter.
- Whole/half rests and augmentation dots are the most likely Phase 04 false positives; dedicated negative fixtures now exist for rests and dots, but clef/barline/text still rely on shape and region gates.

### 8.4. Unsupported Musical Notation (Initial Scope)

Key signatures, time signatures (not interpreted), chords as harmonic units, rhythm/duration, rests, ties, slurs, articulations, dynamics, repeats (only as merged barlines), tuplets, grace notes, cross-staff notation, handwritten or photographed scores. Clef support is limited to G and F clefs at the staff start; alto/tenor (C) clefs, percussion clefs, octave-transposing clefs and mid-system clef changes are not modeled.

### 8.5. Image Quality Assumptions

- White or near-white background; dark ink.
- Reasonably uniform illumination.
- Staff lines present and mostly continuous (repair exists but is limited).
- Sharp enough for glyph work. `u` = 6 px is workable for geometry but marginal for notehead template matching; `u ≥ 8` is preferred.

---

## 9. Development Conventions

### 9.1. Observed Conventions

- **Type hints:** used in all new modules (`src/config.py`, `src/models.py`, `src/staff_detector.py`, `tests/`). `src/image_processor.py` and `main.py` are partially typed.
- **Docstrings:** module docstrings and public function docstrings with Args/Returns/Raises in the newer modules.
- **Naming:** `snake_case` functions and variables, `PascalCase` dataclasses, `_leading_underscore` for private helpers, `UPPER_CASE` for constants.
- **Configuration:** frozen dataclass + `DEFAULT_CONFIG`; thresholds in units of `u`, not raw pixels.
- **Error handling:** explicit exceptions with the offending path or reason (`FileNotFoundError`, `ValueError`, `IOError`); `RuntimeWarning` for recoverable structural anomalies.
- **Data flow:** small pure functions returning dataclasses or NumPy arrays; one module per pipeline stage.
- **Tests:** synthetic fixtures for exact assertions; `pytest.approx` for floats; `tmp_path` for file output; real sample only for structural regression tests.
- **Visualization:** overlays drawn on a copy of the original; per-system color palette; debug PNGs saved under `output/debug/`.

### 9.2. Recommended Rules for Changes

1. Keep geometric thresholds in `DetectionConfig` and in units of `u`.
2. Do not duplicate constants between modules; fix the binarization/config duplication rather than adding more.
3. Keep public functions free of I/O except explicit load/save helpers.
4. Preserve the foreground=255 convention internally; invert only when saving for viewing.
5. Add a synthetic fixture before implementing a detector.
6. Assert structural invariants (5 lines/staff, 2 staves/system, line count) in tests.
7. Document any change to a shared dataclass in both this file and `to-do.md`.

---

## 10. Next Steps

### 10.1. Next Incomplete Phase

**Phase 11 is complete**. Phase 12 is defined as a planning document in `PHASE12_PLAN.md` and is **planned only**; no implementation, human review, or accuracy claim exists. The README, dependency pins, clean-environment verification and reporting are documented in §5.43 and `PHASE11_REPORT.md`. `src.pipeline.annotate_sheet_music()` and `main.py` run Phases 01–08 in one call. The remaining work is musical validation, not a new feature phase: Phase 05 pitch identification remains pending human review (0/58), and real-image accidental accuracy remains unmeasured. Real-image notehead accuracy is measured on the annotated systems (see 5.27–5.31). See `to-do.md` §04.8–§04.18, §05.5–§05.7, §06.6, §07, §08, §09 and §11. Sections 10.2–10.7 are retained as the completed Phase 04 reference.

### 10.2. Objective

Detect filled and hollow noteheads, including chords and ledger-line notes, without confusing stems, beams, rests, dots, clefs or text.

### 10.3. Expected Input

- The binary image from `preprocess_image()`.
- A `PageGeometry` from `detect_staff_geometry()` with clef metadata from `detect_clefs()`, giving per staff:
  - `bbox`, `line_y` (5 lines), `staff_space` (`u`),
  - `position`, `clef`, `measures`, `system_id`,
  - `ledger_lines` (heuristic; useful as optional mask support, never a mandatory filter).

### 10.4. Expected Output

For every detected notehead, at minimum:

- page-space center `(x, y)`,
- bounding box `(left, top, right, bottom)` inclusive, in page coordinates (`width = right - left + 1`, `height = bottom - top + 1`),
- confidence and `source` (`"component"`, `"contour"`, `"template"`, `"fused"`); contour-only detections are valid,
- independent `evidence`: `template_score`, `component_score`, `contour_score` when that channel proposed (omit absent keys; never zero-fill), plus separate diagnostics,
- exactly one owning `staff_id` / `system_id`; overlapping ±4u bands are resolved deterministically and a head is never listed under two staves,
- measure index,
- filled vs. hollow class.

Downstream, Phase 05 converts `y` to a pitch using the staff's clef (treble bottom line E4, bass bottom line G2).

### 10.5. Dependencies on Completed Work

- Phase 01 binary image with preserved staff lines (threshold 200).
- Phase 02 staff/system geometry, `u`, measures and ledger lines.
- Phase 03 `clef` on every staff.
- `src/config.py` for new `notehead_*` thresholds — **implemented**.
- `src/models.py` for the additive `Notehead` dataclass and `StaffGeometry.noteheads` — **implemented**.
- `tests/fixtures.py` — notehead, rest, dot and accidental drawing helpers — **implemented**.
- Templates `notehead_filled.png` / `notehead_hollow.png` and `tools/generate_notehead_templates.py` — **implemented**.

### 10.6. Implementation (done)

Official approach: **Hybrid Detection** — three complementary channels, fused with evidence preserved. The numbered pipeline below is what `src/notehead_preprocessor.py` and `src/notehead_detector.py` now implement.

1. Work on staff-band **copies** only; never mutate the input binary. Keep the original for line-aware fill measurement and restoration.
2. Suppress staff/ledger/beam strokes with horizontal morphology restricted to known `line_y` rows, and stems/barlines with vertical morphology. Bridge only the erased rows (≤ `0.35u` closing); do not blanket-close hollow heads.
3. **Connected Components channel:** staff-line and stem/beam suppression runs first as a separate step. The small ellipse opening is **only initial cleanup** and does not reliably remove all stems, beams or line fragments. Components/contours supply the bbox and centroid for filled heads.
4. **Contours + Hierarchy channel:** child-hole test plus line-aware ring fill for hollow heads; use `fitEllipse`/extent/solidity as validation. Contour-only detections are valid (`source="contour"`).
5. **Template channel:** multi-scale NCC (`0.9u/1.0u/1.1u`) with independent filled and hollow templates; keep the score as evidence and confidence, not as the sole detector.
6. Fuse proposals. Preserve `template_score`, `component_score` and `contour_score` independently (omit absent keys; never zero-fill). `source` is `"component"`, `"contour"`, `"template"` or `"fused"`. Suppress duplicates only when `|dx| ≤ 0.45u` **and** `|dy| ≤ 0.35u`; this supersedes the old `0.8u` radius. Chord seconds (`0.5u`) must stay separate.
7. Validate size/aspect/fill/lattice and reject thin beam fragments whose component is several head widths long, then associate using **both** staff-band proximity (`top - 4u` … `bottom + 4u`) **and** lattice compatibility (`|y - (top + k·u/2)| ≤ 0.3u`) as hard gates; reject if either fails. Bands overlap, so resolve ownership deterministically by `(d_body, lattice_error, staff_id)` on the fused head and keep one global ownership map: each physical head belongs to exactly one staff.
8. Draw boxes and centres; save `output/debug/notehead_band.png`, `notehead_line_mask.png`, `notehead_suppressed.png`, `notehead_restored.png`, `notehead_candidates.png`, `notehead_detected.png`, `notehead_rejected.png`.

### 10.7. Key Challenges (verified during implementation)

- At `u` = 6 px a notehead is only ≈ 8 × 6 px, so template matching and NMS are coarse and stems/beams dominate.
- Removing staff lines cuts noteheads in half; the row-limited restoration is the critical part, and the template channel is the safety net.
- Chords stacked at a second (`0.5u`) share almost the same `x` and may touch, becoming one component; anisotropic NMS must keep them.
- Beams and stems create elongated components that must not be mistaken for notes.
- Whole notes (hollow) look like thick rings and are small at this resolution; closing can fill the hole.
- The sample's ledger detection is noisy (119 segments), so ledger lines are optional mask support, never a trusted filter.
- Filled/hollow fusion can double-count one head across channels; evidence separation plus anisotropic NMS must prevent that.
- Acceptance requires ≥ 95% recall on synthetic fixtures **and** zero stems/beams/rests/dots/clefs/text reported as noteheads. Synthetic recall is verified at 14/14; rests/dots negatives are verified; clef/text remain heuristic.

**Phase 04 is implemented, audited and tested, with an independent manual-annotation/evaluation workflow.** Real notehead ground truth exists for systems 1–2 (116 notes) and systems 3–5 (171 notes). After Fix 7 (dot/notch artifacts) the evaluations report detection P 0.967 / R 1.000 / F1 0.983 (1–2, unchanged) and P 0.872 / R 1.000 / F1 0.932 (3–5) with zero type errors. Same-`x` touching chord seconds, residual beam false positives and a small number of hollow false positives remain open; they are documented in 5.23–5.31 and section 8. **Phase 05 is implemented (see 5.26); Phase 06 is implemented (see 5.38) and is called by the Phase 09 pipeline.**

---

## 11. Commands and Environment

### 11.1. Environment (verified)

- OS shell: Windows PowerShell.
- Virtual environment: `.venv/`.
- Python: 3.12.7.
- pip: 24.2.
- Activation script exists: `.venv\Scripts\Activate.ps1`.

### 11.2. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 11.3. Install Dependencies

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins `Pillow` directly, includes `pytest`, and pins the other direct dependencies; see §5.43. There is no separate development requirements file.

### 11.4. Run the End-to-End CLI (Phases 01–08)

```powershell
.venv\Scripts\python.exe main.py samples/score.png --output output --overwrite
```

This writes `output\annotated_score.png` and `output\notes.json`; it does not open a GUI. Add `--debug` to write the 16 inspection artifacts under `output\debug`. Verified output (abridged):

```
Input: samples\score.png
Page: 5 systems, 10 staves, 316 noteheads
Pitches: 309 identified, 7 unresolved
Accidentals: 26 glyph candidates, 309 labels placed
Annotated image: output\annotated_score.png
JSON: output\notes.json
```

This is a structural result, not a pitch-accuracy measurement. Seven unresolved results receive no pitch or label.

### 11.5. Run the Phase 02 Demo

```powershell
.venv\Scripts\python.exe -m src.staff_detector
.venv\Scripts\python.exe -m src.staff_detector samples/score.png output/debug/staff_geometry.png
```

It prints a page summary and writes the overlay PNG.

Verified summary:

```
page 717x861
u=6.00px
systems=5
staves=10
lines=50
  S1: upper+lower, measures=3, barlines=4
  S2: upper+lower, measures=6, barlines=7
  S3: upper+lower, measures=5, barlines=6
  S4: upper+lower, measures=5, barlines=6
  S5: upper+lower, measures=5, barlines=6
```

### 11.6. Run the Phase 03 Demo

```powershell
.venv\Scripts\python.exe -m src.clef_detector
.venv\Scripts\python.exe -m src.clef_detector samples/score.png output/debug/clefs.png
```

It prints one record per staff and writes the overlay PNG.

Verified summary (first four rows):

```
{'staff_id': 1, 'system_id': 1, 'position': 'upper', 'clef': 'treble', 'confidence': 0.412, 'source': 'template', 'conflict': False}
{'staff_id': 2, 'system_id': 1, 'position': 'lower', 'clef': 'bass', 'confidence': 0.317, 'source': 'template', 'conflict': False}
{'staff_id': 3, 'system_id': 2, 'position': 'upper', 'clef': 'treble', 'confidence': 0.416, 'source': 'template', 'conflict': False}
{'staff_id': 4, 'system_id': 2, 'position': 'lower', 'clef': 'bass', 'confidence': 0.317, 'source': 'template', 'conflict': False}
```

All 10 staves are assigned by template matching with `conflict=False`.

### 11.7. Regenerate the Clef Templates

```powershell
.venv\Scripts\python.exe tools\generate_clef_templates.py
.venv\Scripts\python.exe tools\generate_clef_templates.py --font C:/Windows/Fonts/seguisym.ttf --size 128
```

Writes `src/templates/clef_treble.png` and `clef_bass.png`. Not needed at runtime.

### 11.8. Run Tests

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m pytest -v
```

Verified result: 676 collected, 675 passed, 1 xfailed (no failures, skips or errors; warnings come from synthetic fixtures that omit a clef). The `xfail` is the strict same-`x` `0.5u` chord-second limitation.

### 11.9. Create and Inspect the Annotation Reference

```powershell
.venv\Scripts\python.exe tools\annotate_noteheads.py init
.venv\Scripts\python.exe tools\annotate_noteheads.py preview
```

`init` writes `tests/ground_truth/score_systems_1_2.json` as an empty pending template and refuses to overwrite an existing file without `--force`. `preview` writes the full-page and 4× per-system reference images under `output/annotation/`.

### 11.10. Open the Manual Annotator and Run Evaluation

```powershell
.venv\Scripts\python.exe tools\annotate_noteheads.py annotate
.venv\Scripts\python.exe tools\evaluate_noteheads.py
```

The annotator needs a desktop GUI backend and displays the original image with Phase 02 staff/system overlays. Left click adds a centre; `f`/`h` choose filled/hollow; `s` saves a draft; `c` marks the file complete only when every scoped staff has at least one note. The evaluator prints an explicit PENDING report and exits with code 2 while the file is not complete; it does not run detection or invent metrics in that case.

Currently verified: `tests/ground_truth/score_systems_1_2.json` holds a human-completed 116-note set (110 filled, 6 hollow, staff IDs 1–4), so the evaluator ran the pipeline and wrote `output/evaluation/score_systems_1_2_metrics.json`, `_report.txt` and `_overlay.png`. The latest report is 119 predictions in scope (of 316 page-wide), detection/classification TP/FP/FN **116/3/0**, P **0.975**, R **1.000**, F1 **0.987**; filled 110/2/0 (F1 0.991); hollow 6/1/0 (F1 0.923); type errors **0**; mean matched distance **1.22 px** (max 2.69 px). These values are real-image measurements for systems 1–2 only. Systems 3–5 (`tests/ground_truth/score_systems_3_5.json`, 171 human notes) evaluate to 171/25/0 and P 0.872 / R 1.000 / F1 0.932 after Fix 7.

### 11.11. Review and Evaluate Pitch Validation

```powershell
.venv\Scripts\python.exe tools\validate_pitches.py list --staff 1
.venv\Scripts\python.exe tools\validate_pitches.py show --staff 1 --notehead 37
.venv\Scripts\python.exe tools\validate_pitches.py record --staff 1 --notehead 37 --expected <pitch>
.venv\Scripts\python.exe tools\validate_pitches.py finish --annotator "Reviewer"
.venv\Scripts\python.exe tools\evaluate_pitches.py
```

`build` has already written `tests/ground_truth/pitch_validation.json` (58 entries, all expected pitches blank). `show` writes an inspection panel under `output/validation/` whose score crop is unmodified; the orange ring only locates the reviewed head and the prediction appears in the side panel. `record` stores what the reviewer read from the score; `finish` refuses while any entry is blank. Until `finish` succeeds, `tools/evaluate_pitches.py` prints **PENDING** and exits 2, and no accuracy is reported. After completion it writes `output/evaluation/pitch_validation_metrics.json` and `pitch_validation_report.txt`.

### 11.12. Run Phase 06 Accidental Detection

```powershell
.venv\Scripts\python.exe -m pytest tests\test_accidental_detector.py -v
```

The module is not called by `main.py` yet. A direct smoke run on the sample is:

```python
from src.accidental_detector import (
    accidental_summary, apply_accidental_state, detect_accidentals,
)
from src.clef_detector import detect_clefs
from src.image_processor import preprocess_image
from src.notehead_detector import detect_noteheads
from src.pitch_detector import identify_pitches
from src.staff_detector import detect_staff_geometry

binary = preprocess_image("samples/score.png")["binary"]
page = detect_clefs(binary, detect_staff_geometry(binary))
heads = detect_noteheads(binary, page)
staves = list(page.iter_staves())
pitches = identify_pitches(heads, staves)
detection = detect_accidentals(binary, heads, staves)
sounding = apply_accidental_state(pitches, detection.associations)
print(accidental_summary(detection, sounding))
```

Verified sample output: `glyph_candidates=26`, `classified=4` (1 sharp, 3 flat), `uncertain=22`, `associated=4`, `sounding_changed=6`, `inherited_notes=2`. This is a smoke check, not an accuracy metric.

### 11.13. Run the Phase 09 CLI or API

```powershell
.venv\Scripts\python.exe main.py samples/score.png --output output
.venv\Scripts\python.exe main.py samples/score.png --output output --debug --overwrite
.venv\Scripts\python.exe main.py samples/score.png --output output --threshold 200 --otsu
```

The default run writes `output/annotated_score.png` and `output/notes.json`. `--debug` also writes Phase 01–07 artifacts under `output/debug/`. Existing primary outputs are refused unless `--overwrite` is supplied.

```python
from src import annotate_sheet_music

result = annotate_sheet_music(
    "samples/score.png",
    output_path="output",
    overwrite=True,
)
print(result.summary)
print(result.annotated_image_path, result.json_path)
```

The result exposes `page`, `noteheads`, `pitch_results`, `accidental_results`, `annotation_placements` and `debug_paths`. This is the public Phase 09 contract; no earlier-phase module needs to be called separately.

---

## 12. Instructions for Future AI Sessions

1. **Read `PROJECT_CONTEXT.md` first.**
2. **Read `to-do.md`** to understand the current phase and remaining work.
3. **Inspect the actual source files** before changing anything. This document describes the verified state, but code is authoritative.
4. **Never assume documented behaviour exists** without checking the implementation. In particular, `annotate_sheet_music()` lives in `src/pipeline.py`; Phase 11 is complete and no Phase 12 is defined or started.
5. **Do not rewrite working code unnecessarily.** Phases 01–06 pass their tests.
6. **Preserve the existing architecture** unless there is a justified reason: `config.py`, `models.py`, `image_processor.py`, `staff_detector.py`, `clef_detector.py`, and one test module per stage.
7. **Explain complex computer vision algorithms before implementing them** (kernel sizes, coordinate conventions, failure modes).
8. **Write tests for new functionality**, preferably with a synthetic fixture and exact assertions.
9. **Run the complete test suite after changes** (`python -m pytest`) and report the real count.
10. **Update both `PROJECT_CONTEXT.md` and `to-do.md` when completing a phase.**

Additional reminders:

- Internal binary convention is foreground = 255.
- All new geometry thresholds must be expressed in units of `u` and placed in `DetectionConfig`.
- Do not modify `samples/score.png`.
- Keep detailed debug output under `output/debug/`; clean page/staff/system overlays go under `output/clean/`.
- If you change `DetectionConfig`, update the table in Section 6.
- If you change the public API of a module, update Section 3.
- If you add a test, add it to the coverage table in Section 7.

---

## Verification Notes (for this document)

**Verified against the live project:**

- All source files and their contents (Sections 3, 5, 6), including `src/clef_detector.py`, `tools/generate_clef_templates.py` and the shipped templates.
- `pytest` collection and result: **676 collected, 675 passed, 1 xfailed** in the working environment and in the fresh requirements-only environment.
- Python and pinned dependency versions; `requirements.txt` contains five exact direct pins.
- Sample and output image dimensions, artifact sizes and SHA-256 values.
- Presence of `README.md`; absence of `tests/conftest.py`; `.gitignore` and Git metadata are present. The working tree contains uncommitted Phase 11 documentation/dependency changes.
- Live Phase 09 CLI run on `samples/score.png`: 5 systems, 10 staves, 316 noteheads (294 filled, 22 hollow), 309 identified pitches / 7 unresolved, 26 accidental glyph candidates and 309 labels; wrote `output/annotated_score.png` and `output/notes.json`.
- Live Phase 09 debug run on a synthetic fixture produced every debug artifact listed in §5.41 and a page-only export retained null pitch/annotation summaries.
- The pipeline comparison test runs Phases 01–08 separately and asserts identical page, notehead, sounding-pitch, accidental and placement output objects.
- Live Phase 06 smoke run on `samples/score.png`: 316 heads → 26 glyph candidates, 4 classified (1 sharp, 3 flat), 22 ambiguous, 4 associated, 6 sounding changes, 2 inherited; no accuracy claim.
- Phase 06 hand-authored fixture: 14/14 notes and 6/6 glyphs in one system, 28/28 notes and 12/12 glyphs in two systems, with no state leakage.
- Live Phase 07 run on `samples/score.png`: 316 candidates → 309 labels (7 unresolved unlabelled), 71 `placed` / 231 `displaced` / 7 `least_obstructive`, 6 accidental labels, no final label-label overlap; wrote `output/annotated_score.png` and `output/debug/annotations.json`.
- `tools/annotate_noteheads.py preview` generated `output/annotation/annotation_reference.png`, `annotation_system_01.png`, `annotation_system_02.png` and `README.txt` from Phase 02 geometry.
- `tools/evaluate_noteheads.py` evaluated the completed 116-note file and wrote `score_systems_1_2_metrics.json`, `score_systems_1_2_report.txt` and `score_systems_1_2_overlay.png`: detection P 0.975 / R 1.000 / F1 0.987, filled F1 0.991, hollow F1 0.923, 0 type errors.
- The PENDING branch and the complete-file CLI path were exercised by tests and a temporary independent synthetic fixture (4 notes, TP=4/FP=0/FN=0); the latter is not real-image accuracy.
- The annotation document loader was exercised by 37 evaluator tests, including malformed schemas and status readiness.
- The current no-clefts control (`detect_noteheads` without `detect_clefs`) yields 329 page-wide detections versus 316 in the production order; the difference is the bass-clef-region false positives documented in §8.1.
- Sample geometry: 5 systems, 10 staves, 50 lines, `u` = 6, measures `[3, 6, 5, 5, 5]`.
- Sample clefs: 10/10 assigned by template matching (`clef_source="template"`, no conflicts); confidence 0.265–0.416.
- That `DetectionConfig.threshold` and `use_otsu` are forwarded by `annotate_sheet_music()` to `preprocess_image()`.
- That `StaffGeometry.clef` remains `None` and `clef_source` remains `"unknown"` after Phase 02 (Phase 03 fills them in).
- That the Python runtime does not require a font for Phases 01–06: only the PNG templates are read. Phase 07 does require a usable TrueType font (DejaVu Sans preferred) or Pillow's default; the resolver raises `RuntimeError` when none supports the label glyphs.

**Not verifiable from the repository:**

- Whether the CLI behaves identically on every OS terminal; its pytest invocation and error paths are covered, but terminal encoding differs.
- The complete printed content of the score: the title, tempo marking, system numbers and time signature are visible, but no exhaustive accidental/key-signature inventory was enumerated. The suspected sharp near `(240, 305)` is two stacked hollow chord noteheads.
- Real-image accidental accuracy: the sample has no authoritative accidental inventory; only fixture correctness and a 4/26-classified smoke run are verified.
- Real-image notehead precision/recall/F1 outside the annotated systems: metrics exist for systems 1–2 and 3–5, but not for any other image.
- Real-image pitch accuracy: no human-verified notehead/pitch pairs exist; the 309 identified sample pitches are deterministic geometry output, not accuracy.
- Key-signature pitch adjustment (not modelled by design).
- Whether the interactive annotation GUI behaves correctly on a desktop backend; only headless event/save smoke tests were run.
- Accuracy of ledger-line detection (no ground truth).
- Clef classification on scores printed with a different music font (only Segoe-rendered templates exist).
- Behaviour on real scores other than `samples/score.png` (none provided).
- Whether the original source of `samples/score.png` can be re-rendered at higher resolution.

No secrets or credentials are present in the inspected files.
