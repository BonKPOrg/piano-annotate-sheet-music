# PROJECT_CONTEXT.md

> **Purpose:** Primary handoff document for new AI coding sessions.
> **Last verified:** 2026-11-10, against the actual source files and a live pytest run.
> **Read this file first, then `to-do.md`, then the source code.**

## Quick Facts

| Item | Verified value |
| --- | --- |
| Project name | `piano-note-detector` (working directory: `annotate_sheet_music`) |
| Current phase | Phase 02 complete; Phase 03 (clef identification) is next |
| Target public API | `annotate_sheet_music()` — **not implemented yet** |
| Test suite | 16 tests, all passing (`pytest 9.2.0`) |
| Sample input | `samples/score.png`, 717 × 861 BGR PNG |
| Staff spacing `u` | 6 px (measured on the sample) |
| Page structure | 5 systems, 10 staves, 50 staff lines, 24 measures |
| Repository | Not a Git repository (no `.git`) |
| README | Does **not** exist |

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
| OpenCV | 5.0.0 (`opencv-python`) |
| NumPy | 2.5.4 |
| Matplotlib | 3.11.2 |
| Pillow | 13.0.0 (installed via Matplotlib; **not declared** in `requirements.txt`) |
| pytest | 9.2.0 |

### 1.6. Development Approach

Traditional Computer Vision only. No machine learning. Morphology, connected components, column/row projections, template matching (planned for later phases), and geometric reasoning. All geometric thresholds are expressed in multiples of the staff space `u`.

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

**Important:** the scope above is the *target* scope. Only Phases 01–02 (preprocessing and page geometry) are implemented today. Accidentals, noteheads, pitch, annotation, and JSON export do not exist yet.

---

## 3. Current Project Architecture

### 3.1. Directory Structure (actual)

```
annotate_sheet_music/
├── main.py                         # Phase 01 demo (preprocess + Matplotlib)
├── pytest.ini                      # pytest config
├── requirements.txt                # unpinned dependencies
├── to-do.md                        # roadmap and progress tracker
├── PROJECT_CONTEXT.md              # this document
├── samples/
│   └── score.png                   # 717x861 input sample
├── output/
│   ├── binary.png                  # saved binarization (inverted for viewing)
│   └── debug/
│       └── staff_geometry.png      # Phase 02 overlay
├── src/
│   ├── __init__.py                 # empty package marker
│   ├── config.py                   # DetectionConfig
│   ├── models.py                   # geometry dataclasses
│   ├── image_processor.py          # Phase 01
│   └── staff_detector.py           # Phase 02
└── tests/
    ├── __init__.py                 # empty package marker
    ├── fixtures.py                 # synthetic score generator
    └── test_staff_detector.py      # 16 Phase 02 tests
```

Not present, despite being referenced in `to-do.md`: `README.md`, `src/templates/`, `tests/conftest.py`, `clef_detector.py`, `notehead_detector.py`, `pitch_mapper.py`, `accidental_detector.py`, `annotator.py`, `exporter.py`, `pipeline.py`, `.gitignore`.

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

**Dependencies:** `dataclasses` only.

**Caveat verified:** `DetectionConfig.threshold` and `DetectionConfig.use_otsu` are **not consumed anywhere**. `binarize_image()` and `preprocess_image()` define their own defaults. `staff_detector` never reads those two fields.

### 3.4. `src/models.py` — Geometry Data Models

**Responsibility:** Plain dataclasses for detected page geometry. No OpenCV dependency.

| Class | Fields | Notable API |
| --- | --- | --- |
| `HorizontalLine` | `y`, `x_start`, `x_end`, `thickness`, `is_ledger` | `width` property, `to_dict()` |
| `Measure` | `index`, `x_start`, `x_end` | `width` property, `to_dict()` |
| `StaffGeometry` | `staff_id`, `system_id`, `position` (`"upper"`/`"lower"`/`"single"`), `staff_space`, `line_y`, `bbox` (left, top, right, bottom), `measures`, `ledger_lines`, `clef`, `clef_confidence`, `clef_source` | `top`, `bottom`, `left`, `right`, `height`, `to_dict()` |
| `SystemGeometry` | `system_id`, `staves`, `barline_x` | `bbox`, `upper`, `lower`, `to_dict()` |
| `PageGeometry` | `width`, `height`, `staff_space`, `systems` | `iter_staves()`, `staff_count`, `line_count`, `to_dict()`, `summary()` |

**Dependencies:** `dataclasses`, `typing`.

**Note:** `StaffGeometry.clef`, `clef_confidence` and `clef_source` exist but default to `None`, `0.0`, `"unknown"`. They are placeholders for Phase 03.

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

### 3.6. `main.py` — Phase 01 Demo

**Responsibility:** Load `samples/score.png`, run preprocessing, save `output/binary.png`, and show original/grayscale/binary side by side with Matplotlib.

- Hard-coded input and output paths.
- No CLI arguments.
- Calls `plt.show()`, so it blocks until the window is closed and requires a GUI backend.
- Imports only `cv2`, `matplotlib.pyplot`, and `src.image_processor`.

### 3.7. `tests/fixtures.py`

**Responsibility:** Generate deterministic synthetic scores so tests can assert exact geometry.

- `make_blank_image(width=400, height=300) -> np.ndarray` — white grayscale image.
- `make_score_image(...) -> np.ndarray` — grand-staff page with configurable `systems`, `staff_space` (default 16), `measures` (default 4), margins, line thickness, pair gap (6.5u), system gap (11u), measure width (9u), optional stem and ledger line.

**Dependencies:** `cv2`, `numpy`.

### 3.8. `tests/test_staff_detector.py`

16 tests covering line detection, staff/system grouping, barlines, measures, models, drawing, and the real sample. Detailed in Section 7.

### 3.9. `pytest.ini`

```ini
[pytest]
pythonpath = .
testpaths = tests
addopts = -q
```

Ensures `src` and `tests` are importable and only `tests/` is collected.

---

## 4. Implementation Status

Last verified 2026-11-10. **Actual pytest result: 16 passed in 0.71 s.**

| Phase | Feature | Status | Implementation details | Remaining issues |
| --- | --- | --- | --- | --- |
| 00 | Environment and structure | Partial | Python 3.12.7 venv; `src/`, `tests/`, `samples/`, `output/`; deps installed; `requirements.txt` | No Git repo; no `.gitignore`; no `src/templates/`; module skeleton incomplete; versions unpinned; Pillow not declared |
| 01 | Image loading | Done | `load_image()` with BGR output and `FileNotFoundError` | No unit test |
| 01 | Grayscale conversion | Done | `to_grayscale()` | No unit test |
| 01 | Binarization | Done | Fixed inverse threshold 200 by default; Otsu optional | Otsu loses 18/50 lines on the sample; no unit tests for values/dimensions |
| 01 | Preprocess pipeline | Done | Returns original/grayscale/binary dict | No intermediate validation; no debug artifact saving in this module |
| 01 | Binary image export | Done | `save_binary_image()` writes `255 - binary`, creates dirs | Inversion only documented in code |
| 01 | Visualization | Done | `main.py` 3-panel Matplotlib figure | Demo only, no reusable function |
| 01 | Tests | Partial | Line retention covered indirectly by Phase 02 sample test; synthetic fixture exists | Loading, invalid path, grayscale, pixel values, export, dimensions untested |
| 02 | Horizontal line detection | Done | Opening `1 × 0.25W`, CC width filter, collinear merge | Thresholds tuned on one sample |
| 02 | Staff space estimation | Done | Smallest recurring rounded gap, refined by median | Page-wide single `u`, not per staff |
| 02 | Staff and system grouping | Done | Gap ≤ 3.5u same staff; systems paired when gap < 9u; missing-line repair; 5-line window | Assumes two staves per system; only warns otherwise |
| 02 | Barlines | Done | Column coverage ≥ 0.85 over full system; fallback to cross-staff agreement | Relies on grand-staff barlines or both-staff agreement |
| 02 | Measures | Done | Boundaries from barlines; min width 1.5u; right-edge clamp 3u | Indices reset per system; no global measure numbering |
| 02 | Ledger lines | Done (heuristic) | Separate short-run pass; attached to nearest staff | 119 segments on the sample; no ground-truth validation |
| 02 | Geometry models | Done | `PageGeometry`, `SystemGeometry`, `StaffGeometry`, `Measure`, `HorizontalLine` | `clef*` fields are placeholders |
| 02 | Visualization | Done | Color per system, barlines, ledger lines, measure numbers | Output: `output/debug/staff_geometry.png` |
| 02 | Tests | Done | 16 tests | No test for cross-staff fallback or single-staff warning |
| 03 | Clef identification | Not started | Placeholder fields exist | Needs templates and fixtures |
| 04 | Notehead detection | Not started | — | Highest difficulty: `u` = 6 px, chords and stems merge |
| 05 | Pitch identification | Not started | D9 model documented in `to-do.md` | Depends on clef metadata |
| 06 | Accidental detection | Not started | — | Sample contains only a few accidentals (at least one sharp in the system-2 bass staff); no key signature. A dedicated fixture is still required |
| 07 | Note annotation | Not started | Pillow planned | `cv2.putText` cannot render ♯ ♭ ♮ |
| 08 | JSON export | Not started | `to_dict()` methods already exist | No exporter |
| 09 | Main integration | Not started | `annotate_sheet_music()` does not exist | No CLI |
| 10 | QA and optimization | Not started | — | No ground truth or metrics |
| 11 | Documentation | Not started | `PROJECT_CONTEXT.md` exists | No `README.md` |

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

---

## 6. Configuration and Constants

### 6.1. `DetectionConfig` (`src/config.py`)

| Name | Value | Purpose | Used by |
| --- | --- | --- | --- |
| `threshold` | `200` | Intended binarization threshold | **Not read by any module** |
| `use_otsu` | `False` | Intended Otsu switch | **Not read by any module** |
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

### 6.2. Other Constants

| Constant | Location | Value / purpose |
| --- | --- | --- |
| `DEFAULT_CONFIG` | `src/config.py` | `DetectionConfig()` |
| `_PALETTE` | `src/staff_detector.py` | 8 BGR colors for per-system visualization |
| Default binarization threshold | `src/image_processor.py` | `200`, duplicated from config but independent |
| Inversion on save | `src/image_processor.py` | `255 - binary` for the saved PNG |
| `pythonpath` | `pytest.ini` | `.` |
| `testpaths` | `pytest.ini` | `tests` |
| `addopts` | `pytest.ini` | `-q` |

No other numeric constants are shared across modules.

---

## 7. Testing

### 7.1. Framework and Layout

- Framework: **pytest 9.2.0**.
- Config: `pytest.ini` (`pythonpath = .`, `testpaths = tests`, `addopts = -q`).
- Files:
  - `tests/__init__.py` (empty package marker)
  - `tests/fixtures.py` (synthetic image generator)
  - `tests/test_staff_detector.py` (16 tests)
- No `tests/conftest.py` exists.

### 7.2. Test Coverage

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

### 7.3. How to Run

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m pytest -v
```

Or activate the venv first, then use `python -m pytest`.

### 7.4. Actual Results

Verified on 2026-11-10:

```
collected 16 items
tests\test_staff_detector.py ................ [100%]
16 passed in 0.71s
```

### 7.5. Important Untested Cases

- Every function in `src/image_processor.py`: loading, invalid path, grayscale shape/range, binary dimensions/values, `save_binary_image`.
- `preprocess_image` invalid-image handling.
- Single-staff-system warning path.
- Cross-staff barline fallback (the primary path is always taken on both fixtures and the sample).
- Ledger-line false positives from beams.
- Dense chords, beamed groups, rests, dots, text.
- Any Phase 03+ behaviour (not implemented).
- End-to-end `annotate_sheet_music()` (does not exist).

---

## 8. Known Issues and Limitations

### 8.1. Verified Issues

These were confirmed from the files or from live execution.

- `README.md` does not exist.
- The project is not a Git repository; `git status` fails and there is no `.gitignore`.
- `requirements.txt` is unpinned and omits Pillow, although Pillow is installed via Matplotlib.
- `DetectionConfig.threshold` and `DetectionConfig.use_otsu` are not consumed by any module.
- `src/templates/` and `tests/conftest.py` do not exist, despite being listed in the plan.
- `annotate_sheet_music()` and all Phase 03–09 modules do not exist.
- `StaffGeometry.clef` is `None` and `clef_source` is `"unknown"` after Phase 02.
- Ledger detection returns 119 segments on the sample; it is heuristic and unvalidated.
- `main.py` has hard-coded paths, no CLI arguments, and blocks on `plt.show()`.
- The sample has **no key signature** and only a few inline accidentals. Visual inspection confirmed at least one sharp (`♯`) in the bass staff of system 2 (roughly x≈240, y≈305); no exhaustive accidental inventory exists, so a dedicated fixture is still required for Phase 06.
- The sample is low resolution: `u` = 6 px, 1 px staff lines, roughly 8 × 6 px noteheads.

### 8.2. Documentation Drift in `to-do.md`

Verified contradictions between the roadmap text and the implementation:

- D1 says `u` is measured **per staff**; the code measures one page-wide `u`.
- D3 says barlines use a vertical `1 × 3u` opening with height ≥ 4u; the code uses **column coverage ≥ 0.85** over the system band.
- D3 says ledger lines are short runs `< 8u`; the code uses **1.8u–4.5u**.
- D7 lists modules and directories that do not exist yet (templates, pipeline, conftest).
- `to-do.md` states the sample has "no accidentals" (sections 1.6 and 7). Visual inspection shows at least one sharp in the system-2 bass staff, so the roadmap's claim is inaccurate; `to-do.md` should be corrected when Phase 06 starts.

The implementation is authoritative. Update the roadmap when those areas are touched.

### 8.3. Potential Risks (not observed, but plausible)

- A system with three staves (organ-style) or an odd staff count is paired incorrectly; only a warning is emitted.
- Two consecutive missing staff lines could be reconstructed at the wrong position.
- Per-staff barlines plus vertically aligned stems could still create false barlines in the fallback.
- The 3u right-edge clamp could merge a genuinely narrow final measure.
- Page-wide `u` breaks if staff sizes differ within one image.
- Ledger detection may classify short beams or beam fragments as ledger lines.
- Barline thresholds were tuned on one sample and one synthetic generator.

### 8.4. Unsupported Musical Notation (Initial Scope)

Key signatures, time signatures (not interpreted), chords as harmonic units, rhythm/duration, rests, ties, slurs, articulations, dynamics, repeats (only as merged barlines), tuplets, grace notes, cross-staff notation, handwritten or photographed scores.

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

**Phase 03 — Clef Identification** (matches `to-do.md`; Phase 02 is marked Done, Phase 03 Not Started).

### 10.2. Objective

Identify which staff of each system is Treble (G clef) and which is Bass (F clef), and store that metadata on `StaffGeometry`.

### 10.3. Expected Input

- The binary image from `preprocess_image()`.
- A `PageGeometry` from `detect_staff_geometry()`, with per staff:
  - `bbox` (left, top, right, bottom),
  - `line_y` (5 lines),
  - `position` (`"upper"`/`"lower"`),
  - `measures` and `system_id`.

### 10.4. Expected Output

For every staff, populate:

- `clef`: `"treble"` | `"bass"` (or `None` if unresolved),
- `clef_confidence`: float,
- `clef_source`: e.g. `"template"`, `"prior"`, `"fallback"`.

Downstream, Phase 05 uses the clef to choose the pitch reference (Treble bottom line E4, Bass bottom line G2).

### 10.5. Dependencies on Completed Work

- Phase 01 binary image with preserved staff lines (threshold 200).
- Phase 02 staff/system geometry and `u`.
- `StaffGeometry` placeholder fields already exist.
- `src/config.py` for any new thresholds.

### 10.6. Proposed Implementation Direction (not implemented)

1. Define the clef search region for each staff: from `staff.left` to the first measure boundary, vertically expanded by about 2u.
2. Exclude the brace, system number, and time signature using position and size filters.
3. Extract connected components in that region; keep the largest glyph nearest the staff start.
4. Normalize the candidate to a fixed height and template-match G-clef and F-clef templates.
5. Accept the best match above a confidence threshold; otherwise fall back to the piano prior (upper = Treble, lower = Bass) and mark the source as `"prior"`.
6. Flag conflicts (e.g. upper staff matched Bass) instead of silently accepting them.
7. Store `clef`, `clef_confidence`, `clef_source`; warn on unresolved staves.

### 10.7. Key Challenges to Investigate

- At `u` = 6 px, the clef glyph is roughly 25 px tall; template matching needs carefully cropped, resolution-matched templates.
- No `src/templates/` exists and there is no fixture with a clef; both must be created.
- The sample places the brace, clef, key signature (empty) and time signature close together at the left edge.
- The treble clef extends above and below the staff, so a staff-only bounding box will clip it.
- Time signatures and the brace can look like vertical strokes and must not be mistaken for the clef.
- Real clefs vary by music font; a single template may not generalize.
- No ground truth exists for clef positions; the printed score is the reference.

**Do not implement Phase 03 as part of a documentation-only task.**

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

Note: `requirements.txt` does not declare Pillow; it is currently present only because Matplotlib depends on it.

### 11.4. Run the Phase 01 Demo

```powershell
.venv\Scripts\python.exe main.py
```

This writes `output/binary.png` and opens a Matplotlib window; close the window to exit.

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

### 11.6. Run Tests

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m pytest -v
```

Verified result: 16 passed in 0.71 s.

---

## 12. Instructions for Future AI Sessions

1. **Read `PROJECT_CONTEXT.md` first.**
2. **Read `to-do.md`** to understand the current phase and remaining work.
3. **Inspect the actual source files** before changing anything. This document describes the verified state, but code is authoritative.
4. **Never assume documented behaviour exists** without checking the implementation. In particular, `annotate_sheet_music()` does not exist yet.
5. **Do not rewrite working code unnecessarily.** Phases 01–02 pass their tests.
6. **Preserve the existing architecture** unless there is a justified reason: `config.py`, `models.py`, `image_processor.py`, `staff_detector.py`, and one test module per stage.
7. **Explain complex computer vision algorithms before implementing them** (kernel sizes, coordinate conventions, failure modes).
8. **Write tests for new functionality**, preferably with a synthetic fixture and exact assertions.
9. **Run the complete test suite after changes** (`python -m pytest`) and report the real count.
10. **Update both `PROJECT_CONTEXT.md` and `to-do.md` when completing a phase.**

Additional reminders:

- Internal binary convention is foreground = 255.
- All new geometry thresholds must be expressed in units of `u` and placed in `DetectionConfig`.
- Do not modify `samples/score.png`.
- Keep debug output under `output/debug/`.
- If you change `DetectionConfig`, update the table in Section 6.
- If you change the public API of a module, update Section 3.
- If you add a test, add it to the coverage table in Section 7.

---

## Verification Notes (for this document)

**Verified against the live project:**

- All source files and their contents (Sections 3, 5, 6).
- `pytest` collection and result: 16 passed in 0.71 s.
- Python and dependency versions.
- Sample and output image dimensions.
- Absence of `README.md`, `src/templates/`, `tests/conftest.py`, `.gitignore`, and Git metadata.
- Sample geometry: 5 systems, 10 staves, 50 lines, `u` = 6, measures `[3, 6, 5, 5, 5]`.
- That `DetectionConfig.threshold` and `use_otsu` are not read anywhere.
- That `StaffGeometry.clef` remains `None` and `clef_source` remains `"unknown"` after Phase 02.

**Not verifiable from the repository:**

- Whether `main.py` renders correctly on every machine (it requires a GUI backend; not executed during documentation because it blocks on `plt.show()`).
- The complete printed content of the score: the title, tempo marking, system numbers, time signature and the confirmed sharp are visible, but the full accidental inventory was not enumerated.
- Accuracy of ledger-line detection (no ground truth).
- Behaviour on real scores other than `samples/score.png` (none provided).
- Whether the original source of `samples/score.png` can be re-rendered at higher resolution.

No secrets or credentials are present in the inspected files.
