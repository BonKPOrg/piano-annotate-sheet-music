# Phase 10 — Quality Assurance & Optimization Report

**Date:** 2026-11-14  
**Status:** COMPLETE  
**Scope:** Testing, validation, reliability and measured performance optimization only. No new recognition features, no architecture rewrite, and no Phase 11 work.

## 1. Baseline (recorded before source changes)

The repository was clean at commit `5008107 add: phase 9` before any Phase 10 edit.

| Measurement | Baseline |
|---|---:|
| Full pytest collection | 660 |
| Passed | 659 |
| Failed | 0 |
| Skipped | 0 |
| Expected failures | 1 |
| pytest reported time | 63.43 s |
| pytest wall time | 64.71 s |
| Real CLI wall time | 22.03 s |
| Annotated PNG | 81,053 bytes |
| JSON | 809,120 bytes |
| Output SHA-256 (PNG) | `dd554a973a31f4b3411d194ec39bb75becf7d4b6b64c8113d8389d3d4f5b0b05` |
| Output SHA-256 (JSON) | `24a5526d98c57e40ae1711c0b65aae1dc057c509df243a7c3c923f1963ecf059` |

The baseline CLI result was 5 systems, 10 staves, 316 noteheads, 309 identified pitches, 7 unresolved pitches, 26 accidental glyph candidates and 309 labels.

The single expected failure is the pre-existing strict same-`x`, overlapping `0.5u` chord-second limitation. It was not removed, weakened or converted to a pass.

## 2. Correctness and reliability audit

| Finding | Classification | Evidence and disposition |
|---|---|---|
| A debug run could overwrite an input image stored under `<output>/debug/` | Confirmed bug | Reproduced with an input at `out/debug/staff_geometry.png`; `debug=True, overwrite=True` changed its SHA-256. `_prepare_outputs()` now rejects an input inside the debug directory before processing. Regression test added. |
| The pipeline planned annotation placements, then `annotate_notes()` planned the same labels again | Confirmed performance defect | Stage profile measured 8.42 s planning plus 7.93 s duplicate planning. Added `plan_and_annotate()` so one planning pass supplies both the placement table and rendered image. Outputs are byte-identical. |
| Normal pipeline runs mutate the input image | Not reproducible | File SHA-256 is unchanged in tests and in the real run. The debug-path collision above was the exception and is fixed. |
| Duplicate or missing note records | Not reproducible | Real page: 316 noteheads, 316 unique IDs, 316 JSON records, 316 pitch results and 316 accidental associations. Regression test added. |
| Invalid bounding boxes | Not reproducible | Every real-page head satisfies `0 <= left <= right < width`, `0 <= top <= bottom < height`, and inclusive-dimension consistency. Regression test added. |
| Incorrect JSON serialization | Not reproducible | JSON reloads, has the fixed six-key schema, schema version 1, 316 unique IDs, and `null` pitch/MIDI/annotation for all 7 unresolved notes. |
| Incorrect coordinate conversion between inclusive model boxes and half-open label boxes | Not reproducible | Existing annotator/exporter tests pass; the new real-page bbox invariant test passes. No code change was made. |
| Empty and nearly blank images produce unexplained failures | Not reproducible | A 1×1 blank, 8×8 blank, 16×4 blank and a nearly blank page all raise `PipelineError` with the documented “no staff lines” message. Tests added. |
| Very large pages fail | Not reproducible | A 2274×1808, 4-system/8-staff synthetic page completes and writes valid artifacts. Test added. |
| Output collision with `annotated_score.png` can overwrite the input | Not reproducible after guard | Existing canonical-output collision guard works; regression test added. |
| Image/JSON writing failures escape silently | Not reproducible | Simulated image-write `OSError` propagates; CLI catches it and returns 1 without a traceback. Tests added. |
| Image write succeeds but JSON write fails | Potential risk | The image remains on disk if the later JSON export fails. This is the existing partial-artifact limitation, not a new bug. |
| PNG writing is not atomic | Potential risk | Pillow writes the annotated image directly; JSON uses a temporary file plus `os.replace`. A failed PNG write can leave an incomplete file. |
| Only `threshold` is fully validated up front | Potential risk | Other `DetectionConfig` values are validated by the stage that consumes them, so some invalid developer-supplied values fail deeper in the run. |
| Debug runs remove stale files from an older debug set | Potential risk | `overwrite=True` replaces current artifact names but does not clear unrelated stale files in `<output>/debug/`. |
| Concurrent writers to one output directory | Existing known limitation | There is no inter-process lock. |
| Detection, pitch or annotation musical correctness | Existing known limitation | Successful execution and valid JSON are not accuracy measurements. |

## 3. Tests added

`tests/test_phase10_edge_cases.py` adds **16 tests**:

- input under the debug directory is rejected and unchanged;
- input collision with `annotated_score.png` is rejected;
- tiny blank images at 1×1, 8×8 and 16×4 raise the documented error;
- a nearly blank image raises the documented error;
- a large 4-system/8-staff page is accepted and exports correctly;
- pipeline detection and labeling at staff spacings 12, 16 and 24;
- `plan_and_annotate()` matches the separate public planning/rendering calls exactly;
- empty labels return a copied image with no placements;
- real-page IDs, bboxes, pitch/accidental/annotation relationships and unresolved nulls are structurally valid;
- image-write failure propagates and leaves no JSON;
- CLI invalid-threshold handling;
- CLI file-write error handling without a traceback.

No existing test was removed, weakened or modified.

## 4. Performance measurements

### Stage profile, real sample (`samples/score.png`)

| Stage | Before | After |
|---|---:|---:|
| Preprocess | 0.016 s | 0.015 s |
| Staff geometry | 0.032 s | 0.029 s |
| Clefs | 0.013 s | 0.012 s |
| Noteheads | 0.966 s | 1.020 s |
| Pitch identification | 0.006 s | 0.006 s |
| Accidental detection | 0.107 s | 0.098 s |
| Accidental state | 0.006 s | 0.005 s |
| Annotation planning + rendering | **16.349 s** | **3.374 s** |
| Save PNG | 0.035 s | 0.034 s |
| Export JSON | 0.113 s | 0.148 s |
| **Total phases** | **17.644 s** | **4.740 s** |

Annotation planning/rendering improved by **79.4%**. Total stage time improved by **73.1%**.

A resume verification instrumented each pipeline stage with `perf_counter` wrappers and ran the real sample once in the baseline tree and once in the current tree. Stage sums were **20.003 s → 4.481 s** (**77.6%**); annotation planning/rendering was **18.818 s → 3.250 s** (**82.7%**). The wrapper adds negligible overhead, and run-to-run variance explains the difference from the earlier 17.644 s → 4.740 s figures; the direction and magnitude are the same.

### Repeated end-to-end benchmark

Each version was run three times in a separate process against the same sample. The committed Phase 09 tree was extracted with `git archive HEAD` for an identical baseline.

| Run | Phase 09 baseline | Phase 10 final |
|---|---:|---:|
| 1 | 22.498 s | 4.603 s |
| 2 | 20.413 s | 4.617 s |
| 3 | 20.527 s | 4.705 s |
| **Median** | **20.527 s** | **4.617 s** |

Median improvement: **77.5%**.

### Actual CLI

- Baseline: **22.034 s**
- Final: **6.049 s**
- Improvement: **72.5%**

The CLI includes interpreter startup, imports, artifact writes and JSON export.

### Resume verification (2026-11-14)

To confirm the reported speedup is reproducible, the committed Phase 09 tree (`git archive HEAD`, in `output/phase10_head`) and the current tree were each run three times with one process per run. Timing was wall-clock around:

```bash
python main.py samples/score.png --output <dir> --overwrite
```

| Run | Phase 09 baseline | Phase 10 current |
|---|---:|---:|
| 1 | 26.660 s | 5.217 s |
| 2 | 22.108 s | 5.424 s |
| 3 | 21.462 s | 5.426 s |
| **Median** | **22.108 s** | **5.424 s** |

Resume median improvement: **75.5%**. All six runs produced the same PNG and JSON SHA-256 values listed above. The first baseline run includes cold-start variance; the median is used for the comparison.

### Profiler

- `cProfile` total: **39.827 s → 10.553 s**
- Function calls: **102,353,367 → 21,014,143**
- Annotation planning now runs once instead of twice.

### Memory

Windows peak working set for the same in-process CLI call:

- Baseline: **76.7 MiB**
- Final: **77.1 MiB**
- Change: **+0.4 MiB (about 0.5%, within run-to-run noise)**

The optimization reduces CPU work and image-planning calls; it does not materially change peak memory.

### Output equivalence

The optimized pipeline produced byte-identical artifacts on the real sample:

- PNG SHA-256: `dd554a973a31f4b3411d194ec39bb75becf7d4b6b64c8113d8389d3d4f5b0b05`
- JSON SHA-256: `24a5526d98c57e40ae1711c0b65aae1dc057c509df243a7c3c923f1963ecf059`

No detection accuracy was traded for speed.

## 5. Final test results

```text
676 collected
675 passed
0 failed
0 skipped
1 xfailed
56 warnings
43.81 s reported / 45.01 s wall
```

A resume verification run on the same tree produced **676 collected, 675 passed, 1 xfailed, 56 warnings in 46.14 s**, confirming the same counts. The extra 16 tests are the Phase 10 edge-case suite. The 18 additional warnings come from synthetic fixtures that omit clefs; they are expected. The one xfail remains the documented same-`x` chord-second limitation.

Compared with the baseline, the suite gained 16 tests and became faster because the duplicate annotation planning was removed.

## 6. End-to-end validation

Real command:

```bash
python main.py samples/score.png --output output/phase10_final --overwrite
```

Result:

- 5 systems
- 10 staves
- 316 noteheads
- 309 identified pitches
- 7 unresolved pitches
- 26 accidental glyph candidates
- 309 labels
- runtime: 6.049 s

Artifact validation:

- PNG: 81,053 bytes, 861×717×3, differs from the source, byte-identical to baseline.
- JSON: 809,120 bytes, reloadable, schema version 1, exactly the six expected top-level keys, 316 unique records, 316 unique IDs.
- All 7 unresolved records have `null` pitch, MIDI and annotation.
- All 309 identified records have placements.
- Accidental associations cover all 316 noteheads.

API validation passed with the same counts and a reloadable JSON artifact. The JSON schema version is `1` under `metadata.schema_version`.

Debug validation passed: 16 non-empty debug artifacts, including binary, staff geometry, clefs, seven notehead debug images, pitch reports/overlays, accidentals and annotation placement JSON.

Error validation:

- Missing input → exit 1, `error: input image does not exist: ...`, no traceback.
- Corrupt image → exit 1, `error: unsupported or unreadable image file...`, no traceback.
- Invalid threshold → exit 1 with a clear message.
- Simulated output write error → exit 1 with a clear message.

## 7. Git state

Expected Phase 10 changes:

- Modified: `src/annotator.py`, `src/pipeline.py`, `PROJECT_CONTEXT.md`, `to-do.md`
- New: `tests/test_phase10_edge_cases.py`, `PHASE10_REPORT.md`

No commit was created. Generated comparison artifacts live under the ignored `output/` directory.

## 8. Remaining limitations

- The 58-entry pitch review is still 0/58 reviewed; no real-image pitch accuracy exists.
- Accidental accuracy remains fixture-only; the real sample has 4/26 classified glyphs and no authoritative inventory.
- Annotation placement has no human readability score.
- Same-`x`, overlapping `0.5u` chord seconds can still merge. The strict xfail remains.
- Key signatures, time signatures, rhythm, rests, ties, slurs and mid-system clef changes remain outside scope.
- Failed JSON export does not roll back an already-written PNG.
- The PNG writer is not atomic.
- Invalid non-threshold configuration values may fail in the consuming stage rather than at the API boundary.
- No inter-process output locking exists.
- No `README.md` exists yet.
- Successful execution and valid JSON are structural evidence, not musical accuracy.

## 9. Recommended next phase

**Phase 11 — Documentation & Finalization.** Create the README, document installation/API/CLI/limitations, audit dependency pinning and perform a clean-environment run. Do not start Phase 11 in this session.
