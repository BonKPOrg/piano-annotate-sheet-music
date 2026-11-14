# Phase 11 Report — Documentation & Finalization

## 1. Phase 11 objectives

- Create comprehensive beginner-friendly documentation for the piano sheet-music annotation pipeline.
- Audit and pin compatible direct dependencies.
- Verify reproducibility from a clean Python 3.12.7 environment.
- Verify the full test suite, CLI, API, generated PNG/JSON, and input immutability.
- Synchronize `README.md`, `PROJECT_CONTEXT.md`, and `to-do.md`.
- Make no unsupported musical-accuracy claims.

## 2. Files created or modified

Created:

- `README.md`
- `PHASE11_REPORT.md`

Modified:

- `requirements.txt`
- `PROJECT_CONTEXT.md`
- `to-do.md`

No source files, tests, thresholds, ground-truth data, `.venv`, or generated artifacts were intentionally changed.

## 3. Dependency versions

Final `requirements.txt`:

```text
opencv-python==5.0.0.93
numpy==2.5.4
matplotlib==3.11.2
Pillow==13.0.0
pytest==9.2.0
```

Direct dependencies only are pinned; transitive packages are resolved by pip. `opencv-python`, `numpy`, and `matplotlib` are runtime dependencies; `Pillow` is required for Unicode labels; `pytest` is the test dependency.

## 4. Clean-environment verification

Clean environment:

- Path: `output/phase11_clean_venv`
- Python: 3.12.7
- Installed only from `requirements.txt`
- Original `.venv` was not modified

Commands:

```sh
python -m venv output/phase11_clean_venv
output/phase11_clean_venv/Scripts/python.exe -m pip install -r requirements.txt
output/phase11_clean_venv/Scripts/python.exe -m pip check
```

Result:

- `pip check`: `No broken requirements found.`
- First clean pytest run completed successfully (see section 5).
- A rerun completed in `45.71 s`.

## 5. Exact pytest result

Baseline environment command:

```sh
.venv/Scripts/python.exe -m pytest --disable-warnings -o addopts=
```

Result:

- `676 collected, 675 passed, 1 xfailed`
- `56 warnings`
- Duration: `46.44 s`

Clean environment command:

```sh
output/phase11_clean_venv/Scripts/python.exe -m pytest --disable-warnings -o addopts=
```

Result:

- `676 collected, 675 passed, 1 xfailed`
- `56 warnings`
- Duration: `69.28 s` on the first clean run; `45.71 s` on a rerun
- The single xfail is the expected strict same-`x` overlapping `0.5u` chord-second case.

## 6. CLI verification

Command:

```sh
output/phase11_clean_venv/Scripts/python.exe main.py samples/score.png --output output/phase11_verify --overwrite
```

Result:

- Exit code: `0`
- Console summary: `5 systems, 10 staves, 316 noteheads, 309 identified, 7 unresolved, 26 accidental candidates, 309 labels`
- Files written: `output/phase11_verify/annotated_score.png`, `output/phase11_verify/notes.json`

## 7. PNG and JSON artifact verification

PNG:

- Path: `output/phase11_verify/annotated_score.png`
- Dimensions: `717 × 861`
- Mode: `RGB`
- Size: `81,053 bytes`
- SHA-256: `dd554a973a31f4b3411d194ec39bb75becf7d4b6b64c8113d8389d3d4f5b0b05`
- PIL successfully opened the file.

JSON:

- Path: `output/phase11_verify/notes.json`
- Size: `809,120 bytes`
- SHA-256: `24a5526d98c57e40ae1711c0b65aae1dc057c509df243a7c3c923f1963ecf059`
- Top-level keys: `metadata`, `summary`, `systems`, `staves`, `notes`, `accidentals`
- Schema version: `1`
- Note records: `316`, all unique IDs
- Unresolved notes: `7`, each with null `pitch`, `midi`, and `annotation`
- Labels: `309`
- Accidental candidates: `26`

README API verification:

```sh
output/phase11_clean_venv/Scripts/python.exe - <<'PY'
from src.pipeline import annotate_sheet_music
result = annotate_sheet_music("samples/score.png", "output/python-api-example", overwrite=True)
print(result)
PY
```

Result:

- Exit status: success
- Same PNG and JSON SHA-256 values as the CLI run
- Same summary counts as the CLI run

## 8. Input immutability verification

Input:

- Path: `samples/score.png`
- SHA-256 before and after CLI/API runs: `8a1b2f1e9a3c8e11330b7a18d8c9c3636adfea0ddf1ddb42b4de358570b1e82c`
- The input was not modified.

## 9. Debug artifact list

Command:

```sh
output/phase11_clean_venv/Scripts/python.exe main.py samples/score.png --output output/phase11_debug_verify --debug --overwrite
```

Result:

- Exit code: `0`
- Output directory: `output/phase11_debug_verify/debug`
- Artifact count: `16`

Artifacts:

1. `accidentals.png`
2. `annotations.json`
3. `binary.png`
4. `clefs.png`
5. `notehead_band.png`
6. `notehead_candidates.png`
7. `notehead_detected.png`
8. `notehead_line_mask.png`
9. `notehead_rejected.png`
10. `notehead_restored.png`
11. `notehead_suppressed.png`
12. `pitches.json`
13. `pitches.png`
14. `pitches_report.txt`
15. `sounding_pitches.png`
16. `staff_geometry.png`

All artifacts are non-empty.

## 10. Known limitations and deviations

Existing project limitations remain unchanged:

- No real-image human-verified pitch accuracy claim; pitch review remains `0/58`.
- No accidental classification accuracy beyond the synthetic fixture.
- No annotation readability score.
- No key signatures, rhythm, rests, ties, slurs, or mid-system clef changes.
- The bundled sample has a `6 px` unit, which limits same-`x` chord handling; the strict `0.5u` second case remains the single expected xfail.
- Output generation is not atomic and does not roll back partial artifacts.
- No progress output or multi-page support.

Phase 11-specific deviations:

- The README clone command uses the verified remote URL, but a literal remote clone of Phase 11 files cannot be tested while Phase 11 changes are uncommitted. The clean environment was created from the actual working tree instead.
- Documentation validation was performed with local link/anchor checks and CLI/API signature checks, not a browser rendering test.
- Generated outputs under `output/` are intentionally ignored by Git and are documented as generated artifacts rather than committed examples.

## 11. Final Git status

At the time of this report, the repository HEAD is `c7456b6 add: phase 11`.

```text
?? PHASE11_REPORT.md
```

- `git diff --check` completed without errors.
- The tracked Phase 11 documentation and dependency changes are already committed in `c7456b6`.
- This resume step did not create a commit or push; `PHASE11_REPORT.md` remains untracked.

## 12. Explicit confirmation

This resume step did not commit or push. The repository's existing Phase 11 commit is `c7456b6`. Phase 11 is complete based on the verified documentation, dependency pins, clean-environment tests, CLI/API runs, artifact checks, and synchronized status files.
