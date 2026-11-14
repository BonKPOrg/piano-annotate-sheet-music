"""Phase 10 regression and edge-case tests.

These tests add coverage around the Phase 01-09 pipeline without changing any
detection expectation. Synthetic pages come from ``tests.fixtures``; the real
page checks assert structural contracts and the independently established
Phase 02-04 counts, not pitch or accidental accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import main as main_module
import src.pipeline as pipeline_module
from src import PipelineError, annotate_sheet_music
from src.accidental_detector import apply_accidental_state, detect_accidentals
from src.annotator import (
    annotate_notes,
    plan_and_annotate,
    plan_annotations,
)
from src.clef_detector import detect_clefs
from src.image_processor import preprocess_image
from src.notehead_detector import detect_noteheads
from src.pitch_detector import identify_pitches
from src.staff_detector import detect_staff_geometry
from tests.fixtures import (
    make_blank_image,
    make_notehead_score,
    make_score_image,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "score.png"


def write_image(path: Path, image: np.ndarray) -> Path:
    assert cv2.imwrite(str(path), image)
    return path


# ---------------------------------------------------------------------------
# Input safety and output collisions
# ---------------------------------------------------------------------------

def test_input_under_debug_directory_is_never_overwritten(
    tmp_path: Path,
) -> None:
    output = tmp_path / "out"
    source = output / "debug" / "staff_geometry.png"
    source.parent.mkdir(parents=True)
    write_image(
        source,
        make_score_image(systems=1, staff_space=16, measures=2),
    )
    before = source.read_bytes()

    with pytest.raises(ValueError, match="debug artifacts"):
        annotate_sheet_music(source, output, debug=True, overwrite=True)

    assert source.read_bytes() == before
    assert not (output / "annotated_score.png").exists()
    assert not (output / "notes.json").exists()


def test_input_cannot_collide_with_canonical_output(tmp_path: Path) -> None:
    output = tmp_path / "out"
    output.mkdir()
    source = output / "annotated_score.png"
    write_image(
        source,
        make_score_image(systems=1, staff_space=16, measures=2),
    )
    before = source.read_bytes()

    with pytest.raises(ValueError, match="refusing to overwrite the input"):
        annotate_sheet_music(source, output, overwrite=True)

    assert source.read_bytes() == before
    assert not (output / "notes.json").exists()


# ---------------------------------------------------------------------------
# Empty, nearly blank, tiny and large images
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(1, 1), (8, 8), (16, 4)])
def test_tiny_blank_images_raise_pipeline_error(
    tmp_path: Path, shape: tuple[int, int]
) -> None:
    source = write_image(
        tmp_path / "tiny.png",
        np.full(shape, 255, dtype=np.uint8),
    )

    with pytest.raises(PipelineError, match="no staff lines"):
        annotate_sheet_music(source, tmp_path / "out")


def test_nearly_blank_image_raises_pipeline_error(tmp_path: Path) -> None:
    image = make_blank_image(400, 300)
    cv2.circle(image, (20, 20), 2, 0, -1)
    cv2.line(image, (100, 100), (220, 101), 0, 1)
    source = write_image(tmp_path / "nearly-blank.png", image)

    with pytest.raises(PipelineError, match="no staff lines"):
        annotate_sheet_music(source, tmp_path / "out")
    assert not (tmp_path / "out" / "notes.json").exists()


def test_large_multi_system_page_is_accepted(tmp_path: Path) -> None:
    image = make_score_image(systems=4, staff_space=24, measures=8)
    assert image.shape == (2274, 1808)
    source = write_image(tmp_path / "large.png", image)

    result = annotate_sheet_music(source, tmp_path / "out")

    assert len(result.page.systems) == 4
    assert result.page.staff_count == 8
    assert result.noteheads == []
    assert result.annotated_image_path.stat().st_size > 0
    document = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert document["summary"]["systems"] == 4
    assert document["summary"]["staves"] == 8
    assert document["notes"] == []


# ---------------------------------------------------------------------------
# Staff scale and rendering contracts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("staff_space", [12, 16, 24])
def test_pipeline_detects_and_labels_across_staff_scales(
    tmp_path: Path, staff_space: int
) -> None:
    image, _truth = make_notehead_score(
        staff_space=staff_space, systems=1
    )
    source = write_image(
        tmp_path / f"score-{staff_space}.png", image
    )

    result = annotate_sheet_music(source, tmp_path / "out")

    assert result.page.staff_count == 2
    assert len(result.noteheads) == 4
    assert len(result.pitch_results) == 4
    assert all(item.identified for item in result.pitch_results)
    assert len(result.annotation_placements) == 4
    assert {"filled", "hollow"} == {
        head.notehead_type for head in result.noteheads
    }
    document = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert document["summary"]["noteheads"] == 4
    assert document["summary"]["annotations"]["labels"] == 4


def test_plan_and_annotate_matches_separate_public_calls(
    tmp_path: Path,
) -> None:
    image, _truth = make_notehead_score(staff_space=16, systems=1)
    source = write_image(tmp_path / "score.png", image)
    processed = preprocess_image(str(source))
    page = detect_staff_geometry(processed["binary"])
    detect_clefs(processed["binary"], page)
    noteheads = detect_noteheads(processed["binary"], page)
    natural = identify_pitches(noteheads, page.iter_staves())
    accidental = detect_accidentals(
        processed["binary"], noteheads, list(page.iter_staves())
    )
    sounding = apply_accidental_state(natural, accidental.associations)

    expected_placements = plan_annotations(
        processed["original"],
        sounding,
        accidental,
        staff_geometries=page,
        noteheads=noteheads,
    )
    expected_image = annotate_notes(
        processed["original"],
        sounding,
        accidental,
        staff_geometries=page,
        noteheads=noteheads,
    )
    placements, annotated = plan_and_annotate(
        processed["original"],
        sounding,
        accidental,
        staff_geometries=page,
        noteheads=noteheads,
    )

    assert [item.to_dict() for item in placements] == [
        item.to_dict() for item in expected_placements
    ]
    assert np.array_equal(annotated, expected_image)


def test_plan_and_annotate_returns_a_copy_without_labels() -> None:
    image = make_blank_image(40, 30)

    placements, annotated = plan_and_annotate(image, [])

    assert placements == []
    assert np.array_equal(annotated, image)
    assert annotated is not image


# ---------------------------------------------------------------------------
# Real-page structural invariants
# ---------------------------------------------------------------------------

def test_real_page_records_are_unique_and_structurally_valid(
    tmp_path: Path,
) -> None:
    result = annotate_sheet_music(SAMPLE, tmp_path / "out")
    document = json.loads(result.json_path.read_text(encoding="utf-8"))

    ids = [head.notehead_id for head in result.noteheads]
    assert len(ids) == 316 == len(set(ids))
    document_ids = [row["notehead_id"] for row in document["notes"]]
    assert len(document_ids) == len(set(document_ids)) == 316
    assert set(document_ids) == set(ids)
    assert len(result.pitch_results) == len(result.noteheads)
    assert len(result.accidental_results.associations) == len(result.noteheads)

    page_width, page_height = result.page.width, result.page.height
    for head in result.noteheads:
        left, top, right, bottom = head.bbox
        assert 0 <= left <= right < page_width
        assert 0 <= top <= bottom < page_height
        assert head.width == right - left + 1
        assert head.height == bottom - top + 1

    annotation_ids = {
        placement.notehead_id for placement in result.annotation_placements
    }
    assert len(annotation_ids) == 309
    assert annotation_ids == {
        item.notehead_id for item in result.pitch_results if item.identified
    }

    unresolved = [item for item in result.pitch_results if not item.identified]
    assert len(unresolved) == 7
    rows = {row["notehead_id"]: row for row in document["notes"]}
    for item in unresolved:
        row = rows[item.notehead_id]
        assert item.pitch is None
        assert row["pitch"] is None
        assert row["midi"] is None
        assert row["annotation"] is None

    accidental_ids = {
        association.notehead_id
        for association in result.accidental_results.associations
    }
    assert accidental_ids == set(ids)


def test_pipeline_propagates_image_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image, _truth = make_notehead_score(staff_space=16, systems=1)
    source = write_image(tmp_path / "score.png", image)

    def fail(*_args, **_kwargs):
        raise OSError("simulated disk-full failure")

    monkeypatch.setattr(pipeline_module, "save_annotated_image", fail)

    with pytest.raises(OSError, match="disk-full"):
        annotate_sheet_music(source, tmp_path / "out")
    assert not (tmp_path / "out" / "notes.json").exists()


# ---------------------------------------------------------------------------
# CLI error behavior
# ---------------------------------------------------------------------------

def test_cli_invalid_threshold_returns_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    image, _truth = make_notehead_score(staff_space=16, systems=1)
    source = write_image(tmp_path / "score.png", image)

    status = main_module.main(
        [
            str(source),
            "--output",
            str(tmp_path / "out"),
            "--threshold",
            "300",
        ]
    )

    captured = capsys.readouterr()
    assert status == 1
    assert "error:" in captured.err
    assert "between 0 and 255" in captured.err
    assert "Traceback" not in captured.err


def test_cli_reports_file_write_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, _truth = make_notehead_score(staff_space=16, systems=1)
    source = write_image(tmp_path / "score.png", image)

    def fail(*_args, **_kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(main_module, "annotate_sheet_music", fail)

    status = main_module.main([str(source), "--output", str(tmp_path / "out")])

    captured = capsys.readouterr()
    assert status == 1
    assert "error: simulated write failure" in captured.err
    assert "Traceback" not in captured.err
