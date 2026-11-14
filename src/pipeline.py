"""End-to-end sheet-music annotation pipeline (Phase 09).

The phases below are deliberately kept separate:

1. image loading and binarization (Phase 01),
2. staff/system/measure geometry (Phase 02),
3. clef identification (Phase 03),
4. notehead detection (Phase 04),
5. natural pitch identification (Phase 05),
6. explicit accidental detection and measure-scoped state (Phase 06),
7. label planning and rendering (Phase 07),
8. JSON export (Phase 08).

This module only orchestrates those public entry points. It does not contain
detection, pitch, accidental or placement algorithms of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .accidental_detector import (
    AccidentalDetectionResult,
    apply_accidental_state,
    detect_accidentals,
    draw_accidental_matches,
    save_accidental_visualization,
)
from .annotator import (
    AnnotationPlacement,
    plan_and_annotate,
    save_annotated_image,
    save_annotation_debug,
)
from .clef_detector import detect_clefs, draw_clefs, save_clef_visualization
from .config import DEFAULT_CONFIG, DetectionConfig
from .exporter import export_annotation_result
from .image_processor import preprocess_image, save_binary_image
from .models import Notehead, PageGeometry, PitchResult
from .notehead_detector import (
    detect_noteheads,
    detect_noteheads_debug,
    save_notehead_debug,
)
from .pitch_detector import (
    draw_pitch_labels,
    identify_pitches,
    save_pitch_report,
    save_pitch_visualization,
)
from .staff_detector import (
    detect_staff_geometry,
    draw_staff_geometry,
    save_staff_geometry,
)

ANNOTATED_IMAGE_NAME = "annotated_score.png"
JSON_NAME = "notes.json"
DEBUG_DIRECTORY_NAME = "debug"


class PipelineError(RuntimeError):
    """A user-facing pipeline failure after the input was readable."""


@dataclass
class PipelineResult:
    """Structured output of :func:`annotate_sheet_music`.

    Attributes:
        source: Input image path as supplied (not resolved).
        output_dir: Directory containing the annotated image and JSON.
        annotated_image_path: Written annotated score image.
        json_path: Written Phase 08 JSON document.
        page: Phase 01-04 page geometry, with clefs and noteheads attached.
        noteheads: Phase 04 noteheads in reading order.
        pitch_results: Phase 06 results, including sounding accidentals.
        accidental_results: Phase 06 glyphs and per-notehead associations.
        annotation_placements: Phase 07 label placements.
        debug_paths: Keyword-to-path map, empty unless ``debug=True``.
    """

    source: Path
    output_dir: Path
    annotated_image_path: Path
    json_path: Path
    page: PageGeometry
    noteheads: list[Notehead]
    pitch_results: list[PitchResult]
    accidental_results: AccidentalDetectionResult
    annotation_placements: list[AnnotationPlacement]
    debug_paths: dict[str, Path] = field(default_factory=dict)

    @property
    def summary(self) -> dict[str, Any]:
        """Return compact counts from the returned Phase 04-07 objects."""
        identified = sum(result.identified for result in self.pitch_results)
        return {
            "source": self.source.as_posix(),
            "systems": len(self.page.systems),
            "staves": self.page.staff_count,
            "noteheads": len(self.noteheads),
            "identified_pitches": identified,
            "unresolved_pitches": len(self.pitch_results) - identified,
            "accidental_glyphs": len(self.accidental_results.glyphs),
            "annotations": len(self.annotation_placements),
            "annotated_image": str(self.annotated_image_path),
            "json": str(self.json_path),
        }


def _output_directory(output_path: str | Path | None) -> Path:
    return Path("output" if output_path is None else output_path)


def _validate_input(image_path: str | Path) -> Path:
    try:
        path = Path(image_path)
    except TypeError as exc:
        raise TypeError("image_path must be a path-like object") from exc
    if not path.exists():
        raise FileNotFoundError(f"input image does not exist: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"input image is not a file: {path}")
    return path


def _validate_config(config: DetectionConfig | None) -> DetectionConfig:
    if config is None:
        return DEFAULT_CONFIG
    if not isinstance(config, DetectionConfig):
        raise TypeError(
            "config must be a DetectionConfig instance or None; "
            f"got {type(config).__name__}"
        )
    if not 0 <= config.threshold <= 255:
        raise ValueError("config.threshold must be between 0 and 255")
    return config


def _prepare_outputs(
    source: Path,
    output_dir: Path,
    *,
    debug: bool,
    overwrite: bool,
) -> tuple[Path, Path, Path]:
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(
            f"output_path exists but is not a directory: {output_dir}"
        )

    annotated_path = output_dir / ANNOTATED_IMAGE_NAME
    json_path = output_dir / JSON_NAME
    debug_dir = output_dir / DEBUG_DIRECTORY_NAME

    source_resolved = source.resolve()
    for target in (annotated_path, json_path):
        if source_resolved == target.resolve():
            raise ValueError(
                f"refusing to overwrite the input image with {target.name}"
            )
    if debug:
        try:
            source_resolved.relative_to(debug_dir.resolve())
        except ValueError:
            pass
        else:
            raise ValueError(
                "refusing to overwrite the input image with debug artifacts "
                f"under {debug_dir}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    if not overwrite:
        existing = [
            target for target in (annotated_path, json_path) if target.exists()
        ]
        if existing:
            names = ", ".join(path.name for path in existing)
            raise FileExistsError(
                f"output already exists ({names}) in {output_dir}; "
                "pass overwrite=True to replace it"
            )
        if debug and debug_dir.exists() and any(debug_dir.iterdir()):
            raise FileExistsError(
                f"debug output already exists in {debug_dir}; "
                "pass overwrite=True to replace it"
            )
    return annotated_path, json_path, debug_dir


def _save_debug_artifacts(
    *,
    debug_dir: Path,
    original: Any,
    binary: Any,
    page: PageGeometry,
    notehead_result: Any,
    natural_pitches: list[PitchResult],
    sounding_pitches: list[PitchResult],
    accidental_results: AccidentalDetectionResult,
    placements: list[AnnotationPlacement],
    config: DetectionConfig,
) -> dict[str, Path]:
    """Write one or more artifacts for each completed phase."""
    paths: dict[str, Path] = {}
    debug_dir.mkdir(parents=True, exist_ok=True)

    binary_path = debug_dir / "binary.png"
    save_binary_image(binary, str(binary_path))
    paths["binary"] = binary_path

    staff_path = save_staff_geometry(
        draw_staff_geometry(original, page, config=config),
        debug_dir / "staff_geometry.png",
    )
    paths["staff_geometry"] = staff_path

    clef_path = save_clef_visualization(
        draw_clefs(original, page, binary=binary, config=config),
        debug_dir / "clefs.png",
    )
    paths["clefs"] = clef_path

    notehead_paths = save_notehead_debug(
        notehead_result,
        original,
        page,
        output_dir=debug_dir,
        config=config,
    )
    paths.update(
        {f"noteheads/{name}": path for name, path in notehead_paths.items()}
    )

    pitch_path = save_pitch_visualization(
        draw_pitch_labels(
            original,
            notehead_result.noteheads,
            natural_pitches,
            config=config,
        ),
        debug_dir / "pitches.png",
    )
    paths["pitches"] = pitch_path
    pitch_reports = save_pitch_report(
        natural_pitches,
        debug_dir / "pitches.json",
        debug_dir / "pitches_report.txt",
    )
    paths["pitch_report_json"] = pitch_reports["json"]
    paths["pitch_report_text"] = pitch_reports["text"]

    sounding_path = save_pitch_visualization(
        draw_pitch_labels(
            original,
            notehead_result.noteheads,
            sounding_pitches,
            config=config,
        ),
        debug_dir / "sounding_pitches.png",
    )
    paths["sounding_pitches"] = sounding_path

    accidental_path = save_accidental_visualization(
        draw_accidental_matches(original, accidental_results.associations),
        debug_dir / "accidentals.png",
    )
    paths["accidentals"] = accidental_path

    annotation_path = save_annotation_debug(
        placements, debug_dir / "annotations.json"
    )
    paths["annotations"] = annotation_path
    return paths


def annotate_sheet_music(
    image_path: str | Path,
    output_path: str | Path | None = None,
    config: DetectionConfig | None = None,
    *,
    debug: bool = False,
    font_path: str | Path | None = None,
    leader_lines: bool | None = None,
    overwrite: bool = False,
) -> PipelineResult:
    """Run the complete sheet-music annotation pipeline.

    Args:
        image_path: Input score image readable by OpenCV (PNG/JPEG/etc.).
        output_path: Output **directory** for ``annotated_score.png`` and
            ``notes.json``. Defaults to ``output``. It is a directory, not a
            filename, because the pipeline writes multiple artifacts.
        config: Optional :class:`~src.config.DetectionConfig` used by every
            detection, pitch, accidental and annotation phase.
        debug: Write per-phase artifacts under ``<output_path>/debug``.
            Disabled by default.
        font_path: Optional TrueType font for note labels. Phase 07's default
            DejaVu Sans search is used when omitted.
        leader_lines: Optional Phase 07 leader-line override. When ``None``,
            ``config.annotation_leader_line`` applies.
        overwrite: Replace existing pipeline outputs. Defaults to ``False``
            so an existing export is never silently replaced.

    Returns:
        A :class:`PipelineResult` containing the page geometry, noteheads,
        sounding pitch results, accidental result, annotation placements and
        generated artifact paths.

    Raises:
        FileNotFoundError: The input file does not exist.
        IsADirectoryError: The input or output path is the wrong kind.
        ValueError: The image cannot be decoded, the font is missing, or the
            configured output would overwrite the input.
        TypeError: ``config`` is not a ``DetectionConfig``.
        PipelineError: The image contains no detectable staff geometry.
        FileExistsError: Outputs exist and ``overwrite`` is false.
        OSError: An image or JSON artifact cannot be written.
    """
    source = _validate_input(image_path)
    settings = _validate_config(config)
    if not isinstance(debug, bool):
        raise TypeError("debug must be a bool")
    debug_enabled = debug
    if leader_lines is not None and not isinstance(leader_lines, bool):
        raise TypeError("leader_lines must be a bool or None")
    if font_path is not None:
        font = Path(font_path)
        if not font.is_file():
            raise FileNotFoundError(f"annotation font does not exist: {font}")
        font_path = font

    output_dir = _output_directory(output_path)
    annotated_path, json_path, debug_dir = _prepare_outputs(
        source,
        output_dir,
        debug=debug_enabled,
        overwrite=overwrite,
    )

    try:
        processed = preprocess_image(
            str(source),
            threshold=settings.threshold,
            use_otsu=settings.use_otsu,
        )
    except FileNotFoundError as exc:
        # load_image() raises FileNotFoundError for both a missing file and a
        # decode failure. The path was validated above, so this is an
        # unsupported/corrupt image rather than a missing file.
        raise ValueError(
            "unsupported or unreadable image file; use a valid PNG, JPEG, "
            f"TIFF or BMP image: {source}"
        ) from exc

    original = processed["original"]
    binary = processed["binary"]

    try:
        page = detect_staff_geometry(binary, config=settings)
    except ValueError as exc:
        if "no staff lines" in str(exc).lower():
            raise PipelineError(
                "no staff lines were detected; the image may be blank or "
                "the threshold may be too strict"
            ) from exc
        raise
    if not page.systems or page.staff_count == 0:
        raise PipelineError("staff detection returned no systems")

    detect_clefs(binary, page, config=settings)

    if debug_enabled:
        notehead_result = detect_noteheads_debug(binary, page, config=settings)
        noteheads = notehead_result.noteheads
    else:
        notehead_result = None
        noteheads = detect_noteheads(binary, page, config=settings)

    natural_pitches = identify_pitches(
        noteheads, page.iter_staves(), config=settings
    )
    accidental_results = detect_accidentals(
        binary, noteheads, list(page.iter_staves()), config=settings
    )
    sounding_pitches = apply_accidental_state(
        natural_pitches, accidental_results.associations
    )
    placements, annotated = plan_and_annotate(
        original,
        sounding_pitches,
        accidental_results,
        config=settings,
        staff_geometries=page,
        noteheads=noteheads,
        font_path=font_path,
        leader_lines=leader_lines,
    )
    annotated_image_path = save_annotated_image(annotated, annotated_path)

    json_path = export_annotation_result(
        page,
        noteheads,
        sounding_pitches,
        accidental_results,
        placements,
        json_path,
        source=source.as_posix(),
        overwrite=overwrite,
    )

    debug_paths: dict[str, Path] = {}
    if debug_enabled:
        assert notehead_result is not None
        debug_paths = _save_debug_artifacts(
            debug_dir=debug_dir,
            original=original,
            binary=binary,
            page=page,
            notehead_result=notehead_result,
            natural_pitches=natural_pitches,
            sounding_pitches=sounding_pitches,
            accidental_results=accidental_results,
            placements=placements,
            config=settings,
        )

    return PipelineResult(
        source=source,
        output_dir=output_dir,
        annotated_image_path=annotated_image_path,
        json_path=json_path,
        page=page,
        noteheads=list(noteheads),
        pitch_results=list(sounding_pitches),
        accidental_results=accidental_results,
        annotation_placements=list(placements),
        debug_paths=debug_paths,
    )
