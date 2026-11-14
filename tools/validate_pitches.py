"""Manual pitch-validation helper for Phase 05.

The tool never invents an expected pitch.  ``build`` copies the detector's
predictions into a blank review file, ``show``/``list`` present the original
score crop and the prediction, and ``record`` stores a pitch a human read from
the score.  ``finish`` marks the file complete, which is the only state the
evaluator accepts.

Subcommands::

    python tools/validate_pitches.py build
    python tools/validate_pitches.py list --staff 1
    python tools/validate_pitches.py show --staff 1 --notehead 12
    python tools/validate_pitches.py record --staff 1 --notehead 12 --expected G4
    python tools/validate_pitches.py finish --annotator "Reviewer"

Predictions are never drawn onto the score: crops contain the untouched
original pixels, and the prediction appears only in the printed/side-panel
text.  The file format is documented in ``tests/ground_truth/README.md``.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clef_detector import detect_clefs
from src.image_processor import preprocess_image
from src.notehead_detector import detect_noteheads_debug
from src.pitch_detector import identify_pitches
from src.pitch_evaluation import (
    PitchValidationEntry,
    PitchValidationSet,
    build_validation_set,
    load_pitch_validation,
    normalize_pitch,
)
from src.staff_detector import detect_staff_geometry

DEFAULT_IMAGE = PROJECT_ROOT / "samples" / "score.png"
DEFAULT_VALIDATION = (
    PROJECT_ROOT / "tests" / "ground_truth" / "pitch_validation.json"
)
DEFAULT_CROP_DIR = PROJECT_ROOT / "output" / "validation" / "crops"
DEFAULT_INSPECT_DIR = PROJECT_ROOT / "output" / "validation"


def _pipeline(image_path: Path):
    processed = preprocess_image(str(image_path))
    binary = processed["binary"]
    page = detect_staff_geometry(binary)
    detect_clefs(binary, page)
    noteheads = detect_noteheads_debug(binary, page).noteheads
    pitches = identify_pitches(noteheads, page.iter_staves())
    return processed["original"], page, pitches


def _find_entry(
    validation: PitchValidationSet, staff_id: int, notehead_id: int
) -> PitchValidationEntry:
    for entry in validation.entries:
        if entry.staff_id == staff_id and entry.notehead_id == notehead_id:
            return entry
    raise ValueError(
        f"notehead {notehead_id} on staff {staff_id} is not in the "
        f"validation set; run `list` to see the candidates"
    )


def _crop_bounds(
    image: np.ndarray, entry: PitchValidationEntry
) -> tuple[int, int, int, int]:
    half_x = max(34, int(round(5.0 * entry.staff_space)))
    margin = max(12, int(round(2.0 * entry.staff_space)))
    height, width = image.shape[:2]
    line_top = min(entry.staff_line_y)
    line_bottom = max(entry.staff_line_y)
    left = max(0, int(round(entry.center_x)) - half_x)
    right = min(width, int(round(entry.center_x)) + half_x)
    top = max(0, int(round(min(entry.center_y, line_top) - margin)))
    bottom = min(
        height, int(round(max(entry.center_y, line_bottom) + margin))
    )
    return left, top, right, bottom


def _crop(
    image: np.ndarray, entry: PitchValidationEntry, scale: int = 4
) -> np.ndarray:
    left, top, right, bottom = _crop_bounds(image, entry)
    crop = image[top:bottom, left:right].copy()
    return cv2.resize(
        crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )


def _info_lines(entry: PitchValidationEntry) -> list[str]:
    lines = [
        "Original score crop (no prediction is drawn on it)",
        "",
        f"notehead id:      {entry.notehead_id}",
        f"staff / system:   {entry.staff_id} / {entry.system_id}",
        f"clef:             {entry.clef or 'unknown'}",
        f"staff space:      {entry.staff_space:g} px",
        "staff line y:     " + ", ".join(
            f"{value:g}" for value in entry.staff_line_y
        ),
        f"notehead centre:  ({entry.center_x:.1f}, {entry.center_y:.1f}) px",
        f"predicted pitch:  {entry.predicted_pitch or 'unresolved'}",
        f"predicted status: {entry.predicted_status}",
        f"predicted MIDI:   {entry.predicted_midi if entry.predicted_midi is not None else '-'}",
        f"ledger lines:     {entry.ledger_lines}",
        f"selection reason: {entry.selection_reason or '-'}",
        "",
        f"expected pitch:   {entry.expected_pitch or '(blank)'}",
        f"is_correct:       {entry.is_correct if entry.is_correct is not None else '(blank)'}",
        "",
        "orange ring = the notehead under review",
    ]
    if entry.comment:
        lines.append(f"comment:          {entry.comment}")
    return lines


def _inspection_panel(
    image: np.ndarray, entry: PitchValidationEntry, scale: int = 4
) -> np.ndarray:
    crop = _crop(image, entry, scale=scale)
    left, top, _right, _bottom = _crop_bounds(image, entry)
    panel_width = 470
    lines = _info_lines(entry)
    height = max(crop.shape[0], 22 * (len(lines) + 2))
    canvas = np.full((height, crop.shape[1] + panel_width, 3), 255, np.uint8)
    canvas[: crop.shape[0], : crop.shape[1]] = crop
    panel = canvas[:, crop.shape[1] :]
    # A selection ring is a locator, not a prediction: no pitch text is ever
    # drawn on the score crop itself.
    cv2.circle(
        canvas,
        (
            int(round((entry.center_x - left) * scale)),
            int(round((entry.center_y - top) * scale)),
        ),
        max(8, int(round(entry.staff_space * 1.4 * scale))),
        (0, 140, 255),
        2,
        cv2.LINE_AA,
    )
    y = 24
    for text in lines:
        colour = (20, 20, 20) if not text.startswith("Original") else (0, 90, 0)
        cv2.putText(
            panel,
            text,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            colour,
            1,
            cv2.LINE_AA,
        )
        y += 22
    return canvas


def _write_crops(
    image: np.ndarray,
    validation: PitchValidationSet,
    directory: Path,
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    manifest = [
        "Phase 05 pitch validation crops (original pixels, no prediction drawn)",
        f"image: {validation.image}",
        "",
    ]
    for entry in validation.entries:
        name = f"staff_{entry.staff_id:02d}_id_{entry.notehead_id:04d}.png"
        path = directory / name
        cv2.imwrite(str(path), _crop(image, entry))
        written.append(path)
        manifest.append(
            f"{name}\tstaff={entry.staff_id}\tid={entry.notehead_id}\t"
            f"clef={entry.clef}\tcentre=({entry.center_x:.1f},"
            f"{entry.center_y:.1f})\tpredicted={entry.predicted_pitch or '-'}\t"
            f"status={entry.predicted_status}\treason={entry.selection_reason}\t"
            f"expected={entry.expected_pitch or '-'}"
        )
    (directory / "manifest.txt").write_text(
        "\n".join(manifest) + "\n", encoding="utf-8"
    )
    return written


def _entry_line(entry: PitchValidationEntry) -> str:
    reviewed = "reviewed" if entry.reviewed else "pending"
    return (
        f"staff {entry.staff_id:2d}  id {entry.notehead_id:4d}  "
        f"{entry.clef or 'unknown':6s}  "
        f"({entry.center_x:7.1f}, {entry.center_y:6.1f})  "
        f"predicted {entry.predicted_pitch or '-':4s}  "
        f"{reviewed:8s}  expected {entry.expected_pitch or '-'}"
    )


def _run_build(args: argparse.Namespace) -> int:
    destination = Path(args.validation)
    if destination.exists() and not args.force:
        raise ValueError(
            f"{destination} already exists; use --force to replace it "
            f"(this deletes any manual review)"
        )
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")

    image, page, pitches = _pipeline(image_path)
    validation = build_validation_set(
        pitches,
        page.iter_staves(),
        image=str(image_path),
        image_width=image.shape[1],
        image_height=image.shape[0],
    )
    validation.save(destination)

    crop_count = len(validation.entries)
    if not args.no_crops:
        crop_count = len(
            _write_crops(
                image, validation, Path(args.crop_dir)
            )
        )

    clefs = sorted({entry.clef or "unknown" for entry in validation.entries})
    print("Pitch validation set built (expected_pitch is blank).")
    print(f"File: {destination}")
    print(
        f"Entries: {len(validation.entries)} across "
        f"{len(validation.scope_staves)} staffs; clefs: {', '.join(clefs)}"
    )
    print(
        f"Ledger-line entries: "
        f"{sum(entry.ledger_lines > 0 for entry in validation.entries)}; "
        f"unresolved entries: "
        f"{sum(entry.unresolved for entry in validation.entries)}"
    )
    if not args.no_crops:
        print(f"Crops: {crop_count} in {args.crop_dir}")
    print(
        "Review with `list`, `show`, `record`, then mark the file complete "
        "with `finish`. No pitch accuracy exists until a human fills in "
        "every expected_pitch."
    )
    return 0


def _run_list(args: argparse.Namespace) -> int:
    validation = load_pitch_validation(args.validation)
    entries = [
        entry
        for entry in validation.entries
        if args.staff is None or entry.staff_id == args.staff
    ]
    if args.unreviewed:
        entries = [entry for entry in entries if not entry.reviewed]
    for entry in entries:
        print(_entry_line(entry))
    print(
        f"\n{len(entries)} shown; file status {validation.status}; "
        f"{validation.reviewed_count}/{len(validation.entries)} reviewed."
    )
    return 0


def _run_show(args: argparse.Namespace) -> int:
    validation = load_pitch_validation(args.validation)
    entry = _find_entry(validation, args.staff, args.notehead)
    image = cv2.imread(str(validation.image or args.image))
    if image is None:
        raise FileNotFoundError(
            f"image not found or unreadable: {validation.image}"
        )
    panel = _inspection_panel(image, entry)
    destination = (
        Path(args.output_dir)
        / f"inspect_staff_{entry.staff_id:02d}_id_{entry.notehead_id:04d}.png"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), panel)

    for line in _info_lines(entry):
        if line:
            print(line)
    print(f"\nInspection image: {destination}")
    if args.window:
        cv2.imshow(f"pitch {entry.notehead_id}", panel)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def _run_record(args: argparse.Namespace) -> int:
    validation = load_pitch_validation(args.validation)
    entry = _find_entry(validation, args.staff, args.notehead)
    expected = normalize_pitch(args.expected, "--expected")
    if validation.status == "complete":
        raise ValueError(
            "the file is marked complete; clear the status before editing"
        )
    entry.expected_pitch = expected
    entry.is_correct = expected == entry.predicted_pitch
    if args.comment is not None:
        entry.comment = args.comment
    validation.status = "draft"
    validation.save(args.validation)
    print(
        f"Recorded staff {entry.staff_id} id {entry.notehead_id}: "
        f"expected {expected}, predicted {entry.predicted_pitch or 'unresolved'}, "
        f"is_correct={entry.is_correct}"
    )
    print(
        f"{validation.reviewed_count}/{len(validation.entries)} entries "
        f"reviewed. Run `finish` when every entry is reviewed."
    )
    return 0


def _run_finish(args: argparse.Namespace) -> int:
    validation = load_pitch_validation(args.validation)
    missing = validation.unreviewed_entries
    if missing:
        print(
            f"Cannot mark complete: {len(missing)} entries still have a blank "
            "expected_pitch.",
            file=sys.stderr,
        )
        for entry in missing[:20]:
            print(
                f"  staff {entry.staff_id} id {entry.notehead_id}", file=sys.stderr
            )
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more", file=sys.stderr)
        return 3
    if not validation.entries:
        print("Cannot mark complete: the file has no entries.", file=sys.stderr)
        return 3
    validation.status = "complete"
    if args.annotator:
        validation.annotator = args.annotator
    validation.annotated_at = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )
    validation.save(args.validation)
    print(
        f"Marked complete: {len(validation.entries)} human-reviewed entries. "
        f"Run python tools/evaluate_pitches.py"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build and review a manual pitch-validation set. Predictions are "
            "copied for comparison; expected pitches are never generated."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_file_options(target: argparse.ArgumentParser) -> None:
        target.add_argument(
            "--validation",
            default=str(DEFAULT_VALIDATION),
            help=f"validation JSON (default: {DEFAULT_VALIDATION})",
        )

    build = sub.add_parser("build", help="write a blank review file from predictions")
    build.add_argument("--image", default=str(DEFAULT_IMAGE))
    build.add_argument("--crop-dir", default=str(DEFAULT_CROP_DIR))
    build.add_argument("--no-crops", action="store_true")
    build.add_argument("--force", action="store_true")
    add_file_options(build)
    build.set_defaults(func=_run_build)

    list_cmd = sub.add_parser("list", help="list entries and review state")
    list_cmd.add_argument("--staff", type=int, default=None)
    list_cmd.add_argument("--unreviewed", action="store_true")
    add_file_options(list_cmd)
    list_cmd.set_defaults(func=_run_list)

    show = sub.add_parser("show", help="write an inspection image for one entry")
    show.add_argument("--staff", type=int, required=True)
    show.add_argument("--notehead", type=int, required=True)
    show.add_argument("--image", default=None, help="override the stored image")
    show.add_argument("--output-dir", default=str(DEFAULT_INSPECT_DIR))
    show.add_argument("--window", action="store_true", help="also open a window")
    add_file_options(show)
    show.set_defaults(func=_run_show)

    record = sub.add_parser("record", help="store a human-read expected pitch")
    record.add_argument("--staff", type=int, required=True)
    record.add_argument("--notehead", type=int, required=True)
    record.add_argument("--expected", required=True, help="for example G4")
    record.add_argument("--comment", default=None)
    add_file_options(record)
    record.set_defaults(func=_run_record)

    finish = sub.add_parser("finish", help="mark the review file complete")
    finish.add_argument("--annotator", default=None)
    add_file_options(finish)
    finish.set_defaults(func=_run_finish)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
