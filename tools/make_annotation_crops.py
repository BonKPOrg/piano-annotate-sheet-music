"""Prepare high-resolution crops for manual notehead annotation.

The crops keep page coordinates: each file name and the manifest record the
crop origin in original-image pixels, so a click can be converted back without
ambiguity. Crops are read from the original image; nothing here produces or
writes ground truth.

Detector predictions are written to a separate ``candidates/`` subdirectory and
are labelled as predictions. They are never mixed into an annotation file and
must not be used as annotations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clef_detector import detect_clefs
from src.image_processor import preprocess_image
from src.notehead_detector import detect_noteheads
from src.staff_detector import detect_staff_geometry

DEFAULT_IMAGE = "samples/score.png"
DEFAULT_OUTPUT = "output/annotation/systems_3_5"


def _crop_bounds(staff, u: float, width: int, height: int):
    top = int(round(staff.line_y[0] - 2.0 * u))
    bottom = int(round(staff.line_y[-1] + 2.0 * u))
    return 0, max(0, top), width - 1, min(height - 1, bottom)


def _annotate_grid(image: np.ndarray, origin: tuple[int, int], scale: int, u: float) -> None:
    """Draw page-coordinate ticks on the enlarged crop."""
    ox, oy = origin
    height, width = image.shape[:2]
    step = 10
    for page_x in range(0, 718, step):
        px = (page_x - ox) * scale
        if 0 <= px < width:
            length = 14 if page_x % 50 == 0 else 6
            cv2.line(image, (px, 0), (px, length), (0, 0, 200), 1)
            if page_x % 50 == 0:
                cv2.putText(image, str(page_x), (px + 2, length + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1,
                            cv2.LINE_AA)
    for page_y in range(0, 862, step):
        py = (page_y - oy) * scale
        if 0 <= py < height:
            length = 14 if page_y % 50 == 0 else 6
            cv2.line(image, (0, py), (length, py), (0, 0, 200), 1)
            if page_y % 50 == 0:
                cv2.putText(image, str(page_y), (length + 2, py + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1,
                            cv2.LINE_AA)
    cv2.putText(image, f"origin=({ox},{oy}) scale={scale}x  u={u:g}px",
                (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 200), 1, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--scope", nargs="+", type=int, default=[3, 4, 5])
    parser.add_argument("--scale", type=int, default=8)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--candidates", action="store_true",
                        help="also draw detector predictions (labelled, not ground truth)")
    args = parser.parse_args()

    binary = preprocess_image(args.image)["binary"]
    page = detect_clefs(binary, detect_staff_geometry(binary))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"image": args.image, "scale": args.scale,
                "coordinate_system": "page pixels; origin top-left",
                "crops": [], "candidates": None}

    scope = set(args.scope)
    staves = [staff for system in page.systems if system.system_id in scope
              for staff in system.staves]

    for staff in staves:
        u = float(staff.staff_space)
        left, top, right, bottom = _crop_bounds(staff, u, page.width, page.height)
        crop = binary[top:bottom + 1, left:right + 1]
        scale = args.scale
        big = cv2.resize(crop, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_NEAREST)
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
        _annotate_grid(big, (left, top), scale, u)
        name = f"staff_{staff.staff_id:02d}_x{left}-{right}_y{top}-{bottom}.png"
        cv2.imwrite(str(out / name), big)
        manifest["crops"].append({
            "file": name, "system_id": system_id(staff.staff_id, page),
            "staff_id": staff.staff_id,
            "page_bbox": [left, top, right, bottom],
            "scale": scale,
            "click_to_page": "page_x = origin_x + click_x / scale; "
                             "page_y = origin_y + click_y / scale",
        })

    if args.candidates:
        cand_dir = out / "candidates"
        cand_dir.mkdir(exist_ok=True)
        heads = [h for h in detect_noteheads(binary, page) if h.staff_id in
                 {s.staff_id for s in staves}]
        payload = {
            "warning": "DETECTOR PREDICTIONS ONLY - NOT GROUND TRUTH",
            "image": args.image,
            "scope_systems": sorted(scope),
            "noteheads": [h.to_dict() for h in heads],
        }
        (cand_dir / "detector_candidates.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        for staff in staves:
            u = float(staff.staff_space)
            left, top, right, bottom = _crop_bounds(staff, u, page.width, page.height)
            crop = binary[top:bottom + 1, left:right + 1]
            big = cv2.resize(crop, None, fx=args.scale, fy=args.scale,
                             interpolation=cv2.INTER_NEAREST)
            big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
            _annotate_grid(big, (left, top), args.scale, u)
            for head in heads:
                if head.staff_id != staff.staff_id:
                    continue
                cx = int(round((head.center_x - left) * args.scale))
                cy = int(round((head.center_y - top) * args.scale))
                colour = (0, 160, 0) if head.notehead_type == "filled" else (200, 0, 0)
                cv2.circle(big, (cx, cy), 3 * args.scale, colour, 2)
            cv2.putText(big, "GREEN/BLUE CIRCLES = DETECTOR PREDICTIONS (NOT GROUND TRUTH)",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
                        cv2.LINE_AA)
            cv2.imwrite(str(cand_dir / f"staff_{staff.staff_id:02d}_candidates.png"), big)
        manifest["candidates"] = {
            "directory": str(cand_dir),
            "warning": "detector predictions, never annotations",
            "count": len(heads),
        }

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {len(staves)} crops to {out}")
    if args.candidates:
        print(f"wrote labelled predictions for {len(heads)} heads")
    return 0


def system_id(staff_id: int, page) -> int:
    for system in page.systems:
        if any(staff.staff_id == staff_id for staff in system.staves):
            return system.system_id
    return -1


if __name__ == "__main__":
    raise SystemExit(main())
