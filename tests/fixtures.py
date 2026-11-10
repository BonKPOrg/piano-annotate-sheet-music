"""Synthetic sheet music fixtures used by the tests.

The fixture draws staves, barlines, optional stems and ledger lines at a
controlled staff spacing, so tests can assert exact geometry instead of
depending on the low-resolution sample scan.
"""

from __future__ import annotations

import cv2
import numpy as np


def make_blank_image(width: int = 400, height: int = 300) -> np.ndarray:
    """Return a white grayscale image."""
    return np.full((height, width), 255, dtype=np.uint8)


def make_score_image(
    systems: int = 1,
    staff_space: int = 16,
    measures: int = 4,
    margin_left: int = 40,
    margin_right: int = 40,
    margin_top: int = 50,
    margin_bottom: int = 40,
    line_thickness: int = 2,
    pair_gap_u: float = 6.5,
    system_gap_u: float = 11.0,
    measure_width_u: float = 9.0,
    add_stem: bool = False,
    add_ledger: bool = False,
) -> np.ndarray:
    """Draw a synthetic grand-staff page.

    Layout uses the same proportions as the real sample:
    4u staff height, 6.5u between the two staves, 11u between systems.
    """
    u = float(staff_space)
    staff_height = 4.0 * u
    measure_width = measure_width_u * u
    staff_length = measures * measure_width

    x_left = int(round(margin_left))
    x_right = int(round(margin_left + staff_length))
    width = int(round(x_right + margin_right))

    system_height = 2.0 * staff_height + pair_gap_u * u
    height = int(
        round(
            margin_top
            + systems * system_height
            + max(0, systems - 1) * system_gap_u * u
            + margin_bottom
        )
    )

    image = make_blank_image(width=width, height=height)

    for system_index in range(systems):
        system_top = margin_top + system_index * (system_height + system_gap_u * u)

        staff_tops = [
            system_top,
            system_top + staff_height + pair_gap_u * u,
        ]

        for staff_top in staff_tops:
            for line_index in range(5):
                y = int(round(staff_top + line_index * u))
                cv2.line(image, (x_left, y), (x_right, y), 0, line_thickness)

        grand_bottom = int(round(staff_tops[1] + staff_height))
        for measure_index in range(measures + 1):
            x = int(round(x_left + measure_index * measure_width))
            cv2.line(
                image,
                (x, int(round(system_top))),
                (x, grand_bottom),
                0,
                line_thickness,
            )

        if add_stem:
            stem_x = int(round(x_left + measure_width / 2.0))
            stem_top = int(round(system_top + 1.5 * u))
            stem_bottom = int(round(stem_top + 3.5 * u))
            cv2.line(image, (stem_x, stem_top), (stem_x, stem_bottom), 0, 2)

        if add_ledger:
            ledger_y = int(round(system_top - u))
            ledger_centre = int(round(x_left + 1.5 * measure_width))
            half = int(round(1.25 * u))
            cv2.line(
                image,
                (ledger_centre - half, ledger_y),
                (ledger_centre + half, ledger_y),
                0,
                line_thickness,
            )

    return image
