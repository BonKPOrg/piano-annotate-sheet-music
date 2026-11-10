"""Shared configuration for the sheet music detection pipeline.

All geometric thresholds are expressed as multiples of the staff space
``u`` (the distance between two adjacent staff lines), so the same settings
work across image resolutions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionConfig:
    """Tunable parameters for the detection pipeline."""

    # --- Binarization -------------------------------------------------
    # Faint staff lines are lost by Otsu on low-contrast scans, so the
    # default path uses a fixed inverse threshold instead.
    threshold: int = 200
    use_otsu: bool = False

    # --- Horizontal staff-line detection ------------------------------
    line_kernel_fraction: float = 0.25
    line_min_width_fraction: float = 0.30
    line_merge_gap_fraction: float = 0.01
    line_merge_y_px: float = 1.5

    # --- Staff / system grouping --------------------------------------
    same_staff_max_gap_u: float = 3.5
    system_break_gap_u: float = 9.0
    expected_staff_lines: int = 5

    # --- Ledger lines --------------------------------------------------
    ledger_min_width_u: float = 1.8
    ledger_max_width_u: float = 4.5
    ledger_max_thickness_u: float = 0.35
    ledger_min_distance_u: float = 0.9
    ledger_max_attach_u: float = 3.5

    # --- Barlines ------------------------------------------------------
    barline_coverage: float = 0.85
    barline_max_width_u: float = 1.5
    barline_merge_u: float = 2.5
    brace_margin_u: float = 1.5

    # --- Measures ------------------------------------------------------
    measure_min_width_u: float = 1.5
    measure_edge_tolerance_u: float = 3.0


DEFAULT_CONFIG = DetectionConfig()
