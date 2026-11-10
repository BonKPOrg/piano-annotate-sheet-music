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

    # --- Clef detection (Phase 03) -------------------------------------
    # The clef is printed immediately after the staff start, before the
    # time signature. The search region and glyph filters are relative to
    # the staff space so they survive resolution changes.
    clef_search_width_u: float = 5.0
    clef_vertical_margin_u: float = 3.5
    clef_max_start_u: float = 4.0
    clef_min_width_u: float = 0.6
    clef_max_width_u: float = 4.5
    clef_min_height_u: float = 2.2
    clef_max_height_u: float = 9.0
    # Attach the two F-clef dots when they are separate components.
    clef_dot_max_area_u2: float = 0.5
    clef_dot_max_size_u: float = 1.6
    clef_dot_max_gap_u: float = 1.2
    clef_dot_band_u: float = 0.5
    clef_dot_min_separation_u: float = 0.5
    clef_dot_max_separation_u: float = 1.6
    clef_dot_align_u: float = 0.6
    # Shape plausibility: a G clef spans roughly 6-7 staff spaces, an
    # F clef roughly 3. A confident but implausible match is treated as
    # ambiguous instead of being accepted blindly.
    clef_treble_min_height_u: float = 4.0
    clef_bass_max_height_u: float = 4.0
    clef_line_band_u: float = 0.6
    clef_line_coverage: float = 0.55
    clef_close_kernel: int = 3
    clef_template_size: int = 64
    # Provisional thresholds, validated on the sample and synthetic tests.
    clef_min_score: float = 0.25
    clef_min_margin: float = 0.10
    clef_prior_confidence: float = 0.20


DEFAULT_CONFIG = DetectionConfig()
