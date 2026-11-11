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

    # --- Notehead detection (Phase 04) --------------------------------
    # Bands are cropped from top - 4u to bottom + 4u. The margins cover
    # two ledger lines; overlapping bands are resolved by staff ownership.
    notehead_band_margin_u: float = 4.0

    # Staff-line / ledger / beam suppression uses a long horizontal
    # opening restricted to thin strokes. Stems and barlines use a
    # separate vertical opening (the ellipse opening is cleanup only).
    notehead_line_kernel_u: float = 2.0
    notehead_line_max_thickness_u: float = 1.2
    notehead_line_min_width_u: float = 1.2
    notehead_stem_kernel_u: float = 2.0
    notehead_stem_min_height_u: float = 1.6
    # Stems are thin strokes: measured stems on the real sample are at most
    # 0.33u wide and fixture stems 0.19u. Two vertically stacked heads joined
    # by staff lines can form a ~0.8u-wide vertical run; treating that as a
    # stem erases the chord's centre and loses both heads. 0.5u keeps a wide
    # margin over real stems and rejects the chord artifact.
    notehead_stem_max_width_u: float = 0.5
    # Slanted/thick beams survive the horizontal opening; after stem
    # removal they become isolated elongated components.
    notehead_beam_min_width_u: float = 1.5
    notehead_beam_max_height_u: float = 1.5
    notehead_beam_min_aspect: float = 2.4
    notehead_beam_max_fill: float = 0.70
    notehead_close_kernel_u: float = 0.6
    notehead_cleanup_width_u: float = 0.5
    notehead_cleanup_height_u: float = 0.35

    # Filled-head geometry after suppression.
    notehead_min_width_u: float = 0.75
    notehead_max_width_u: float = 2.7
    notehead_min_height_u: float = 0.55
    notehead_max_height_u: float = 1.8
    notehead_min_area_u2: float = 0.35
    notehead_max_area_u2: float = 3.2
    notehead_min_fill_ratio: float = 0.45
    # A merged chord (two heads ~0.5u apart) is taller than one head.
    # It is split on the clearest row-projection valley.
    notehead_chord_max_height_u: float = 2.2
    notehead_chord_valley_ratio: float = 0.80
    notehead_chord_min_lobe_u: float = 0.35

    # Hollow-head contour geometry and line-aware ring fill.
    notehead_hollow_min_width_u: float = 0.7
    notehead_hollow_max_width_u: float = 2.7
    notehead_hollow_min_height_u: float = 0.5
    notehead_hollow_max_height_u: float = 1.8
    notehead_hollow_min_hole_u2: float = 0.03
    notehead_hollow_ring_min_fill: float = 0.12
    # The ring fill is measured on a 1-px-padded bbox. The contour itself
    # stops at the ring stroke, so the raw box is mostly ink; padding adds
    # enough background to separate a genuine ring (<=0.55 on the sample)
    # from a filled head or beam loop (>0.56).
    notehead_hollow_ring_max_fill: float = 0.55
    notehead_hollow_ring_pad_px: int = 1
    notehead_line_aware_band_u: float = 0.22

    # Multi-scale NCC templates. Scores are provisional and were
    # calibrated against synthetic fixtures and the sample review.
    notehead_template_width_u: float = 1.35
    notehead_template_height_u: float = 1.0
    notehead_template_scales: tuple[float, ...] = (0.9, 1.0, 1.1)
    notehead_template_min_score: float = 0.38
    notehead_template_peak_dx_u: float = 0.60
    notehead_template_peak_dy_u: float = 0.35
    notehead_template_min_contrast: float = 1e-6

    # Fusion and anisotropic duplicate suppression. Both dx and dy must
    # be inside the limits; chord seconds (0.5u apart) stay separate.
    notehead_fuse_dx_u: float = 0.45
    notehead_fuse_dy_u: float = 0.35
    notehead_nms_dx_u: float = 0.45
    notehead_nms_dy_u: float = 0.35

    # Staff association: both the band and the line/space lattice are
    # hard gates. Ownership is deterministic on (d_body, lattice_error,
    # staff_id).
    notehead_lattice_tolerance_u: float = 0.30
    notehead_max_band_distance_u: float = 4.0
    notehead_clef_zone_u: float = 5.0

    # --- Pitch identification (Phase 05) ------------------------------
    # A centre farther than this many diatonic steps (u/2 each) from the
    # nearest line/space is flagged for review. It is still assigned the
    # nearest pitch so downstream stages always receive a value.
    pitch_ambiguity_threshold_steps: float = 0.30

    # False-positive filters.
    notehead_barline_tolerance_u: float = 0.35
    notehead_dot_max_area_u2: float = 0.20
    notehead_rest_max_aspect: float = 2.2
    notehead_rest_min_height_u: float = 1.7
    notehead_ledger_max_height_u: float = 0.35
    notehead_containment_ratio: float = 0.80
    # A second, wider de-duplication pass catches drifted matches that the
    # anisotropic pass misses. Inside this window a high bbox containment
    # means the same head was matched twice; a genuine chord second sits
    # ~0.5u vertically with mostly distinct boxes.
    notehead_duplicate_dx_u: float = 0.60
    notehead_duplicate_dy_u: float = 0.70
    notehead_duplicate_containment: float = 0.40
    notehead_chord_min_dy_u: float = 0.40
    notehead_min_confidence: float = 0.30
    notehead_max_orientation_sin: float = 0.80

    # A template match only sees a window. If the underlying restored
    # component is much wider than a head (a surviving beam, slur or
    # ledger chain), the template window is a fragment, not a head.
    notehead_max_component_width_u: float = 2.8
    notehead_beam_component_aspect: float = 4.0
    # Template-only windows whose actual ink is smaller than this are
    # dots or line fragments, not noteheads.
    notehead_template_min_ink_u2: float = 0.22
    # A template window can also lock onto a stem, flag or beam edge. Such
    # a fragment sits on a component that is either narrower than a head
    # or much taller than one while the window itself is mostly blank.
    notehead_fragment_max_width_u: float = 0.75
    notehead_fragment_min_narrow_height_u: float = 1.0
    notehead_fragment_max_height_u: float = 2.0
    notehead_fragment_max_window_fill: float = 0.35
    notehead_fragment_narrow_window_fill: float = 0.30


DEFAULT_CONFIG = DetectionConfig()
