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
    # A hollow head is the only head with an enclosed background hole, so the
    # hole itself is the evidence (a filled head has none). The hole can be
    # split by a staff/ledger line, so the pieces are read from the original
    # band and are never required to close after suppression.
    notehead_hollow_max_hole_u2: float = 0.60
    notehead_hollow_hole_margin_u: float = 0.75
    notehead_hollow_min_interior_gap: float = 0.12
    # A ring is walled by short strokes in every direction. Ink that is still
    # inked `max_wall_run` pixels away from the hole, inside the same row, is
    # a longer stroke crossing the hole level (a beam or a staff line), not a
    # ring wall, so the hole is not a hollow head. Measured on the sample: real
    # rings never exceed 1.0u, beam wedges reach 2.8u-3.0u.
    notehead_hollow_max_wall_run_u: float = 1.5
    # Ring evidence must appear on at least `min_ring_sides` ascending/descending
    # walls, each at least `min_ring_side_fill` inked on rows that are not
    # staff/ledger lines. A clef loop or an open gap has walls on fewer sides.
    notehead_hollow_min_ring_side_fill: float = 0.33
    notehead_hollow_min_ring_sides: int = 3
    # A staff or ledger line cuts a hollow head's hole in two. The two pieces
    # are one hole: they are merged when only line rows separate them and their
    # union is no wider than a head. Merging recovers the hole's true centre
    # and stops the lower piece seeding a second, spurious head.
    notehead_hollow_split_max_gap_px: int = 3
    notehead_hollow_split_max_width_u: float = 1.8
    # Inside a stacked chord the box around a split hole necessarily contains
    # the neighbouring rings, so the isolated-head fill cap cannot apply once
    # the merged hole is head-interior wide (a clef or numeral loop is only
    # ~0.5u wide and keeps the isolated cap).
    notehead_hollow_split_min_interior_width_u: float = 0.60
    notehead_hollow_ring_max_fill_split: float = 0.85
    # Wall search may use the ring stroke even when it sits next to a line, but
    # a staff/ledger row itself must not become the wall: the gap between two
    # adjacent heads is bounded by the lines above and below it. Only rows this
    # close to a measured line are treated as the line stroke itself.
    notehead_hollow_wall_line_tolerance_px: float = 1.0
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
    # Between two staves, a box-centre distance difference smaller than this is
    # within pixel quantisation, not evidence of ownership. Both candidates are
    # kept and resolved by staff-specific ledger evidence, then by lattice
    # alignment, then by staff id.
    notehead_owner_tie_u: float = 0.20
    # Vertical tolerance for a detected ledger segment to be treated as
    # supporting a head centre. A head drawn on a ledger has its centre within
    # a quarter space (0.25u) of it; anything farther is ink that merely sits
    # nearby (a beam, or another head's ledger).
    notehead_owner_ledger_tolerance_u: float = 0.25
    notehead_clef_zone_u: float = 5.0

    # --- Pitch identification (Phase 05) ------------------------------
    # A centre farther than this many diatonic steps (u/2 each) from the
    # nearest line/space is flagged for review. It is still assigned the
    # nearest pitch so downstream stages always receive a value.
    pitch_ambiguity_threshold_steps: float = 0.30
    # Status-aware API (``identify_pitch``/``identify_pitches``): a residual
    # larger than this fraction of the staff space is reported as
    # ``unresolved`` instead of being rounded to a pitch. The nearest lattice
    # position is at most 0.25u away, so a larger value could never reject
    # anything. 0.20u is calibrated on the human-annotated centres: 110/116
    # systems 1-2 annotations and 171/171 systems 3-5 annotations lie inside
    # it, and the six exceptions sit exactly at 0.25u (halfway between two
    # lattice positions at u = 6 px, where no mapping is correct). At the
    # sample's u = 6 px, 0.20u is 1.2 px, which absorbs the half-pixel centre
    # quantisation instead of rejecting genuine notes.
    pitch_lattice_tolerance_u: float = 0.20

    # --- Accidental detection (Phase 06) -------------------------------
    # An accidental is printed immediately left of the notehead it modifies.
    # The search window is deliberately narrow so a neighbouring note's
    # accidental is not pulled across a wide chord or beam.
    accidental_search_left_u: float = 2.5
    accidental_search_vertical_u: float = 1.5
    # The notehead itself occupies about 0.68u to each side of its centre;
    # starting this far left keeps the head out of the glyph crop.
    # The crop may reach into the head; candidates overlapping any notehead
    # bbox are discarded, so this only prevents a glyph's right edge being
    # clipped. The tightest fixture gap is still ~0.4u.
    accidental_note_gap_u: float = 0.35
    # Staff/ledger lines are removed with a horizontal opening. Accidental
    # strokes are shorter than 1.5u, so they survive the opening.
    accidental_line_kernel_u: float = 1.5
    # A removed two-pixel staff line can leave a four-row gap in a glyph's
    # vertical stroke; seven rows reconnect it without joining neighbours.
    accidental_close_kernel_px: int = 7
    # Glyph shape gates. A sharp is ~1.7u tall, a flat ~1.2u, a natural
    # ~1.7u; dots, rests, stems and barlines fall outside these limits.
    accidental_min_width_u: float = 0.35
    accidental_max_width_u: float = 1.40
    accidental_min_height_u: float = 0.90
    accidental_max_height_u: float = 1.95
    accidental_min_area_u2: float = 0.25
    accidental_max_area_u2: float = 2.50
    accidental_min_fill_ratio: float = 0.08
    accidental_max_fill_ratio: float = 0.90
    # Normalized cross-correlation against the three font templates.
    accidental_template_size: int = 64
    accidental_min_score: float = 0.45
    accidental_min_margin: float = 0.08
    # Association: the nearest eligible head to the glyph's right, within
    # one search window. Heads in the same chord cluster are separated by
    # vertical distance, and a near tie is reported as ambiguous.
    accidental_association_gap_u: float = 2.5
    accidental_association_vertical_u: float = 1.5
    accidental_chord_dx_u: float = 0.50
    accidental_chord_dy_tie_u: float = 0.30
    # A candidate component that is mostly inside a notehead box is that
    # notehead, not an accidental. The fraction is of the component's bbox
    # area; a genuine accidental only grazes a tightly spaced neighbour.
    accidental_max_notehead_overlap: float = 0.50
    # An accidental must end at (or before) the left edge of the head it
    # modifies. A few pixels of bbox slack absorb line-aware padding, but a
    # notehead that sits on top of the glyph cannot be its target.
    accidental_head_overlap_tolerance_u: float = 0.15

    # --- Note annotation (Phase 07) -----------------------------------
    # Labels are sized and displaced relative to the owning staff's ``u``.
    # A DejaVu Sans glyph at 1.8u has an ink height near one staff space, so
    # the label stays readable without hiding the score at the sample's
    # u = 6 px. The halo is a thin white outline, not a filled text box.
    annotation_font_size_u: float = 1.8
    annotation_label_gap_u: float = 0.40
    annotation_halo_width_u: float = 0.15
    annotation_collision_padding_u: float = 0.15
    annotation_notehead_clearance_u: float = 0.20
    annotation_edge_margin_u: float = 0.10
    # Deterministic search around the initial above-notehead position.
    annotation_horizontal_step_u: float = 0.70
    annotation_horizontal_max_u: float = 3.00
    annotation_vertical_step_u: float = 0.90
    annotation_vertical_max_u: float = 3.60
    # Off by default: the normal output stays an uncluttered score. A leader
    # line can be enabled for displaced labels when inspecting dense pages.
    annotation_leader_line: bool = False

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
    # Stem suppression cuts a slanted beam into short bars that are head-sized.
    # Such a bar is recognisable locally: its component is a thin stroke much
    # longer than the candidate window and no head can be that long and thin.
    # A head merged with beam ink stays thicker than `max_height`, and a head
    # whose own component is head-sized never satisfies the window ratio.
    notehead_beam_fragment_min_span_u: float = 2.0
    notehead_beam_fragment_window_ratio: float = 1.5
    notehead_beam_fragment_max_height_u: float = 1.2
    notehead_beam_fragment_min_aspect: float = 2.2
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

    # Numeral / notation-text guard. Tempo marks are a horizontal run of
    # small glyphs above a system's top staff; genuine high notes there sit
    # on a staff or ledger line, so line support separates the two.
    notehead_tempo_zone_gap_u: float = 1.0
    notehead_tempo_glyph_min_height_u: float = 0.25
    notehead_tempo_glyph_max_height_u: float = 2.2
    notehead_tempo_glyph_max_width_u: float = 2.5
    notehead_tempo_row_gap_u: float = 1.0
    notehead_tempo_row_min_glyphs: int = 3
    # Time signatures are two numerals stacked right after a barline (or,
    # for the first measure, right after the clef). Their ink column is
    # narrow but reaches across every inter-line space, from the top to the
    # bottom staff line, which no single head or chord does. Within such a
    # column a rejected candidate must also be a narrow, stretched component.
    notehead_numeral_zone_u: float = 3.0
    notehead_numeral_column_merge_gap_u: float = 0.5
    notehead_numeral_column_min_width_px: int = 3
    notehead_numeral_column_max_width_u: float = 2.0
    notehead_numeral_column_min_height_u: float = 3.2
    notehead_numeral_min_component_height_u: float = 1.35
    notehead_numeral_max_component_width_u: float = 1.6

    # Beam-bar guard (Fix 5). Stem suppression cuts a slanted beam into short
    # bars whose window is head-sized. The ink through a bar's own middle rows
    # is a continuous stroke wider than any notehead, while a genuine head
    # keeps a head-wide run even where a beam touches its box. The flat/narrow
    # branches cover horizontal beam bars and stem-like columns respectively.
    notehead_beam_bar_min_run_u: float = 1.5
    notehead_beam_bar_min_width_u: float = 1.55
    notehead_beam_bar_max_height_u: float = 1.25
    notehead_beam_bar_max_density: float = 0.6
    notehead_flat_bar_min_width_u: float = 1.2
    notehead_flat_bar_max_height_u: float = 0.6
    notehead_flat_bar_min_aspect: float = 1.8
    notehead_narrow_column_max_width_u: float = 0.65
    notehead_narrow_column_min_height_u: float = 1.6


DEFAULT_CONFIG = DetectionConfig()
