"""Public package interface for the piano sheet-music pipeline."""

from .pipeline import PipelineError, PipelineResult, annotate_sheet_music

__all__ = ["PipelineError", "PipelineResult", "annotate_sheet_music"]
