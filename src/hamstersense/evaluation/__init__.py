"""Comparative evaluation of identification/tracking candidates against independent annotations. No result is ever produced without annotations and a run."""
from .annotations import Annotation, load_annotation, validate_annotation
from .metrics import evaluate_track
from .runner import run_candidate, run_comparison, write_report

__all__ = ["Annotation", "load_annotation", "validate_annotation", "evaluate_track", "run_candidate", "run_comparison", "write_report"]
