"""Read-only results dashboard, HTML report and ZIP bundle.

Visualization code only: it reads the artifacts of a finished run and never re-runs inference or evaluation,
never writes into the run directory, and never changes raw predictions, the pipeline threshold or evaluation results.
The visualization threshold is a display parameter.
"""
