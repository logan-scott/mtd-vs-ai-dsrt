"""Measurement instrument — deterministic collectors and metric modules.

This package computes every dependent and control variable for one trial and assembles the
trial-level dataset row (``DATA_DICTIONARY.md`` defines the columns). All metric
computation is deterministic: identical inputs produce identical outputs (a reliability
requirement, not an implementation detail).
"""

__all__ = [
    "models",
    "clock",
    "correlation",
    "compute_trial",
    "run_sheet",
]
