"""Collectors: deterministic parsers from JSONL/JSON trial fixtures into typed models.

``load_trial_inputs`` assembles a ``TrialInputs`` from a fixture trial directory. Parsing is
deterministic and preserves source ordering.
"""

from measurement.collectors.parsers import load_trial_inputs

__all__ = ["load_trial_inputs"]
