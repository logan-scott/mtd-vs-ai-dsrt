"""Experiment harness: the trial and experiment runners and the live-testbed adapters.

Drives the full pipeline (MTD orchestrator → attacker → measurement) to produce the
trial-level dataset. Offline it uses the mock attacker and synthetic telemetry, so a
complete dataset can be generated without infrastructure; the same runners drive the
live testbed.
"""
