"""Offline attacker environment backed by the MTD orchestrator.

The in-force ground truth at a timestamp is the latest orchestration snapshot at or before it.
``harness.live_environment`` answers ground truth the same way and adds a live executor.
"""

from __future__ import annotations

from dataclasses import dataclass

from measurement.models import GroundTruthInventory
from mtd.orchestrator import OrchestrationResult


@dataclass(frozen=True)
class OfflineEnvironment:
    """Wraps one trial's orchestration output as a probeable environment."""

    orchestration: OrchestrationResult

    def ground_truth_at(self, timestamp: str) -> GroundTruthInventory:
        return self.orchestration.ground_truth_at(timestamp)
