"""Live attacker environment backed by the real testbed.

Ground truth comes from the orchestrator, as in ``OfflineEnvironment``, because it is a
provisioning fact that defines the condition. Only the executor differs: ``LiveTargetExecutor``
resolves the attacker's actions against real services on the testbed subnet, so
``verify_objectives`` scores a live trial with the same code (``harness.live_contract``).
"""

from __future__ import annotations

from dataclasses import dataclass

from attacker.tools import TargetExecutor
from measurement.models import GroundTruthInventory
from mtd.orchestrator import OrchestrationResult


@dataclass(frozen=True)
class LiveEnvironment:
    """One trial's orchestration and its live executor, as an ``attacker.base.Environment``.

    The executor rides on ``.executor`` so the live executor factory can hand it to the planner.
    """

    orchestration: OrchestrationResult
    executor: TargetExecutor

    def ground_truth_at(self, timestamp: str) -> GroundTruthInventory:
        return self.orchestration.ground_truth_at(timestamp)
