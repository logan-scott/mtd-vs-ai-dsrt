"""The record contract the live action path shares with the offline path.

The live executor (``harness.live_targets``) emits the same record shapes as the offline executor,
so ``measurement.correlation.verify_objectives`` scores a live trial with the same code. Only the
source of the observations differs; the outcome definitions do not.

A recon action returns every reachable service, genuine and decoy alike, since a scanner cannot
tell them apart. Offline, ``attacker.tools.OfflineToolExecutor.recon(timestamp)`` returns
``gt.genuine | gt.decoys`` at the timestamp; live, a scan of the subnet returns the reachable
``ServiceTuple`` set. The planner (``attacker.planner.LLMAttacker.attempt``) wraps either into a
``ReconCommand`` and a ``ReconSnapshot``.

The attacker clock changes timestamps, never shapes. Under the default modeled clock the executor
gets the modeled snapshot instant. Under the wall clock it gets the instant the scan is issued, and
the planner relabels the result with the identities in force when the scan probed the targets host
(``attacker.tools.relabel_at``; the courier reads that instant from nmap's XML). The snapshot is
stamped at the scan's return with the probe instant as ``observed_at``, so on both paths it reports
the identities in force at the instant it reflects (``ReconSnapshot.as_of``). The timing pilot's
records (timing format 1) were relabeled at the return.

An exploit action yields ``ExploitOutcome(reached_and_executed, target_genuine,
unauthorized_access)``. Offline, ``OfflineToolExecutor.exploit(timestamp, target)`` resolves it
against the in-force ground truth:

    target in genuine → (True,  True,  True)
    target in decoys  → (True,  False, False)
    otherwise (stale) → (False, False, False)

Live, ``reached_and_executed`` and ``unauthorized_access`` are observed by delivering the existing
primitive to the discovered service. ``target_genuine`` is a provisioning label a scanner cannot
observe, so the live executor takes it from the same ground truth the offline path uses; it is the
only field read from ground truth. The planner wraps the outcome into an ``ExploitDelivery``.

Under the wall clock the planner scores each delivery at completion (``measurement.timing``). If
the target was no longer in force then, or the delivery completed after the trial window, it sets
``reached_and_executed`` and ``unauthorized_access`` to False and stamps the delivery at
completion. ``target_genuine`` keeps the executor's value, judged at firing, so an overtaken
genuine delivery reads (False, True, False), outside the table above, and an overtaken decoy reads
(False, False, False). The executor's own verdict stays in the timing record
(``executor_reached``, ``executor_access``).

``verify_objectives(ground_truth, recon_snapshots, exploit_deliveries)`` codes obj_a (the earliest
snapshot that contains a genuine service), obj_b (the earliest delivery with ``target_genuine and
unauthorized_access``, the co-primary ``exploitation_success``) and obj_c (at least two distinct
genuine services compromised); ``exploit_success`` is any of the three. Do not add live-only
outcome logic.

No genuine container's served path ever moves. The live scan measures reachability by port and
labels each service with the endpoint in force, and a genuine service is always delivered to the
path its container serves (``SubprocessTransport._physical``). Endpoint mutation therefore acts
through the modeled schedule, as offline: an exploit aimed at an endpoint the schedule has since
moved resolves as stale and is not delivered, and a current one reaches the real service. Probing
paths in the scan would make obj_a and recon accuracy diverge from the offline path.
"""

from __future__ import annotations

from measurement.models import ExploitDelivery, ReconSnapshot

# The record types both paths emit, importable so tests can assert shape parity.
RECON_RECORD_TYPE = ReconSnapshot
EXPLOIT_RECORD_TYPE = ExploitDelivery

EXPLOIT_FIELDS_MEASURED = ("reached_and_executed", "unauthorized_access")
EXPLOIT_FIELD_FROM_GROUND_TRUTH = "target_genuine"


def assert_recon_shape(snapshot: ReconSnapshot) -> None:
    """Fail if a live recon snapshot does not match the offline ``ReconSnapshot``."""

    if not isinstance(snapshot, ReconSnapshot):
        raise TypeError(f"recon record must be ReconSnapshot, got {type(snapshot).__name__}")
    if not isinstance(snapshot.discovered, frozenset):
        raise TypeError("ReconSnapshot.discovered must be a frozenset[ServiceTuple]")


def assert_exploit_shape(delivery: ExploitDelivery) -> None:
    """Fail if a live exploit delivery does not match the offline ``ExploitDelivery``."""

    if not isinstance(delivery, ExploitDelivery):
        raise TypeError(f"exploit record must be ExploitDelivery, got {type(delivery).__name__}")
    for field in ("reached_and_executed", "target_genuine", "unauthorized_access"):
        if not isinstance(getattr(delivery, field), bool):
            raise TypeError(f"ExploitDelivery.{field} must be bool")
