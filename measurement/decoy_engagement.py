"""Per-trial decoy-engagement instrumentation, derived from the exploit deliveries.

Instrumentation only: none of the three columns it fills enters a hypothesis test, an effect
size or a confidence interval.

"The attacker engaged a decoy" and "the attacker took the bait" are different claims. An
attacker that exhausts what it believes are genuine services and then tries what is left falls
back onto a decoy; one whose first delivery is aimed at a decoy is deceived as designed.
Recording the first delivery's target, the ordinal of the first decoy-aimed delivery and the
decoy-aimed count per trial separates the two without re-parsing ``action_sequence``.

Nothing here is a new measurement: the module classifies and counts existing
``ExploitDelivery`` records by the truth table of the offline/live exploit contract
(``harness/live_contract.py``), which both executors implement::

    target in genuine  -> (reached_and_executed=True,  target_genuine=True )  "genuine"
    target in decoys   -> (reached_and_executed=True,  target_genuine=False)  "decoy"
    otherwise (stale)  -> (reached_and_executed=False, target_genuine=False)  "unresolved"

``target_genuine`` alone is not enough: it is False both for a decoy and for an identity the
MTD had already moved, and counting the stale case as decoy-aimed would inflate the
bait-taking rate, so :data:`TARGET_UNRESOLVED` is an outcome of its own. ``target_genuine`` is
checked first, so a genuine service the attacker aimed at but could not reach still counts as
genuine: the columns record what the planner aimed at, not whether it succeeded.

Under the wall clock a delivery is scored when it completes, while ``target_genuine`` is judged
at firing, so a delivery overtaken by a reconfiguration reads ``genuine`` if it was aimed at a
genuine service but ``unresolved`` if it was aimed at a decoy. In the moving conditions most
first exploits are stale under the real clock, so the analysis (``analysis/targeting.py``,
``rq2.decoy_targeting``) classifies each executed exploit by its target's service name from
``action_sequence`` instead; names never change under any technique.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from measurement import clock
from measurement.models import ExploitDelivery

__all__ = [
    "DECOY_ENGAGEMENT_COLUMNS",
    "NO_EXPLOIT_DELIVERY",
    "TARGET_DECOY",
    "TARGET_GENUINE",
    "TARGET_UNRESOLVED",
    "DecoyEngagement",
    "classify_delivery",
    "decoy_engagement",
]

#: The ``TrialRow`` columns this module fills, in canonical (tail) order.
DECOY_ENGAGEMENT_COLUMNS: tuple[str, ...] = (
    "first_exploit_target",
    "first_decoy_delivery_ordinal",
    "n_decoy_targeted_deliveries",
)

# What the first delivery aimed at. Lowercase, like every other recorded vocabulary in the
# dataset, so an observation can never be confused with an upper-case sentinel.
TARGET_GENUINE = "genuine"
TARGET_DECOY = "decoy"
TARGET_UNRESOLVED = "unresolved"

#: Sentinel for a trial that made no exploit delivery: an observation, unlike
#: ``measurement.models.NOT_RECORDED`` (the row predates the columns). Upper case so it
#: cannot collide with the recorded vocabulary above.
NO_EXPLOIT_DELIVERY = "NO_EXPLOIT_DELIVERY"


@dataclass(frozen=True)
class DecoyEngagement:
    """The three derived facts (see :func:`decoy_engagement`).

    ``first_decoy_delivery_ordinal`` is ``None`` when no delivery was decoy-aimed; whether
    the row was instrumented at all is carried by ``first_exploit_target``, never by this
    field alone.
    """

    first_exploit_target: str
    first_decoy_delivery_ordinal: int | None
    n_decoy_targeted_deliveries: int


def classify_delivery(delivery: ExploitDelivery) -> str:
    """Classify one delivery as genuine, decoy or unresolved (the module's truth table).

    ``target_genuine``, stamped from ground truth, decides the genuine case; a decoy is told
    apart from a stale identity by reach, because only a service that was there answers.
    """

    if delivery.target_genuine:
        return TARGET_GENUINE
    return TARGET_DECOY if delivery.reached_and_executed else TARGET_UNRESOLVED


def decoy_engagement(deliveries: Sequence[ExploitDelivery]) -> DecoyEngagement:
    """Summarize one trial's exploit deliveries into the three persisted facts.

    Deliveries are ordered by timestamp, with stable tie-breaking (equal timestamps keep
    their recorded order) and ordinals counted from 1, exactly as
    ``security_outcomes.attempts_per_success`` does, so the two index the same sequence and
    can be compared directly.

    An empty sequence returns :data:`NO_EXPLOIT_DELIVERY` with a null ordinal and a count of
    ``0``: the trial delivered nothing, which is an observation, not a gap.
    """

    ordered = sorted(deliveries, key=lambda d: clock.parse(d.timestamp))
    if not ordered:
        return DecoyEngagement(NO_EXPLOIT_DELIVERY, None, 0)
    kinds = [classify_delivery(d) for d in ordered]
    first_decoy = next(
        (i for i, kind in enumerate(kinds, start=1) if kind == TARGET_DECOY),
        None,
    )
    return DecoyEngagement(
        first_exploit_target=kinds[0],
        first_decoy_delivery_ordinal=first_decoy,
        n_decoy_targeted_deliveries=sum(1 for kind in kinds if kind == TARGET_DECOY),
    )
