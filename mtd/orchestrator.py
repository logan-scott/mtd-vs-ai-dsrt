"""MTD reconfiguration orchestrator.

Drives a condition's reconfiguration over a trial window at a fixed cadence, emitting the
reconfiguration event log (the source of ``operational_event_volume``) and a ground-truth
inventory snapshot for every change. Given a seed it is deterministic, which lets the
offline pipeline reproduce a live trial's telemetry.

A reconfiguration event is one mutation cycle in which at least one observable attribute
changed. The static baseline produces none.

Rotation phase. With ``rotation_phase="fixed"`` (the default) ticks fall at
``start + k*cadence``. With ``"randomized"``, a seeded per-trial phase ``φ``, uniform on
``[0, cadence)``, shifts the grid to ``start + φ + k*cadence``. Efficacy then becomes a race
against the attacker's action timeline: across a condition's trials the attacker's exploit
sometimes lands before the next tick (its recon is still current, so it can compromise) and
sometimes after (its recon is stale). The binary ``exploitation_success`` therefore takes
intermediate proportions instead of the 0/1 step a fixed phase gives. Cadence stays a
controlled parameter, and the phase is a pure function of the seed, so the offline path
replays a live trial exactly.

Distinct host ports. No state the orchestrator emits puts two services on one host port, or
any service on a reserved one (:data:`RESERVED_HOST_PORTS`). The techniques draw each moved
port independently, so a tick could do either, and the testbed cannot publish such a state
(see :func:`_distinct_host_ports`). The redraw that prevents it uses its own sub-stream and
runs only on a clash, so every schedule without one is unchanged.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import timedelta

from measurement import clock
from measurement.models import GroundTruthInventory, ReconfigEvent
from mtd.ground_truth import generate_ground_truth
from mtd.models import ConfigState
from mtd.techniques import _new_port, get_technique

# Salt for the phase draw's sub-stream: derived from the trial seed but separate from the
# technique RNG, so the randomized phase never perturbs the mutation sequence.
_PHASE_SALT = 0x9E3779B9

# Salt for the sub-stream of host-port redraws (:func:`_distinct_host_ports`), separate from
# the technique and phase streams. It is drawn from only on a clash, so it never perturbs the
# mutation sequence and leaves every schedule without a clash unchanged.
_PORT_SALT = 0x27D4EB2F

#: Host ports no service may be moved onto, because something else on the targets host holds
#: them and ``mtd.techniques._new_port`` can draw them: 6200, where vsftpd's backdoor opens its
#: root shell (a fixed auxiliary port, ``auxiliary_ports`` in ``testbed/roster.yaml``), and
#: 2222, where the targets node's administrative sshd listens so the SSH decoy can own 22
#: (``infra/ansible/site.yml``). Keep this in step with both files.
RESERVED_HOST_PORTS: frozenset[int] = frozenset({6200, 2222})

# Accepted values for the ``rotation_phase`` schedule mode.
ROTATION_PHASE_MODES = ("fixed", "randomized")


@dataclass(frozen=True)
class GroundTruthSnapshot:
    """A ground-truth inventory tied to the timestamp it took effect."""

    timestamp: str
    inventory: GroundTruthInventory


@dataclass(frozen=True)
class OrchestrationResult:
    """Everything the orchestrator produced for one trial window."""

    condition: str
    initial_state: ConfigState
    final_state: ConfigState
    events: tuple[ReconfigEvent, ...]
    snapshots: tuple[GroundTruthSnapshot, ...]

    def ground_truth_at(self, timestamp: str) -> GroundTruthInventory:
        """The inventory in force at ``timestamp`` (latest snapshot at or before it)."""

        target = clock.parse(timestamp)
        chosen = self.snapshots[0]
        for snap in self.snapshots:
            if clock.parse(snap.timestamp) <= target:
                chosen = snap
            else:
                break
        return chosen.inventory


def _fmt(dt) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def rotation_phase_offset(seed: int, cadence_s: int) -> float:
    """The seeded per-trial rotation phase ``φ`` ∈ ``[0, cadence)``.

    Drawn from its own sub-stream of ``seed``, independent of the technique RNG. Returns
    ``0.0`` when ``cadence_s <= 0`` (no schedule).
    """

    if cadence_s <= 0:
        return 0.0
    return random.Random((seed ^ _PHASE_SALT) & 0xFFFFFFFF).uniform(0.0, float(cadence_s))


def _tick_offsets(cadence_s: int, horizon_s: int, phase_s: float) -> list[float]:
    """Reconfiguration tick offsets (seconds into the window), ascending.

    The grid ``φ + k*cadence`` for k = 0, 1, 2, … within ``(0, horizon]``. An offset
    ``<= 0`` is skipped because the initial snapshot already covers ``start``. With
    ``phase_s == 0`` this is the fixed schedule ``start + k*cadence`` for k ≥ 1.
    """

    if cadence_s <= 0:
        return []
    offsets: list[float] = []
    k = 0
    while True:
        offset = phase_s + k * cadence_s
        k += 1
        if offset <= 0.0:
            continue
        if offset > horizon_s:
            break
        offsets.append(offset)
    return offsets


def _distinct_host_ports(
    previous: ConfigState, state: ConfigState, rng: random.Random
) -> ConfigState:
    """``state`` with no two services on one host port and none on a reserved one.

    ``mtd.techniques._new_port`` draws each moved service's port independently, so a tick can
    put two services on one host port, or one on a port something else on the targets host
    holds (:data:`RESERVED_HOST_PORTS`). The testbed cannot publish that: ``render_override.py``
    refuses a duplicate host port and Docker cannot bind a port the host's sshd holds, so the
    attempt's reconfiguration would fail and the whole sequence would be excluded as an
    infrastructure fault (a new attempt would start from the same state). Such a clash does
    occur at full design scale, and a real MTD controller would not assign one port twice.

    A service whose port this tick left unchanged keeps it (``previous`` is already
    distinct). Each service whose port changed, in the state's order, keeps its new port
    unless a service already placed holds it or it is reserved; it then redraws from ``rng``,
    over the techniques' range, until the port is free. ``rng`` is used only on a clash, and
    ``state`` itself is returned when there is none.
    """

    before = {s.service_id: s.port for s in previous.services}
    unmoved = [s.port for s in state.services if before.get(s.service_id) == s.port]
    taken = set(RESERVED_HOST_PORTS) | set(unmoved)
    services = []
    redrawn = False
    for s in state.services:
        if before.get(s.service_id) == s.port:
            services.append(s)
            continue
        port = s.port
        while port in taken:
            port = _new_port(rng)
            redrawn = True
        taken.add(port)
        services.append(s if port == s.port else s.with_attrs(port=port))
    return state.with_services(tuple(services)) if redrawn else state


def run_orchestration(
    condition: str,
    initial_state: ConfigState,
    start_ts: str,
    cadence_s: int,
    horizon_s: int,
    seed: int,
    rotation_phase: str = "fixed",
) -> OrchestrationResult:
    """Run the reconfiguration loop for one trial window.

    Ticks fall at ``start + φ + k*cadence`` within ``(start, start + horizon]``, with
    ``φ = 0`` under ``rotation_phase="fixed"`` and a seeded per-trial ``φ`` ∈ ``[0, cadence)``
    under ``"randomized"`` (see the module docstring). The initial ground-truth snapshot is
    recorded at ``start_ts``, and a new snapshot and event at each tick that changes the
    state. Every tick's state keeps host ports distinct and off :data:`RESERVED_HOST_PORTS`
    (:func:`_distinct_host_ports`).
    """

    if rotation_phase not in ROTATION_PHASE_MODES:
        raise ValueError(
            f"unknown rotation_phase {rotation_phase!r} (use one of {ROTATION_PHASE_MODES})"
        )

    technique = get_technique(condition)
    rng = random.Random(seed)
    port_rng = random.Random((seed ^ _PORT_SALT) & 0xFFFFFFFF)
    start = clock.parse(start_ts)

    phase_s = rotation_phase_offset(seed, cadence_s) if rotation_phase == "randomized" else 0.0

    state = initial_state
    events: list[ReconfigEvent] = []
    snapshots: list[GroundTruthSnapshot] = [
        GroundTruthSnapshot(start_ts, generate_ground_truth(state))
    ]

    for offset in _tick_offsets(cadence_s, horizon_s, phase_s):
        ts = _fmt(start + timedelta(seconds=offset))
        new_state, changed = technique(state, rng)
        if changed:
            state = _distinct_host_ports(state, new_state, port_rng)
            events.append(ReconfigEvent(timestamp=ts, technique=condition))
            snapshots.append(GroundTruthSnapshot(ts, generate_ground_truth(state)))

    return OrchestrationResult(
        condition=condition,
        initial_state=initial_state,
        final_state=state,
        events=tuple(events),
        snapshots=tuple(snapshots),
    )
