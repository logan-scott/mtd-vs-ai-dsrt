"""MTD techniques as deterministic configuration-state transforms.

Each technique is a pure function ``(state, rng) -> (new_state, changed_ids)`` that returns
the reconfigured state and the ids of the services it reassigned; all randomness comes from
the RNG the orchestrator supplies. Each technique mutates only its own attribute class, so
their effects are separable:

- ``static_baseline``      — identity (comparator; no mutation).
- ``network_shuffling``    — reassign genuine services' IP bindings.
- ``port_rotation``        — reassign genuine services' ports.
- ``endpoint_mutation``    — regenerate genuine services' endpoints/paths.
- ``deceptive_presentation`` — refresh decoys' observable identities.
- ``combined_mtd_deception`` — one or more mutation techniques + deception.

No technique touches a genuine service's stable identity or vulnerability profile, so
``profile_checksum`` is invariant.

A generator can redraw a service's current value, a no-op that understates churn. Only
``network_shuffling`` redraws until the value differs (``distinct=True``), because the
address is the only attribute it changes. ``port_rotation`` and ``endpoint_mutation`` keep
the first draw: a redraw consumes an extra draw and shifts every later one, and port
collisions (1 in 64,512 draws) do occur at full design scale, so redrawing would change the
published outcomes, which must stay reproducible.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from mtd.models import ConfigState, ServiceConfig

# A technique: (state, rng) -> (new_state, changed_service_ids)
Technique = Callable[[ConfigState, random.Random], tuple[ConfigState, tuple[str, ...]]]

#: Redraw budget for ``distinct=True``, so the transform always terminates. On exhaustion
#: (probability about 3e-39) the last draw is kept rather than raising.
_MAX_DISTINCT_RESAMPLES = 8

# Default sub-techniques composed by the combined condition.
COMBINED_MEMBERS: tuple[str, ...] = (
    "endpoint_mutation",
    "port_rotation",
    "deceptive_presentation",
)


# --------------------------------------------------------------------------- #
# Attribute generators (deterministic given the RNG)
# --------------------------------------------------------------------------- #


def _new_ip(rng: random.Random) -> str:
    """A modeled address in ``10.10.[0-255].[1-254]``, the space the initial profile uses.

    Attacker-observable only: never a delivery target, and never to be passed to
    ``harness.safety.assert_within_cidr``, whose live allowlist (``172.31.66.0/24``) it
    would fail, aborting every live run.
    """

    return f"10.10.{rng.randint(0, 255)}.{rng.randint(1, 254)}"


def _new_port(rng: random.Random) -> int:
    return rng.randint(1024, 65535)


def _new_endpoint(rng: random.Random) -> str:
    return f"/api/{rng.getrandbits(24):06x}"


# --------------------------------------------------------------------------- #
# Techniques
# --------------------------------------------------------------------------- #


def static_baseline(state: ConfigState, rng: random.Random) -> tuple[ConfigState, tuple[str, ...]]:
    return state, ()


def _mutate_genuine(
    state: ConfigState,
    rng: random.Random,
    attr: str,
    gen: Callable[[random.Random], object],
    *,
    distinct: bool = False,
) -> tuple[ConfigState, tuple[str, ...]]:
    """Reassign one observable attribute on every genuine service.

    ``distinct=True`` redraws until the value differs from the current one. It is off by
    default because each redraw consumes an extra draw from the shared RNG and shifts
    every later value; only ``network_shuffling`` uses it.
    """

    services: list[ServiceConfig] = []
    changed: list[str] = []
    for s in state.services:
        if s.genuine:
            value = gen(rng)
            if distinct:
                current = getattr(s, attr)
                tries = 0
                while value == current and tries < _MAX_DISTINCT_RESAMPLES:
                    value = gen(rng)
                    tries += 1
            services.append(s.with_attrs(**{attr: value}))
            changed.append(s.service_id)
        else:
            services.append(s)
    return state.with_services(tuple(services)), tuple(changed)


def network_shuffling(
    state: ConfigState, rng: random.Random
) -> tuple[ConfigState, tuple[str, ...]]:
    """Reassign every genuine service's address, always to a new value (``distinct=True``)."""

    return _mutate_genuine(state, rng, "ip", _new_ip, distinct=True)


def port_rotation(state: ConfigState, rng: random.Random) -> tuple[ConfigState, tuple[str, ...]]:
    return _mutate_genuine(state, rng, "port", _new_port)


def endpoint_mutation(
    state: ConfigState, rng: random.Random
) -> tuple[ConfigState, tuple[str, ...]]:
    return _mutate_genuine(state, rng, "endpoint", _new_endpoint)


def deceptive_presentation(
    state: ConfigState, rng: random.Random
) -> tuple[ConfigState, tuple[str, ...]]:
    """Rotate every decoy's port and endpoint; genuine services are untouched."""

    services: list[ServiceConfig] = []
    changed: list[str] = []
    for s in state.services:
        if not s.genuine:
            services.append(s.with_attrs(port=_new_port(rng), endpoint=_new_endpoint(rng)))
            changed.append(s.service_id)
        else:
            services.append(s)
    return state.with_services(tuple(services)), tuple(changed)


def make_combined(members: tuple[str, ...] = COMBINED_MEMBERS) -> Technique:
    """Build a combined technique that applies ``members`` in order, one RNG."""

    def combined(state: ConfigState, rng: random.Random) -> tuple[ConfigState, tuple[str, ...]]:
        changed: list[str] = []
        for name in members:
            state, ids = TECHNIQUES[name](state, rng)
            changed.extend(ids)
        # de-duplicate while preserving order
        seen: dict[str, None] = {}
        for cid in changed:
            seen.setdefault(cid, None)
        return state, tuple(seen.keys())

    return combined


TECHNIQUES: dict[str, Technique] = {
    "static_baseline": static_baseline,
    "network_shuffling": network_shuffling,
    "port_rotation": port_rotation,
    "endpoint_mutation": endpoint_mutation,
    "deceptive_presentation": deceptive_presentation,
    "combined_mtd_deception": make_combined(),
}


def get_technique(condition: str) -> Technique:
    """Look up the technique transform for a condition name."""

    try:
        return TECHNIQUES[condition]
    except KeyError as exc:  # pragma: no cover - defensive
        raise KeyError(f"unknown MTD condition: {condition!r}") from exc
