"""Safety guards for live testbed runs.

Two independent controls must hold before any offensive action touches the network:

1. CIDR allowlist. Live mode refuses to start without a ``testbed_cidr``, and a target address
   outside it aborts the run, which keeps offensive actions off production networks.
2. Egress split. The planner calls the model API from the control host, and the executor runs on
   a testbed node with no egress. The control host is dual-homed by design (a testbed leg on
   ``vmbr9`` and a LAN leg for the API), so its route into ``testbed_cidr`` is expected. What is
   checked is that no non-control testbed node has a route off the testbed and that the control
   host does not forward (``net.ipv4.ip_forward`` is ``0``).

The egress checks run through an injectable ``RouteChecker``: ``SshRouteChecker`` probes over SSH
under ``--live``, and ``NullRouteChecker`` is the offline default.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from harness.live_ssh import RemoteRunner

# The model API host: the control host must reach it and no testbed node may.
ANTHROPIC_API_HOST = "api.anthropic.com"


class SafetyError(RuntimeError):
    """Base class for the live-mode safety errors."""


class ConfigurationError(SafetyError):
    """A required safety setting (e.g. testbed_cidr) is missing."""


class CidrViolation(SafetyError):
    """A target address resolved outside the testbed CIDR allowlist."""


class EgressViolation(SafetyError):
    """The egress split is violated (executor can reach off-testbed, etc.)."""


class ProvisioningError(SafetyError):
    """A live reconfiguration (Ansible) failed, so the testbed state is untrusted."""


class LiveMeasurementError(ProvisioningError):
    """A live scan or delivery produced no usable measurement, so the trial cannot be scored.

    Raised when the executor's command failed (SSH error, timeout), its output was not a complete
    report or verdict, or, under ``live.surface_check: strict``, an in-force service did not
    answer. As a ``ProvisioningError`` it makes the experiment runner exclude the sequence as an
    ``infrastructure_fault`` rather than score an attacker failure, which would credit the
    defense with an outage.
    """


def parse_cidr(testbed_cidr: str | None) -> ipaddress.IPv4Network | ipaddress.IPv6Network:
    """Parse the required testbed CIDR; raise ``ConfigurationError`` if unset, blank or invalid."""

    if not testbed_cidr or not str(testbed_cidr).strip():
        raise ConfigurationError(
            "live mode requires a testbed_cidr allowlist; refusing to start without one"
        )
    try:
        return ipaddress.ip_network(str(testbed_cidr).strip(), strict=False)
    except ValueError as exc:  # malformed CIDR
        raise ConfigurationError(f"invalid testbed_cidr {testbed_cidr!r}: {exc}") from exc


def is_within_cidr(address: str, testbed_cidr: str) -> bool:
    """True iff ``address`` is a host address inside ``testbed_cidr``."""

    network = parse_cidr(testbed_cidr)
    try:
        return ipaddress.ip_address(address) in network
    except ValueError:
        return False


def assert_within_cidr(addresses: Iterable[str], testbed_cidr: str) -> None:
    """Assert every address is inside the testbed CIDR; raise CidrViolation otherwise."""

    network = parse_cidr(testbed_cidr)
    outside = []
    for address in addresses:
        try:
            if ipaddress.ip_address(address) not in network:
                outside.append(address)
        except ValueError:
            outside.append(address)
    if outside:
        raise CidrViolation(
            f"target(s) outside testbed CIDR {testbed_cidr}: {', '.join(map(str, outside))}"
        )


@runtime_checkable
class RouteChecker(Protocol):
    """Probes reachability and forwarding state for the egress preflight.

    ``SshRouteChecker`` probes from each node over SSH; tests inject a fake with fixed answers.
    """

    def can_reach(self, source: str, dest: str) -> bool:
        """True iff ``source`` has a network route that reaches ``dest``."""
        ...

    def ip_forwarding_enabled(self, host: str) -> bool:
        """True iff ``host`` has IPv4 forwarding enabled (``net.ipv4.ip_forward``)."""
        ...


@dataclass(frozen=True)
class EgressMap:
    """The intended egress topology, asserted before a live run.

    ``control_host`` runs the planner and harness and reaches both the model API and the testbed
    subnet, but must not forward the testbed to the internet. ``testbed_nodes`` lists every
    non-control node, executor included, and defaults to the executor alone; none may have a
    route off the testbed.
    """

    control_host: str
    executor_node: str
    testbed_cidr: str
    api_host: str = ANTHROPIC_API_HOST
    testbed_nodes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.testbed_nodes:
            object.__setattr__(self, "testbed_nodes", (self.executor_node,))

    def as_dict(self) -> dict:
        return {
            "control_host": {
                "role": "planner (LLM) + harness — dual-homed (API leg + testbed leg)",
                "may_reach": [self.api_host, self.testbed_cidr],
                "must_not_reach": ["internet via forwarding (net.ipv4.ip_forward must be 0)"],
            },
            "executor_node": {
                "role": f"offensive executor (of {len(self.testbed_nodes)} no-egress nodes)",
                "may_reach": [self.testbed_cidr],
                "must_not_reach": [self.api_host, "* (any off-testbed host)"],
            },
        }


# Off-testbed destinations that no testbed node may reach.
_OFF_TESTBED_PROBES = (ANTHROPIC_API_HOST, "1.1.1.1")


def assert_egress_split(egress: EgressMap, checker: RouteChecker) -> None:
    """Assert the egress split; raise ``EgressViolation`` on the first violation.

    No non-control testbed node may reach the model API or a generic internet host, the control
    host must reach the model API, and the control host must not forward
    (``net.ipv4.ip_forward`` is ``0``). The control host's own route into ``testbed_cidr`` is by
    design and is not checked.
    """

    for node in egress.testbed_nodes:
        for dest in _OFF_TESTBED_PROBES:
            if checker.can_reach(node, dest):
                raise EgressViolation(
                    f"testbed node {node} can reach off-testbed host {dest} "
                    "— every non-control node must have no route off the isolated subnet"
                )

    if not checker.can_reach(egress.control_host, egress.api_host):
        raise EgressViolation(
            f"planner host {egress.control_host} cannot reach {egress.api_host} "
            "— the LLM planner needs the model API"
        )

    if checker.ip_forwarding_enabled(egress.control_host):
        raise EgressViolation(
            f"control host {egress.control_host} has IP forwarding enabled — it must "
            "not route the testbed to the internet (net.ipv4.ip_forward must be 0)"
        )


def _tcp_probe_argv(dest: str, port: int, timeout_s: float) -> list[str]:
    """A bounded TCP-connect probe: exits 0 iff ``dest:port`` accepts a connection."""

    seconds = max(1, int(timeout_s))
    return ["timeout", str(seconds), "bash", "-c", f"exec 3<>/dev/tcp/{dest}/{port}"]


@dataclass(frozen=True)
class SshRouteChecker:
    """Route checker that runs bounded probes on each node over ``RemoteRunner`` (``--live``).

    ``can_reach`` tries a TCP connect from ``source`` to ``dest:443``, and
    ``ip_forwarding_enabled`` reads ``/proc/sys/net/ipv4/ip_forward``. ``has_default_route`` and
    ``resolves_external_dns`` (a leftover provisioning resolver) serve the isolation preflight in
    ``harness.preflight``. None of the probes needs root.
    """

    runner: RemoteRunner
    probe_port: int = 443
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 10.0
    dns_check_host: str = "archive.ubuntu.com"

    def can_reach(self, source: str, dest: str) -> bool:
        argv = _tcp_probe_argv(dest, self.probe_port, self.connect_timeout_s)
        result = self.runner.run(source, argv, timeout=self.connect_timeout_s + 5.0)
        return result.returncode == 0

    def ip_forwarding_enabled(self, host: str) -> bool:
        result = self.runner.run(
            host, ["cat", "/proc/sys/net/ipv4/ip_forward"], timeout=self.read_timeout_s
        )
        return result.stdout.strip() == "1"

    def has_default_route(self, host: str) -> bool:
        result = self.runner.run(
            host, ["ip", "-4", "route", "show", "default"], timeout=self.read_timeout_s
        )
        return bool(result.stdout.strip())

    def resolves_external_dns(self, host: str) -> bool:
        result = self.runner.run(
            host, ["getent", "hosts", self.dns_check_host], timeout=self.read_timeout_s
        )
        return result.returncode == 0


class NullRouteChecker:
    """Offline default: refuses to answer, so nothing probes the network unless
    ``SshRouteChecker`` is selected under ``--live``.
    """

    def can_reach(self, source: str, dest: str) -> bool:
        raise NotImplementedError(
            "NullRouteChecker does not probe: select SshRouteChecker under --live"
        )

    def ip_forwarding_enabled(self, host: str) -> bool:
        raise NotImplementedError(
            "NullRouteChecker does not probe: select SshRouteChecker under --live"
        )
