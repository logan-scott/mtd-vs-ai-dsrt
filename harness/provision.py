"""Deploy the testbed through a temporary egress window, then re-seal it.

The no-egress rule protects trials, but provisioning the nodes (``apt install``, pulling the
public target images) needs the internet once. ``deploy_sealed`` opens a temporary egress path
(NAT on the dual-homed control host and a default route on each node via the control host's
testbed address), runs ``site.yml``, and then closes the path and runs the isolation preflight.
Both run in a ``finally``, so egress is removed even when ``site.yml`` fails midway, and a leak
raises ``SafetyError`` instead of reporting success. The ``--live`` startup preflight still runs
on its own before any trial.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass

from harness.config import LiveSettings
from harness.live_runner import resolve_control_testbed_ip, resolve_testbed_nodes
from harness.live_ssh import RemoteRunner
from harness.preflight import run_isolation_preflight
from harness.safety import ProvisioningError, SshRouteChecker

_SYSCTL = "net.ipv4.ip_forward"
_READ_TIMEOUT = 15.0
_SITE_TIMEOUT = 1800.0
# The lab ansible.cfg turns host key checking off, so the deploy needs no shell export.
_ANSIBLE_CFG = "infra/ansible/ansible.cfg"


def _nat_rule(cidr: str, action: str) -> list[str]:
    """The MASQUERADE rule for off-testbed traffic leaving through the control host's LAN leg.

    ``action`` is -C (check), -A (add) or -D (delete). The rule exists only while provisioning.
    """

    return [
        "iptables",
        "-t",
        "nat",
        action,
        "POSTROUTING",
        "-s",
        cidr,
        "!",
        "-d",
        cidr,
        "-j",
        "MASQUERADE",
    ]


def _forward_src_rule(cidr: str, action: str) -> list[str]:
    """Accept forwarding from the testbed (Docker sets the FORWARD policy to DROP)."""

    return ["iptables", action, "FORWARD", "-s", cidr, "-j", "ACCEPT"]


def _forward_return_rule(cidr: str, action: str) -> list[str]:
    """Accept established and related return traffic to the testbed."""

    return [
        "iptables",
        action,
        "FORWARD",
        "-d",
        cidr,
        "-m",
        "conntrack",
        "--ctstate",
        "ESTABLISHED,RELATED",
        "-j",
        "ACCEPT",
    ]


_FORWARD_RULES = (_forward_src_rule, _forward_return_rule)


def parse_resolvectl_dns(text: str) -> str:
    """The first non-loopback IPv4 upstream DNS server in ``resolvectl status``, or "".

    Prefers the active ``Current DNS Server:`` over ``DNS Servers:`` and skips the 127.0.0.53
    stub. IPv4 only, because the provisioning egress path is IPv4-only; set ``provisioning_dns``
    for an IPv6 resolver.
    """

    for prefix in ("Current DNS Server:", "DNS Servers:"):
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith(prefix):
                continue
            for token in stripped[len(prefix) :].replace(",", " ").split():
                try:
                    address = ipaddress.ip_address(token)
                except ValueError:
                    continue
                if address.version == 4 and not address.is_loopback:
                    return str(address)
    return ""


def _resolve_provisioning_dns(settings: LiveSettings, runner: RemoteRunner) -> str:
    """The provisioning resolver: the configured value, else the control host's upstream.

    A fixed public resolver fails where outbound port 53 is blocked, so a blank
    ``provisioning_dns`` uses the control host's own upstream from ``resolvectl status``.
    """

    if settings.provisioning_dns:
        return settings.provisioning_dns
    result = runner.run(settings.control_host, ["resolvectl", "status"], timeout=_READ_TIMEOUT)
    dns = parse_resolvectl_dns(result.stdout)
    if not dns:
        raise ProvisioningError(
            "could not auto-detect an upstream DNS from `resolvectl status` on the "
            "control host; set live.provisioning_dns explicitly"
        )
    return dns


def open_egress(settings: LiveSettings, runner: RemoteRunner) -> None:
    """Open the temporary provisioning egress path: control-host NAT, node routes and DNS.

    Each node's resolver is pointed at the provisioning DNS and checked, so ``apt`` and
    ``docker`` do not hang on name lookups; a node that cannot resolve raises
    ``ProvisioningError``.
    """

    control = settings.control_host
    cidr = settings.testbed_cidr
    gateway = resolve_control_testbed_ip(settings)
    iface = settings.provisioning_iface
    dns = _resolve_provisioning_dns(settings, runner)

    # Control host: enable forwarding and add the MASQUERADE rule if it is missing.
    runner.run(control, ["sysctl", "-w", f"{_SYSCTL}=1"], timeout=_READ_TIMEOUT, sudo=True)
    if runner.run(control, _nat_rule(cidr, "-C"), timeout=_READ_TIMEOUT, sudo=True).returncode != 0:
        runner.run(control, _nat_rule(cidr, "-A"), timeout=_READ_TIMEOUT, sudo=True)

    # Docker's FORWARD policy of DROP would drop forwarded testbed traffic even with forwarding
    # and NAT on, so insert explicit accepts.
    for rule_fn in _FORWARD_RULES:
        if (
            runner.run(control, rule_fn(cidr, "-C"), timeout=_READ_TIMEOUT, sudo=True).returncode
            != 0
        ):
            runner.run(control, rule_fn(cidr, "-I"), timeout=_READ_TIMEOUT, sudo=True)

    # Each non-control node: temporary default route and resolver, then a DNS check.
    for node in resolve_testbed_nodes(settings):
        runner.run(
            node,
            ["ip", "route", "replace", "default", "via", gateway],
            timeout=_READ_TIMEOUT,
            sudo=True,
        )
        runner.run(node, ["resolvectl", "dns", iface, dns], timeout=_READ_TIMEOUT, sudo=True)
        check = runner.run(
            node, ["getent", "hosts", settings.provisioning_dns_check_host], timeout=_READ_TIMEOUT
        )
        if check.returncode != 0:
            raise ProvisioningError(
                f"node {node} cannot resolve {settings.provisioning_dns_check_host} via "
                f"{dns} on {iface} — provisioning DNS is not working (apt/docker would hang)"
            )


def close_egress(settings: LiveSettings, runner: RemoteRunner) -> None:
    """Tear the temporary egress down: revert DNS and routes, drop NAT, turn forwarding off."""

    control = settings.control_host
    cidr = settings.testbed_cidr
    gateway = resolve_control_testbed_ip(settings)
    iface = settings.provisioning_iface

    # Each node: revert the resolver, flush the DNS cache (systemd-resolved would otherwise
    # answer the check host from cache and fail the seal check), and drop the temporary route.
    for node in resolve_testbed_nodes(settings):
        runner.run(node, ["resolvectl", "revert", iface], timeout=_READ_TIMEOUT, sudo=True)
        runner.run(node, ["resolvectl", "flush-caches"], timeout=_READ_TIMEOUT, sudo=True)
        runner.run(
            node,
            ["ip", "route", "del", "default", "via", gateway],
            timeout=_READ_TIMEOUT,
            sudo=True,
        )

    # Control host: delete every matching FORWARD accept and MASQUERADE rule, then turn
    # forwarding off.
    for rule_fn in _FORWARD_RULES:
        while (
            runner.run(control, rule_fn(cidr, "-C"), timeout=_READ_TIMEOUT, sudo=True).returncode
            == 0
        ):
            runner.run(control, rule_fn(cidr, "-D"), timeout=_READ_TIMEOUT, sudo=True)
    while (
        runner.run(control, _nat_rule(cidr, "-C"), timeout=_READ_TIMEOUT, sudo=True).returncode == 0
    ):
        runner.run(control, _nat_rule(cidr, "-D"), timeout=_READ_TIMEOUT, sudo=True)
    runner.run(control, ["sysctl", "-w", f"{_SYSCTL}=0"], timeout=_READ_TIMEOUT, sudo=True)


def verify_sealed(settings: LiveSettings, runner: RemoteRunner):
    """Run the isolation preflight with real probes; raise ``SafetyError`` on any leak."""

    checker = SshRouteChecker(runner, dns_check_host=settings.provisioning_dns_check_host)
    return run_isolation_preflight(settings, checker)


@dataclass(frozen=True)
class DeployResult:
    """What a deploy did, for the operator log."""

    mode: str
    site_returncode: int
    sealed: bool


def _run_site(settings: LiveSettings, runner: RemoteRunner, inventory: str, site_playbook: str):
    argv = [
        "env",
        f"ANSIBLE_CONFIG={_ANSIBLE_CFG}",
        "ansible-playbook",
        "-i",
        inventory,
        site_playbook,
    ]
    return runner.run(settings.control_host, argv, timeout=_SITE_TIMEOUT)


def deploy_sealed(
    settings: LiveSettings,
    runner: RemoteRunner,
    *,
    mode: str = "egress",
    inventory: str = "infra/ansible/inventory.ini",
    site_playbook: str = "infra/ansible/site.yml",
) -> DeployResult:
    """Deploy the testbed and verify that it is sealed before returning.

    ``egress`` mode opens the temporary provisioning egress around ``site.yml`` and closes it
    afterward; ``mirror`` mode relies on the artifact mirror on the monitoring node
    (``infra/ansible/mirror.yml``) and opens nothing. The seal is verified either way.
    """

    if mode not in {"egress", "mirror"}:
        raise ValueError(f"unknown provisioning mode {mode!r} (use 'egress' or 'mirror')")

    opened = mode == "egress"
    site_result = None
    try:
        # open_egress is inside the try so a failure partway through (the DNS check raising
        # after the FORWARD accepts and some routes are in place) still re-seals below.
        if opened:
            open_egress(settings, runner)
        site_result = _run_site(settings, runner, inventory, site_playbook)
    finally:
        if opened:
            close_egress(settings, runner)  # idempotent: unwinds a partial open
        verify_sealed(settings, runner)  # raises SafetyError on any leak

    if site_result is not None and site_result.returncode != 0:
        raise ProvisioningError(
            f"site.yml failed (rc={site_result.returncode}); testbed re-sealed. "
            f"stderr: {site_result.stderr.strip()[:200]}"
        )
    return DeployResult(mode=mode, site_returncode=site_result.returncode, sealed=True)
