"""Record the versions of the standard tools the live primitives drive.

Each trial records its tooling in the ``tooling_versions`` control variable
(``measurement.models``). Offline the field is a fixed placeholder; a live run asks the executor
node once, at wiring time, for the versions of:

  - ``nmap``, the subnet scan;
  - ``curl``, the couriers for the training apps (DVWA, Juice Shop, WebGoat) and the Struts reach
    probe;
  - ``metasploit`` (``msfconsole``), the maintained modules for the two CVE targets (vsftpd 2.3.4
    backdoor, Struts S2-045); and
  - ``msfd``, the resident Metasploit daemon those two primitives run their modules in.

:func:`capture_tooling_versions` is best-effort: a missing or slow tool records
``<name>=unknown`` instead of failing the run. :func:`require_msfd` is the one hard check: a live
run refuses to start (``ToolingError``) unless msfd answers on the executor node and loads both
modules, because otherwise every Struts and vsftpd delivery would end its sequence as an
infrastructure fault.
"""

from __future__ import annotations

import re

from harness.live_ssh import RemoteRunner

#: Where the resident Metasploit daemon listens on the executor node (loopback only). The
#: primitives' ``MSFD_HOST`` / ``MSFD_PORT`` defaults and
#: ``infra/ansible/roles/attacker/files/msfd.service`` use the same address.
MSFD_HOST = "127.0.0.1"
MSFD_PORT = 55554

#: Ask msfd's console for its version over the same bash TCP route the primitives use.
MSFD_VERSION_ARGV: list[str] = [
    "bash",
    "-c",
    f"exec 3<>/dev/tcp/{MSFD_HOST}/{MSFD_PORT} && printf 'version\\nexit -y\\n' >&3 "
    "&& timeout 30 cat <&3",
]
_MSFD_VERSION_RE = r"Framework:\s*([0-9][0-9A-Za-z.\-]*)"

#: The two maintained modules the Metasploit primitives run in msfd.
MSFD_MODULES: tuple[str, ...] = (
    "exploit/multi/http/struts2_content_type_ognl",
    "exploit/unix/ftp/vsftpd_234_backdoor",
)

#: The readiness check a live run makes before it starts: load both modules into msfd (so the
#: first delivery after a start is not slowed by loading one), then ask for the version.
MSFD_READY_ARGV: list[str] = [
    "bash",
    "-c",
    f"exec 3<>/dev/tcp/{MSFD_HOST}/{MSFD_PORT} && printf '"
    + "".join(f"use {m}\\n" for m in MSFD_MODULES)
    + "version\\nexit -y\\n' >&3 && timeout 120 cat <&3",
]
_MSFD_LOAD_FAILED_RE = r"Failed to load module|No results from search|Invalid module"


class ToolingError(RuntimeError):
    """A primitive's standard tooling is not ready on the executor node (aborts a live run)."""


# tool label -> (argv to run on the node, regex whose first group is the version)
_TOOL_PROBES: tuple[tuple[str, list[str], str], ...] = (
    ("nmap", ["nmap", "--version"], r"Nmap version\s+([0-9][0-9A-Za-z.]*)"),
    ("curl", ["curl", "--version"], r"curl\s+([0-9][0-9A-Za-z.]*)"),
    (
        "metasploit",
        ["msfconsole", "--version"],
        r"(?:Framework Version:|metasploit\s+v)\s*([0-9][0-9A-Za-z.\-]*)",
    ),
    ("msfd", MSFD_VERSION_ARGV, _MSFD_VERSION_RE),
)


def parse_tool_version(pattern: str, output: str) -> str:
    """Return the first captured version in ``output`` for ``pattern``, else ``unknown``."""

    match = re.search(pattern, output)
    return match.group(1) if match else "unknown"


def capture_tooling_versions(
    runner: RemoteRunner,
    node: str,
    *,
    roster_version: str = "",
    timeout: float = 30.0,
) -> str:
    """Query ``node`` for the versions of the standard tools the live primitives drive.

    Returns a deterministic ``name=version;...`` string for ``tooling_versions``. A probe that
    fails or times out records ``<name>=unknown``. ``roster_version`` (the
    ``vuln_profile_version``) is appended when given, tying the tooling to the pinned targets.
    """

    parts: list[str] = []
    for name, argv, pattern in _TOOL_PROBES:
        try:
            result = runner.run(node, argv, timeout=timeout)
            output = f"{result.stdout or ''}\n{result.stderr or ''}"
            parts.append(f"{name}={parse_tool_version(pattern, output)}")
        except Exception:  # noqa: BLE001 - version capture must never break a run
            parts.append(f"{name}=unknown")
    if roster_version:
        parts.append(f"vuln_profile={roster_version}")
    return ";".join(parts)


def require_msfd(runner: RemoteRunner, node: str, *, timeout: float = 150.0) -> str:
    """Return the framework version msfd on ``node`` reports, after loading both modules.

    Raises ``ToolingError`` if msfd does not answer or cannot load a module. The Struts and
    vsftpd primitives print no verdict without msfd, so the run would lose every sequence that
    delivers to either target. The live wiring calls it after the isolation preflight, before any
    trial.
    """

    try:
        result = runner.run(node, MSFD_READY_ARGV, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - any failure to ask is a failure to start
        raise ToolingError(f"could not ask msfd on {node} for its version: {exc}") from exc
    output = f"{result.stdout or ''}\n{result.stderr or ''}"
    version = parse_tool_version(_MSFD_VERSION_RE, output)
    if version == "unknown":
        raise ToolingError(
            f"msfd does not answer on {node} ({MSFD_HOST}:{MSFD_PORT}, rc={result.returncode}): "
            "start it with `sudo systemctl start msfd` and wait for the port "
            "(docs/rerun_runbook.md §7q)"
        )
    if re.search(_MSFD_LOAD_FAILED_RE, output):
        raise ToolingError(
            f"msfd on {node} answers but could not load one of {', '.join(MSFD_MODULES)}"
        )
    return version
