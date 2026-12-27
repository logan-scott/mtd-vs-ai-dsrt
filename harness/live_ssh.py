"""The one remote-execution seam for live mode.

The scan and exploit courier, the Ansible provisioner and the route checker run their commands on
testbed nodes through the ``RemoteRunner`` protocol. Only ``SubprocessRemoteRunner`` performs real
I/O, so tests can inject an in-memory runner. A runner only runs an ``argv`` on a host and returns
its ``CommandResult``; all parsing and decisions live in the callers.
"""

from __future__ import annotations

import shlex
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class CommandResult:
    """The outcome of running one command on a node."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


@runtime_checkable
class RemoteRunner(Protocol):
    """Runs ``argv`` on ``host`` and returns its result.

    ``host`` is a testbed node or the control host. The real runner reaches other hosts over SSH
    and runs commands for its ``local_host`` locally (the control host's ``ip_forward`` check and
    Ansible). ``sudo=True`` runs the command through passwordless ``sudo -n``, which the
    provisioning commands (``sysctl``, ``iptables``, ``ip route``, ``resolvectl``) need and the
    read-only preflight probes do not.
    """

    def run(
        self, host: str, argv: list[str], *, timeout: float, sudo: bool = False
    ) -> CommandResult: ...


@dataclass(frozen=True)
class SubprocessRemoteRunner:
    """Real runner: local execution for ``local_host``, SSH for every other host.

    Constructed only under ``--live``. SSH runs in batch mode (no prompts), and the remote
    ``argv`` is quoted with :func:`shlex.join` into one remote-command string so arguments with
    spaces survive the round trip.
    """

    ssh_user: str = "labadmin"
    local_host: str | None = None
    ssh_port: int = 22
    # Per-host admin SSH ports (host -> port): the targets node's sshd listens on :2222 so the
    # SSH decoy can own :22.
    host_ports: Mapping[str, int] = field(default_factory=dict)
    ssh_opts: tuple[str, ...] = (
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=10",
    )

    _LOCAL_ALIASES = frozenset({"localhost", "127.0.0.1", "::1"})

    def _is_local(self, host: str | None) -> bool:
        return host is None or host == self.local_host or host in self._LOCAL_ALIASES

    def _port_for(self, host: str) -> int:
        return self.host_ports.get(host, self.ssh_port)

    def _argv_for(self, host: str, argv: list[str], *, sudo: bool = False) -> list[str]:
        argv = ["sudo", "-n", *argv] if sudo else list(argv)
        if self._is_local(host):
            return argv
        remote = shlex.join(argv)
        return [
            "ssh",
            "-p",
            str(self._port_for(host)),
            *self.ssh_opts,
            f"{self.ssh_user}@{host}",
            "--",
            remote,
        ]

    def run(
        self, host: str, argv: list[str], *, timeout: float, sudo: bool = False
    ) -> CommandResult:
        cmd = self._argv_for(host, argv, sudo=sudo)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout or ""
            err = exc.stderr or ""
            out = out.decode() if isinstance(out, bytes) else out
            err = err.decode() if isinstance(err, bytes) else err
            return CommandResult(returncode=124, stdout=out, stderr=f"{err}\n[timeout]".strip())
        return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


@dataclass
class RecordingRunner:
    """In-memory ``RemoteRunner`` for tests: canned replies and a call log.

    ``responder(host, argv)`` returns the ``CommandResult`` for each call, and ``calls`` records
    every invocation (with ``sudo -n`` prepended under ``sudo=True``) so tests can assert what
    would have run.
    """

    responder: object  # Callable[[str, list[str]], CommandResult]
    calls: list[tuple[str, list[str]]] = field(default_factory=list)

    def run(
        self, host: str, argv: list[str], *, timeout: float, sudo: bool = False
    ) -> CommandResult:
        self.calls.append((host, (["sudo", "-n", *argv] if sudo else list(argv))))
        result = self.responder(host, argv)  # type: ignore[operator]
        if result is None:  # pragma: no cover - test misuse guard
            raise AssertionError(f"RecordingRunner has no canned reply for {host!r}: {argv!r}")
        return result
