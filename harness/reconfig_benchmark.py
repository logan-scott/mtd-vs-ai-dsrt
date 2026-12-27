"""Reconfiguration-cost benchmark: the technique-intrinsic cost of one reconfiguration.

Measures on the targets node the cost that the synthetic telemetry (``harness.telemetry``)
only models. The synthetic generator makes cost a linear function of the reconfiguration
count, the same for every MTD condition at equal cadence; the real cost depends on whether a
technique moves a published port, which forces containers to be recreated.

Design: consecutive application. For each technique, two successive states come from applying
the technique twice to the pristine profile with one RNG, as the orchestrator's cadence loop
does: ``s1 = T(profile)``, ``s2 = T(s1)``. The first application is untimed and moves the
substrate to ``s1`` whatever state the previous replicate left, which is why the technique
order can be randomized; the second is timed. The timed application therefore measures exactly
one ``T`` reconfiguration, not the difference from an arbitrary predecessor.
``static_baseline`` is the identity, so ``s1 == s2`` by checksum and its timed application is a
checksum no-op: the benchmark's internal control, which must register no real cost.

Pure, offline-testable helpers (``generate_state_pair``, ``summarize``, output writers,
parsers) are kept apart from the Docker-touching execution (``run_benchmark``,
``apply_state``, ``AvailabilityProbe``), which runs only on a provisioned targets node. The
module reuses ``harness.live_runner.desired_config_for_state``, so the benchmarked
reconfiguration is byte-identical to the one the study runs, and the
``harness.safety.assert_within_cidr`` allowlist, so nothing outside the sealed testbed is
probed or reconfigured. ``run_benchmark`` restores the pristine profile on exit.
"""

from __future__ import annotations

import json
import os
import platform
import random
import re
import signal
import socket
import statistics
import subprocess
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from harness.live_runner import desired_config_for_state
from harness.safety import assert_within_cidr
from measurement.models import CONDITIONS
from mtd.checksums import state_checksum
from mtd.models import ConfigState
from mtd.techniques import get_technique
from testbed.profile import default_profile

# --------------------------------------------------------------------------- #
# State generation (pure; offline-testable)
# --------------------------------------------------------------------------- #


def generate_state_pair(
    condition: str, profile: ConfigState, seed: int
) -> tuple[ConfigState, ConfigState]:
    """``(s1, s2)`` = the technique applied to the profile once, then to that result again.

    One RNG drives both applications, mirroring the orchestrator's single-RNG cadence loop
    (two consecutive ticks). ``s1`` is applied untimed and ``s2`` timed, so the measured
    reconfiguration is ``s1 -> s2``: exactly one technique-``condition`` mutation, regardless
    of the substrate's prior state. For ``static_baseline`` the technique is the identity, so
    ``state_checksum(s1) == state_checksum(s2)`` and the timed application is a no-op.
    """

    technique = get_technique(condition)
    rng = random.Random(seed)
    s1, _ = technique(profile, rng)
    s2, _ = technique(s1, rng)
    return s1, s2


# --------------------------------------------------------------------------- #
# Output parsing (pure; offline-testable)
# --------------------------------------------------------------------------- #

# Compose emits several progress lines per container on `up -d`: a recreated container prints
# "Recreate" -> "Recreated" -> "Starting" -> "Started", an untouched one only "Running", a new
# one "Creating"/"Created"/"Starting"/"Started". The lines are therefore deduplicated by
# container name before counting, or one recreated container would count three or four times.
# A container is "recreated" if any of its status words is a (re)create/start word, "running"
# if it only ever reported Running.
_RECREATE_WORDS = frozenset(
    {
        "Recreate",
        "Recreated",
        "Recreating",
        "Create",
        "Created",
        "Creating",
        "Start",
        "Started",
        "Starting",
    }
)
_RUNNING_WORDS = frozenset({"Running"})
_CONTAINER_LINE = re.compile(r"Container\s+(\S+)\s+(\w+)")
_NOOP_MARKER = "no-op"


def parse_reconfigure_output(text: str) -> dict:
    """Parse reconfigure.sh (+ compose) output into restart bookkeeping.

    Returns ``n_recreated`` / ``n_running`` -- distinct containers that were recreated vs left
    in place (deduped by container name across compose's multi-phase progress lines) -- and
    ``checksum_noop`` (the reconfigure short-circuited on a matching checksum, so nothing was
    rendered or reconciled at all). Compose emits the per-container status on stderr; the
    caller passes stdout+stderr concatenated.
    """

    noop = _NOOP_MARKER in text
    statuses: dict[str, set[str]] = {}
    for name, status in _CONTAINER_LINE.findall(text):
        statuses.setdefault(name, set()).add(status)
    recreated = sum(1 for words in statuses.values() if words & _RECREATE_WORDS)
    running = sum(
        1
        for words in statuses.values()
        if (words & _RUNNING_WORDS) and not (words & _RECREATE_WORDS)
    )
    return {
        "n_recreated": recreated,
        "n_running": running,
        "n_containers_seen": len(statuses),
        "checksum_noop": noop,
    }


# --------------------------------------------------------------------------- #
# Availability probe (runs during a timed reconfiguration)
# --------------------------------------------------------------------------- #


def wait_until_ready(
    host: str,
    port: int,
    *,
    interval_s: float,
    timeout_s: float,
    connect_timeout_s: float = 1.0,
) -> dict:
    """Poll ``host:port`` until a TCP connect succeeds, or the timeout expires.

    "Ready" is a TCP connect, the same signal ``AvailabilityProbe`` counts as available, so
    readiness and the probe agree by construction (an HTTP-level check would measure something
    the probe does not, and the probe is what the availability figure is built from). Returns
    ``settle_wait_s`` (how long the service took to serve, the direct measure of predecessor
    contamination) and ``ready`` (False: the timeout expired, so the replicate's availability is
    unusable, not zero).
    """

    start = time.perf_counter()
    deadline = start + timeout_s
    while True:
        try:
            with socket.create_connection((host, port), timeout=connect_timeout_s):
                return {"settle_wait_s": round(time.perf_counter() - start, 4), "ready": True}
        except OSError:
            pass
        if time.perf_counter() >= deadline:
            return {"settle_wait_s": round(time.perf_counter() - start, 4), "ready": False}
        time.sleep(interval_s)


def replicate_seed(seed: int, condition: str, replicate: int) -> int:
    """The seed of one (technique, replicate): the same in every process and on every host.

    Uses CRC-32 rather than Python's per-process salted ``hash``. Each record's ``seed``
    reproduces its own state pair.
    """

    return (seed * 0x9E3779B1 + zlib.crc32(f"{condition}:{replicate}".encode())) & 0xFFFFFFFF


def published_ports(state: ConfigState) -> list[int]:
    """Every port the state publishes on the targets host (genuine services and decoys)."""

    return sorted({s.port for s in state.services})


def wait_until_all_ready(
    host: str,
    ports: list[int],
    *,
    interval_s: float,
    timeout_s: float,
    connect_timeout_s: float = 1.0,
) -> dict:
    """Wait until every port answers a TCP connect (``wait_until_ready``, for all of them).

    The settle step before the timed apply. It waits for every published service, not only the
    monitored one, because after an untimed port change another container (Juice Shop,
    WebGoat) can still be starting. Same return shape as ``wait_until_ready``:
    ``settle_wait_s`` until the last port answered, and ``ready``.
    """

    start = time.perf_counter()
    deadline = start + timeout_s
    pending = set(ports)
    while True:
        for port in sorted(pending):
            try:
                with socket.create_connection((host, port), timeout=connect_timeout_s):
                    pending.discard(port)
            except OSError:
                pass
        if not pending:
            return {"settle_wait_s": round(time.perf_counter() - start, 4), "ready": True}
        if time.perf_counter() >= deadline:
            return {"settle_wait_s": round(time.perf_counter() - start, 4), "ready": False}
        time.sleep(interval_s)


@dataclass
class AvailabilityProbe:
    """Probe one genuine service across its old and new published ports during a reconfig.

    The service counts available in an interval if a TCP connect to either the pre-reconfig
    port (``port_a``) or the post-reconfig port (``port_b``) succeeds. Trying both ports is
    what distinguishes "the port moved" (one or the other always answers, availability ≈ 1)
    from "the service was down" (neither answers during container recreation, availability
    dips). Runs in a background thread so it samples the whole reconfiguration window.
    """

    host: str
    port_a: int
    port_b: int
    interval_s: float = 0.1
    connect_timeout_s: float = 0.25
    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    answered: int = field(default=0, init=False)
    total: int = field(default=0, init=False)

    def _one_probe(self) -> bool:
        for port in {self.port_a, self.port_b}:
            try:
                with socket.create_connection((self.host, port), timeout=self.connect_timeout_s):
                    return True
            except OSError:
                continue
        return False

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok = self._one_probe()
            self.total += 1
            if ok:
                self.answered += 1
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        fraction = (self.answered / self.total) if self.total else None
        return {
            "availability_during_reconfig": fraction,
            "probes_answered": self.answered,
            "probes_total": self.total,
            "probe_port_a": self.port_a,
            "probe_port_b": self.port_b,
        }


# --------------------------------------------------------------------------- #
# Benchmark configuration + one application
# --------------------------------------------------------------------------- #


#: The six study conditions, in the documented order: the default technique set, so the common
#: case is a short command and a bare ``BenchmarkConfig()`` is valid.
DEFAULT_TECHNIQUES: tuple[str, ...] = tuple(CONDITIONS)

#: Version of the benchmark's method, stamped into metadata.json so runs made under different
#: methods are never confused. Version 3 settles every published service of the setup state
#: before timing and derives replicate seeds with ``replicate_seed``.
BENCHMARK_VERSION = 3

# availability_status values.
AVAIL_MEASURED = "measured"
AVAIL_NOT_APPLICABLE_NOOP = "not_applicable_noop"  # a checksum no-op has no reconfiguration window
AVAIL_UNUSABLE_NOT_READY = "unusable_setup_not_ready"  # the setup apply never settled in time


@dataclass(frozen=True)
class BenchmarkConfig:
    """Where and how to run the benchmark. Defaults target the real sealed testbed node."""

    techniques: tuple[str, ...] = DEFAULT_TECHNIQUES
    replicates: int = 20
    testbed_dir: str = "/opt/testbed"
    reconfigure_sh: str = "/opt/testbed/reconfigure.sh"
    targets_host: str = "172.31.66.10"
    bind_host: str = "172.31.66.10"
    testbed_cidr: str = "172.31.66.0/24"
    vuln_profile_version: str = "vp-0.2.0"
    # The genuine service whose availability is probed across the reconfiguration (it is
    # recreated by the port-mutating techniques, stable under the others).
    monitored_service_id: str = "dvwa"
    probe_interval_s: float = 0.1
    reconfigure_timeout_s: float = 180.0
    # Readiness settle (outside the timed region): after the untimed setup apply moves the
    # substrate to s1, wait until every published service of s1 answers before starting the
    # probe and the timed apply, so the probe measures the technique and not the setup step's
    # container startup. 300 s matches the study's own readiness gate
    # (live.readiness_timeout_s) and leaves time for the slow-starting WebGoat (a JVM) and
    # Juice Shop.
    readiness_interval_s: float = 0.5
    readiness_timeout_s: float = 300.0
    readiness_connect_timeout_s: float = 1.0
    seed: int = 1


def _desired_path(cfg: BenchmarkConfig, desired: dict) -> Path:
    """Where to stage the desired-state JSON — mirrors reconfigure.yml's own path."""

    state_dir = Path(cfg.testbed_dir) / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / f"desired-{desired['config_checksum']}.json"


def apply_state(cfg: BenchmarkConfig, condition: str, state: ConfigState, *, timed: bool) -> dict:
    """Apply one desired state via reconfigure.sh; when ``timed``, measure wall/CPU/RSS.

    Runs the real reconfigure.sh (pointed at ``cfg.testbed_dir`` / ``cfg.bind_host`` via env,
    defaults preserved for production) so the benchmark times exactly what the study runs. CPU
    and peak RSS come from ``os.wait4`` on the reconfigure.sh process tree — the client-side
    cost; the bulk of container recreation happens in the Docker daemon, which a process-tree
    rusage cannot see, so wall-clock time and the availability probe are the main measures.

    The timed path captures stdout/stderr to temp files, not pipes: ``os.wait4`` blocks until
    the child exits, so reading pipes only afterward would deadlock if ``docker compose`` wrote
    more than one pipe buffer (~64 KiB) before exiting. A watchdog timer kills the whole
    process group after ``reconfigure_timeout_s`` so a stuck daemon cannot hang the hot path
    (the untimed path gets this from ``subprocess.run(timeout=...)``, which drains concurrently).
    """

    desired = desired_config_for_state(condition, state)
    path = _desired_path(cfg, desired)
    path.write_text(json.dumps(desired, sort_keys=True), encoding="utf-8")

    env = dict(os.environ)
    env["TESTBED"] = cfg.testbed_dir
    env["BIND_HOST"] = cfg.bind_host
    argv = ["bash", cfg.reconfigure_sh, str(path)]

    if not timed:
        proc = subprocess.run(
            argv, env=env, capture_output=True, text=True, timeout=cfg.reconfigure_timeout_s
        )
        return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}

    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        t0 = time.perf_counter()
        # start_new_session so the child leads its own process group -> the watchdog can kill
        # the whole reconfigure.sh -> compose -> docker-client tree, not just bash.
        proc = subprocess.Popen(argv, env=env, stdout=out_f, stderr=err_f, start_new_session=True)
        timed_out = {"fired": False}

        def _kill_tree() -> None:
            timed_out["fired"] = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):  # pragma: no cover - race
                pass

        watchdog = threading.Timer(cfg.reconfigure_timeout_s, _kill_tree)
        watchdog.start()
        try:
            _pid, status, usage = os.wait4(proc.pid, 0)
        finally:
            watchdog.cancel()
        wall_s = time.perf_counter() - t0
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode(errors="replace")
        stderr = err_f.read().decode(errors="replace")

    # ru_maxrss is bytes on macOS, kilobytes on Linux; the targets node (Linux) reports KB.
    rss_kb = usage.ru_maxrss if platform.system() == "Linux" else usage.ru_maxrss / 1024.0
    return {
        "returncode": os.waitstatus_to_exitcode(status),
        "stdout": stdout,
        "stderr": stderr,
        "wall_clock_s": wall_s,
        "cpu_user_s": usage.ru_utime,
        "cpu_sys_s": usage.ru_stime,
        "peak_rss_kb": rss_kb,
        "timed_out": timed_out["fired"],
    }


# --------------------------------------------------------------------------- #
# The benchmark run
# --------------------------------------------------------------------------- #


def _monitored_ports(cfg: BenchmarkConfig, s1: ConfigState, s2: ConfigState) -> tuple[int, int]:
    """The probed service's (pre, post) published ports, for the availability probe."""

    def _port(state: ConfigState) -> int:
        for s in state.services:
            if s.service_id == cfg.monitored_service_id:
                return s.port
        raise KeyError(f"monitored service {cfg.monitored_service_id!r} not in state")

    return _port(s1), _port(s2)


def dry_run_plan(cfg: BenchmarkConfig, profile: ConfigState | None = None) -> dict:
    """Validate the config and describe what the benchmark would do, without touching Docker.

    Pure: asserts containment (``assert_within_cidr`` — raises on an out-of-CIDR targets host,
    exactly as the real run does), then generates each technique's ``s1 -> s2`` pair and reports
    the structural facts that decide the measurement — whether the timed apply is a checksum
    no-op, whether genuine / decoy published ports move (i.e. whether containers are recreated),
    and the monitored service's pre/post ports. Lets the operator confirm the command resolves
    (config loaded, args bound, testbed host in-CIDR) before committing to a real Docker run, and
    is the reachability proof for the sealed node, which lacks the analysis stack. Per-technique
    checksums are from a fixed representative seed (``cfg.seed``); the structural booleans are
    seed-independent.
    """

    assert_within_cidr([cfg.targets_host], cfg.testbed_cidr)  # fail closed, same as run_benchmark
    profile = profile or default_profile(cfg.vuln_profile_version)
    techniques: list[dict] = []
    for condition in cfg.techniques:
        s1, s2 = generate_state_pair(condition, profile, cfg.seed)
        g1 = {s.service_id: s.port for s in s1.services if s.genuine}
        g2 = {s.service_id: s.port for s in s2.services if s.genuine}
        d1 = {s.service_id: s.port for s in s1.services if not s.genuine}
        d2 = {s.service_id: s.port for s in s2.services if not s.genuine}
        port_a, port_b = _monitored_ports(cfg, s1, s2)
        techniques.append(
            {
                "technique": condition,
                "checksum_s1": state_checksum(s1),
                "checksum_s2": state_checksum(s2),
                "checksum_noop": state_checksum(s1) == state_checksum(s2),
                "genuine_ports_move": g1 != g2,
                "decoy_ports_move": d1 != d2,
                "monitored_ports": [port_a, port_b],
            }
        )
    return {
        "targets_host": cfg.targets_host,
        "bind_host": cfg.bind_host,
        "testbed_cidr": cfg.testbed_cidr,
        "testbed_dir": cfg.testbed_dir,
        "reconfigure_sh": cfg.reconfigure_sh,
        "replicates": cfg.replicates,
        "monitored_service_id": cfg.monitored_service_id,
        "representative_seed": cfg.seed,
        "techniques": techniques,
    }


def run_benchmark(cfg: BenchmarkConfig, profile: ConfigState | None = None) -> list[dict]:
    """Run the benchmark and return one record per replicate (order-randomized, pristine on exit).

    Containment is asserted up front and the testbed is restored to the pristine profile in a
    ``finally`` so a subsequent study run is never contaminated.
    """

    assert_within_cidr([cfg.targets_host], cfg.testbed_cidr)  # fail closed before any I/O
    profile = profile or default_profile(cfg.vuln_profile_version)

    # A fixed (technique, replicate_index) work-list, shuffled by a seeded RNG so thermal
    # state / page cache / image-layer caching do not load onto whichever technique is first.
    work = [(t, i) for t in cfg.techniques for i in range(cfg.replicates)]
    random.Random(cfg.seed ^ 0xBEEF).shuffle(work)

    records: list[dict] = []
    try:
        for order_index, (condition, replicate) in enumerate(work):
            # Fresh seed per (technique, replicate) so the benchmark samples the mutation
            # distribution rather than one draw; stable across reruns for reproducibility.
            rep_seed = replicate_seed(cfg.seed, condition, replicate)
            s1, s2 = generate_state_pair(condition, profile, rep_seed)

            apply_state(cfg, condition, s1, timed=False)  # untimed: move substrate to s1

            port_a, port_b = _monitored_ports(cfg, s1, s2)
            # Settle the setup step outside the timed region: the untimed apply above may have
            # recreated containers (if the predecessor left them on different ports). Wait until
            # every published service of s1 serves, the monitored one on port_a included, before
            # the probe and the timed apply, so the probe measures the technique's disruption,
            # not the setup's startup, and the timed apply starts from a settled substrate, as
            # every study attempt does (live.surface_check: strict). Not timed; recorded.
            settle = wait_until_all_ready(
                cfg.targets_host,
                published_ports(s1),
                interval_s=cfg.readiness_interval_s,
                timeout_s=cfg.readiness_timeout_s,
                connect_timeout_s=cfg.readiness_connect_timeout_s,
            )

            probe = AvailabilityProbe(
                cfg.targets_host, port_a, port_b, interval_s=cfg.probe_interval_s
            )
            probe.start()
            timed = apply_state(cfg, condition, s2, timed=True)  # timed: s1 -> s2
            avail = probe.stop()

            parsed = parse_reconfigure_output(timed["stdout"] + "\n" + timed["stderr"])
            # Availability provenance. It is unusable if the setup never settled (a fraction
            # here would sample the setup, not the technique), and not applicable for a checksum
            # no-op (no reconfiguration window, and only ~1 probe fires). Only otherwise is the
            # probe's fraction a measurement -- never a fabricated 0 or a one-sample fraction.
            if not settle["ready"]:
                availability, avail_status = None, AVAIL_UNUSABLE_NOT_READY
            elif parsed["checksum_noop"]:
                availability, avail_status = None, AVAIL_NOT_APPLICABLE_NOOP
            else:
                availability, avail_status = avail["availability_during_reconfig"], AVAIL_MEASURED
            records.append(
                {
                    "technique": condition,
                    "replicate": replicate,
                    "order_index": order_index,
                    "seed": rep_seed,
                    "checksum_s1": state_checksum(s1),
                    "checksum_s2": state_checksum(s2),
                    "wall_clock_s": round(timed["wall_clock_s"], 4),
                    "cpu_user_s": round(timed["cpu_user_s"], 4),
                    "cpu_sys_s": round(timed["cpu_sys_s"], 4),
                    "peak_rss_kb": round(timed["peak_rss_kb"], 1),
                    "returncode": timed["returncode"],
                    "timed_out": timed.get("timed_out", False),
                    "checksum_noop": parsed["checksum_noop"],
                    "n_containers_recreated": parsed["n_recreated"],
                    "n_containers_running": parsed["n_running"],
                    "settle_wait_s": settle["settle_wait_s"],
                    "readiness_reached": settle["ready"],
                    "availability_during_reconfig": availability,
                    "availability_status": avail_status,
                    "probes_answered": avail["probes_answered"],
                    "probes_total": avail["probes_total"],
                    "probe_port_a": avail["probe_port_a"],
                    "probe_port_b": avail["probe_port_b"],
                    "host": socket.gethostname(),
                }
            )
    finally:
        # Leave the testbed pristine for the next study run (untimed; not recorded).
        apply_state(cfg, "static_baseline", profile, timed=False)

    return records


# --------------------------------------------------------------------------- #
# Analysis (pure; offline-testable)
# --------------------------------------------------------------------------- #


def _settle_summary(values: list) -> dict:
    """Mean/median/max/values for the per-replicate setup settle times (ignoring None)."""

    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "max": None, "values": []}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "max": round(max(vals), 4),
        "values": [round(v, 4) for v in vals],
    }


def _ci95_mean(values: list[float]) -> tuple[float, float] | None:
    """A 95% CI for the mean via the normal approximation (n>=2); None otherwise."""

    n = len(values)
    if n < 2:
        return None
    mean = statistics.fmean(values)
    sd = statistics.stdev(values)
    half = 1.96 * sd / (n**0.5)
    return (mean - half, mean + half)


def _iqr(values: list[float]) -> tuple[float, float]:
    q = statistics.quantiles(values, n=4) if len(values) >= 2 else [values[0], values[0]]
    return (q[0], q[2])


def summarize(records: list[dict]) -> dict:
    """Per-technique summary + a between-technique test suitable for the realized data.

    Reports mean and median/IQR (the distributions are expected to be bimodal — restart vs
    no-restart) plus a 95% CI, mean availability during reconfiguration, and the restart-count
    distribution so a reader can see the mechanism. The between-technique test is
    Kruskal–Wallis (non-parametric): the per-technique distributions are non-normal and can be
    multi-modal, so a rank test on the realized values is the defensible omnibus.
    """

    by_tech: dict[str, list[dict]] = {}
    for r in records:
        by_tech.setdefault(r["technique"], []).append(r)

    per_technique: dict[str, dict] = {}
    for tech, rows in by_tech.items():
        wall = [r["wall_clock_s"] for r in rows]
        avail = [
            r["availability_during_reconfig"]
            for r in rows
            if r["availability_during_reconfig"] is not None
        ]
        restart_dist: dict[int, int] = {}
        for r in rows:
            restart_dist[r["n_containers_recreated"]] = (
                restart_dist.get(r["n_containers_recreated"], 0) + 1
            )
        ci = _ci95_mean(wall)
        iqr = _iqr(wall)
        per_technique[tech] = {
            "n": len(wall),
            "wall_clock_s": {
                "mean": round(statistics.fmean(wall), 4),
                "sd": round(statistics.stdev(wall), 4) if len(wall) >= 2 else None,
                "median": round(statistics.median(wall), 4),
                "iqr": [round(iqr[0], 4), round(iqr[1], 4)],
                "ci95": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
                "min": round(min(wall), 4),
                "max": round(max(wall), 4),
            },
            "mean_availability_during_reconfig": (
                round(statistics.fmean(avail), 4) if avail else None
            ),
            # Availability with its provenance and spread. Only measured replicates enter the mean;
            # no-op (static_baseline) and setup-not-ready replicates are reported separately and
            # never folded in as a fabricated value.
            "availability": {
                "n_measured": len(avail),
                "mean": round(statistics.fmean(avail), 4) if avail else None,
                "min": round(min(avail), 4) if avail else None,
                "max": round(max(avail), 4) if avail else None,
                "values": [round(v, 4) for v in avail],
                "n_not_applicable_noop": sum(
                    1 for r in rows if r.get("availability_status") == AVAIL_NOT_APPLICABLE_NOOP
                ),
                "n_unusable_not_ready": sum(
                    1 for r in rows if r.get("availability_status") == AVAIL_UNUSABLE_NOT_READY
                ),
            },
            # Setup settle time (outside the timed cost) — the direct measure of how much
            # predecessor contamination a run carried: a long settle means the setup apply
            # recreated containers before this replicate was timed.
            "settle_wait_s": _settle_summary([r.get("settle_wait_s") for r in rows]),
            "restart_count_distribution": {str(k): v for k, v in sorted(restart_dist.items())},
            "checksum_noop_count": sum(1 for r in rows if r["checksum_noop"]),
        }

    return {
        "per_technique": per_technique,
        "between_technique_test": _between_technique_test(by_tech),
        "n_replicates_total": len(records),
    }


def _between_technique_test(by_tech: dict[str, list[dict]]) -> dict:
    """Kruskal–Wallis H across techniques on wall-clock cost (non-parametric omnibus)."""

    groups = [[r["wall_clock_s"] for r in rows] for rows in by_tech.values()]
    groups = [g for g in groups if len(g) >= 1]
    if len(groups) < 2:
        return {"test": "kruskal_wallis", "note": "fewer than two techniques"}
    # A rank test needs variation; if every value is identical it is undefined.
    if len({v for g in groups for v in g}) < 2:
        return {"test": "kruskal_wallis", "note": "no variation across techniques"}
    try:
        from scipy.stats import kruskal

        h, p = kruskal(*groups)
        return {
            "test": "kruskal_wallis",
            "reason": "non-parametric: per-technique cost is non-normal and can be bimodal "
            "(restart vs no-restart), so a rank-based omnibus is used on the realized values",
            "H": round(float(h), 4),
            "p_value": float(p),
            "k_groups": len(groups),
        }
    except ImportError:  # pragma: no cover - scipy is in the analysis stack
        return {"test": "kruskal_wallis", "note": "scipy unavailable"}


# --------------------------------------------------------------------------- #
# Output writers + metadata sidecar
# --------------------------------------------------------------------------- #

_CSV_COLUMNS = (
    "technique",
    "replicate",
    "order_index",
    "seed",
    "checksum_s1",
    "checksum_s2",
    "wall_clock_s",
    "cpu_user_s",
    "cpu_sys_s",
    "peak_rss_kb",
    "returncode",
    "timed_out",
    "checksum_noop",
    "n_containers_recreated",
    "n_containers_running",
    "settle_wait_s",
    "readiness_reached",
    "availability_during_reconfig",
    "availability_status",
    "probes_answered",
    "probes_total",
    "probe_port_a",
    "probe_port_b",
    "host",
)


def write_records_csv(records: list[dict], path: Path) -> Path:
    import csv

    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow({c: r.get(c, "") for c in _CSV_COLUMNS})
    return Path(path)


#: Written beside ``cli.py`` on the targets node by ``scripts/stage_reconfig_bench.sh``: the node
#: is staged without ``.git`` (no egress, no clone), so this records which commit was staged.
STAGED_COMMIT_FILE = "STAGED_COMMIT.json"


def _instrument_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _git_commit() -> str | None:
    """HEAD of the instrument's git checkout (None outside one, e.g. on the staged node)."""

    try:
        out = subprocess.run(
            ["git", "-C", str(_instrument_root()), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return (out.stdout.strip() or None) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None


def _code_version() -> dict:
    """The code version the benchmark ran.

    From git when it runs in a checkout. On the sealed targets node (staged without ``.git``),
    from the marker the staging script wrote, which also lists the control host's uncommitted
    changes and when it staged. Neither -> ``git_commit: null`` with no source, never a guess.
    """

    commit = _git_commit()
    if commit is not None:
        return {"git_commit": commit, "git_commit_source": "git"}
    try:
        doc = json.loads((_instrument_root() / STAGED_COMMIT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"git_commit": None, "git_commit_source": None}
    if not isinstance(doc, dict) or not doc.get("git_commit"):
        return {"git_commit": None, "git_commit_source": None}
    return {
        "git_commit": str(doc["git_commit"]),
        "git_commit_source": "staged_marker",
        "git_uncommitted": doc.get("git_uncommitted"),
        "staged_utc": doc.get("staged_utc"),
    }


def _docker_version() -> str | None:
    try:
        out = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None


def _image_digests(base_compose: Path) -> dict:
    """Pinned image references from the base compose file (``image:`` lines)."""

    digests: dict[str, str] = {}
    if not base_compose.exists():
        return digests
    for line in base_compose.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("image:"):
            ref = stripped.split(":", 1)[1].strip()
            digests[ref.split("@")[0].split(" ")[0]] = ref
    return digests


def build_metadata(cfg: BenchmarkConfig, *, generated_at: str, base_compose: Path) -> dict:
    """Reproducibility sidecar: host/kernel/docker/git/image-digests/roster/python + config."""

    from testbed.roster import load_roster

    uname = platform.uname()
    return {
        # The method version and how availability was measured, so runs made under different
        # methods are never confused.
        "benchmark_version": BENCHMARK_VERSION,
        "availability_method": {
            "readiness_definition": "tcp_connect",  # matches AvailabilityProbe's own signal
            "readiness_scope": "every_published_port",
            "readiness_interval_s": cfg.readiness_interval_s,
            "readiness_timeout_s": cfg.readiness_timeout_s,
            "probe_interval_s": cfg.probe_interval_s,
            "noop_availability": "not_applicable",  # a checksum no-op has no reconfig window
            "note": "availability is measured across the timed apply only after the setup apply "
            "has settled (every published service serving; v2 waited for the monitored service "
            "only); v1 sampled the setup step's startup.",
        },
        "generated_at": generated_at,
        "host": socket.gethostname(),
        "kernel": f"{uname.system} {uname.release} {uname.machine}",
        "python": platform.python_version(),
        "docker_version": _docker_version(),
        **_code_version(),
        "roster_version": load_roster().vuln_profile_version,
        "image_digests": _image_digests(base_compose),
        "config": {
            "techniques": list(cfg.techniques),
            "replicates": cfg.replicates,
            "testbed_dir": cfg.testbed_dir,
            "targets_host": cfg.targets_host,
            "bind_host": cfg.bind_host,
            "testbed_cidr": cfg.testbed_cidr,
            "monitored_service_id": cfg.monitored_service_id,
            "probe_interval_s": cfg.probe_interval_s,
            "readiness_interval_s": cfg.readiness_interval_s,
            "readiness_timeout_s": cfg.readiness_timeout_s,
            "seed": cfg.seed,
        },
    }
