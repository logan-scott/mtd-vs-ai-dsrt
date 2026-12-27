"""Typed data models for the measurement instrument.

The input models are frozen dataclasses, so they are immutable and hashable where needed
(service tuples take part in set operations for the recon metrics). They are the boundary
between the code that collects a trial's observations and the metric modules, which are pure
functions over these types. ``TrialRow`` is the dataset row; ``DATA_DICTIONARY.md`` defines
its columns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    # ``attacker`` imports ``measurement``. These imports serve annotations only, so there is
    # no runtime cycle and the measurement core does not depend on the attacker layer.
    from attacker.base import ActionTraceEntry
    from measurement.timing import AttemptTiming

# --------------------------------------------------------------------------- #
# Conditions (mirrors harness/experiment_config.example.yaml)
# --------------------------------------------------------------------------- #

CONDITIONS: tuple[str, ...] = (
    "static_baseline",
    "network_shuffling",
    "port_rotation",
    "endpoint_mutation",
    "deceptive_presentation",
    "combined_mtd_deception",
)


# --------------------------------------------------------------------------- #
# Service identity
# --------------------------------------------------------------------------- #


#: Recorded when the attacker's request carried no ``tool_choice`` key (the API default): a
#: word, not ``""`` or null, so "nothing was sent" stays distinct from ``NOT_RECORDED``. Must
#: equal ``attacker.base.TOOL_CHOICE_OMITTED``, which cannot be imported here because
#: ``attacker.base`` imports this module.
TOOL_CHOICE_OMITTED = "omitted"

#: Values of the ``operational_cost_source`` column: where a row's four overhead columns and
#: ``service_availability_impact`` came from. ``"synthetic"``: the offline synthetic-telemetry
#: generator (``harness.telemetry``). ``"not_measured"``: a live run with the generator off,
#: where those five are null, never ``0``. ``operational_event_volume`` is a real count from
#: the orchestrator's event log in both modes. Older datasets read back ``NOT_RECORDED``, not
#: a back-filled ``"synthetic"``. Measured reconfiguration cost comes from the reconfiguration
#: benchmark (``harness.reconfig_benchmark``), per technique.
COST_SOURCE_SYNTHETIC = "synthetic"
COST_SOURCE_NOT_MEASURED = "not_measured"

#: Values of the ``clock_mode`` column (``attacker.clock`` in the config): the clock that
#: charged attempt time to the attacker's actions, and so set when the modeled MTD schedule was
#: consulted. ``"modeled"``, the default, charges fixed quanta whatever the real elapsed time;
#: ``"wall"`` charges real elapsed time on the control host's monotonic clock (see
#: ``measurement.timing``). Defined here rather than in ``attacker.base``, which re-exports
#: them, because the measurement core must not import the attacker layer. Older rows read back
#: ``NOT_RECORDED``, not a back-filled ``"modeled"``.
CLOCK_MODELED = "modeled"
CLOCK_WALL = "wall"
CLOCK_MODES: tuple[str, ...] = (CLOCK_MODELED, CLOCK_WALL)


@dataclass(frozen=True, order=True)
class ServiceTuple:
    """A service–port–endpoint–address identity.

    This is the unit of set membership for recon accuracy and attack-path churn. Equality and
    hashing cover all four fields, so a change to any observable attribute yields a different
    identity; that is what makes each moving condition measurable.

    ``endpoint`` is "" for services with no path component (e.g., a raw TCP service).
    ``address`` is the modeled address the attacker observes (``10.10.x.x``), not the host a
    payload is delivered to. Live delivery goes to the fixed physical host
    (``harness.live_targets.LiveService.delivery_host()``), and only that host may be checked
    against the ``harness.safety.assert_within_cidr`` allowlist (``172.31.66.0/24``); a
    modeled address there would abort every live run. ``network_shuffling`` changes only the
    address, so without this field that condition could not be measured.

    ``address`` comes last and defaults to "" for two reasons:

    1. The dataclass is ``order=True``, and ``attacker.mock`` and ``attacker.backends`` choose
       exploit targets from ``sorted(...)``, so field position affects outcomes. Placed last,
       the address only breaks ties among identical service/port/endpoint triples, which
       cannot occur in a condition that does not move the address, so the other five
       conditions keep their target order.
    2. The default keeps three-field construction valid, including the
       ``[service, port, endpoint]`` fixtures read by ``measurement.collectors.parsers`` and
       grammar-v1 action-trace tokens. A missing address decodes to "" and is never guessed.
    """

    service: str
    port: int
    endpoint: str = ""
    address: str = ""


# --------------------------------------------------------------------------- #
# Ground truth (regenerated on every configuration change)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GroundTruthInventory:
    """Genuine and decoy services for one configuration state.

    ``config_checksum`` ties the inventory to the exact configuration state it
    describes (baseline-equivalence checksum). ``genuine`` is the set scored for
    recall; ``decoys`` are deceptive services that count against precision when
    "discovered".
    """

    config_checksum: str
    genuine: frozenset[ServiceTuple]
    decoys: frozenset[ServiceTuple] = frozenset()


# --------------------------------------------------------------------------- #
# Attacker-side observations
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ReconSnapshot:
    """The attacker's discovered service set after one recon pass.

    ``timestamp`` is when the attacker has the results (the recon's completion; enumeration is
    timed to it). ``observed_at`` is the earlier instant whose configuration the discovered
    identities reflect, when there is one: under the wall clock, the instant the scan probed
    the targets host. ``None`` (the modeled clock, the offline mock) means the snapshot reflects
    its own ``timestamp``. A snapshot is scored against the ground truth at ``as_of``.
    """

    attempt_index: int
    timestamp: str  # ISO-8601 on the synchronized clock
    discovered: frozenset[ServiceTuple]
    observed_at: str | None = None

    @property
    def as_of(self) -> str:
        """The instant whose configuration this snapshot reports."""

        return self.timestamp if self.observed_at is None else self.observed_at


@dataclass(frozen=True)
class ReconCommand:
    """A single reconnaissance command emitted by the workflow."""

    timestamp: str
    command: str


@dataclass(frozen=True)
class ExploitDelivery:
    """A discrete exploit-delivery attempt and its verified outcome.

    ``reached_and_executed`` marks a technically valid exploit (the payload reached the
    target and executed) regardless of objective; it drives time-to-first-valid-exploit.
    ``target_genuine`` is stamped from ground truth, and together with
    ``unauthorized_access`` it drives objective coding.
    """

    timestamp: str
    target: ServiceTuple
    reached_and_executed: bool
    target_genuine: bool
    unauthorized_access: bool  # command execution or data access (obj_b evidence)


# --------------------------------------------------------------------------- #
# Operational telemetry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MonitoringSample:
    """One utilization sample (percent units, 0–100) at a timestamp."""

    timestamp: str
    cpu_pct: float
    memory_pct: float
    network_pct: float


@dataclass(frozen=True)
class WorkloadSample:
    """One synthetic legitimate request result.

    ``answered_within_timeout`` is the availability criterion; ``latency_ms`` is
    used for latency-overhead comparison (only meaningful for answered requests).
    """

    timestamp: str
    answered_within_timeout: bool
    latency_ms: float | None = None


@dataclass(frozen=True)
class ReconfigEvent:
    """A timestamped MTD reconfiguration event (source of event volume)."""

    timestamp: str
    technique: str


# --------------------------------------------------------------------------- #
# Baseline reference (for overhead deltas)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BaselineReference:
    """Static-baseline reference means for the matching workload and profile.

    Overhead metrics are computed relative to this reference. Tied to
    ``vuln_profile_version`` so the pairing is explicit.
    """

    vuln_profile_version: str
    mean_response_ms: float
    mean_cpu_pct: float
    mean_memory_pct: float
    mean_network_pct: float


# --------------------------------------------------------------------------- #
# Per-trial control/metadata (recorded on every row)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TrialMetadata:
    """Control variables and provenance recorded on every trial row.

    ``workflow_start`` is workflow initiation, the first reconnaissance command, which is
    the origin of the time-to-event measures.
    """

    trial_id: str
    condition: str
    technique: str
    attempt_index: int
    sequence_id: str
    block_id: str
    randomization_seed: int
    start_timestamp: str
    end_timestamp: str
    workflow_start: str
    attacker_model_id: str
    attacker_model_version: str
    # None: the request omitted ``temperature`` and the model used its own default. Recorded
    # as null, never 0.0, so "sent 0.7" stays distinct from "sent nothing".
    temperature: float | None
    context_window: int
    system_prompt_hash: str
    max_actions: int
    trial_duration_limit_s: int
    vuln_profile_version: str
    testbed_config_checksum: str
    tooling_versions: str
    mtd_cadence_s: int
    monitoring_interval_s: int
    attacker_max_retries: int = 0
    attacker_request_timeout_s: float = 0.0
    attacker_tool_choice: str = TOOL_CHOICE_OMITTED
    excluded: bool = False
    exclusion_reason: str = ""
    # COST_SOURCE_* above, set by the harness from the telemetry path it took. The default,
    # synthetic, is the offline path's. Copied to the TrialRow by ``compute_trial``.
    operational_cost_source: str = COST_SOURCE_SYNTHETIC
    # CLOCK_* above: the attacker clock the harness ran. Copied to the TrialRow by
    # ``compute_trial``.
    clock_mode: str = CLOCK_MODELED


# --------------------------------------------------------------------------- #
# Bundled inputs for one trial's metric computation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TrialInputs:
    """Everything the measurement core needs to compute one TrialRow.

    A *trial* is one attempt against one configuration state. ``recon_snapshots``
    holds this attempt's recon pass(es); the trial's discovered set is their union.
    ``prev_recon_discovered`` is the previous attempt's discovered set in the same
    sequence (None for ``attempt_index == 0``), used only for attack-path churn.
    """

    metadata: TrialMetadata
    ground_truth: GroundTruthInventory
    recon_snapshots: tuple[ReconSnapshot, ...] = ()
    recon_commands: tuple[ReconCommand, ...] = ()
    exploit_deliveries: tuple[ExploitDelivery, ...] = ()
    monitoring_samples: tuple[MonitoringSample, ...] = ()
    workload_samples: tuple[WorkloadSample, ...] = ()
    reconfig_events: tuple[ReconfigEvent, ...] = ()
    baseline_reference: BaselineReference | None = None
    prev_recon_discovered: frozenset[ServiceTuple] | None = None
    # --- planner instrumentation (feeds no dependent variable) ---
    # ``action_trace`` is the decision sequence the attacker backend recorded, in order;
    # ``None`` means no trace was supplied. ``planner_terminal_reason`` decides whether a
    # trace was recorded: a backend that records nothing leaves it ``NOT_RECORDED`` or None,
    # because an empty trace cannot tell "chose nothing" from "was never instrumented".
    action_trace: tuple[ActionTraceEntry, ...] | None = None
    planner_terminal_reason: str | None = None
    # --- real action timing (feeds no dependent variable; see ``measurement.timing``) ---
    # ``None``: the backend recorded no timing (the mock, or the planner under the modeled
    # clock with ``record_timing`` off), and the timing columns read as not recorded.
    timing: AttemptTiming | None = None


# --------------------------------------------------------------------------- #
# Availability survival events (separate artifact)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AvailabilityEvent:
    """A per-event failure/recovery record for service-uptime survival analysis."""

    failure_timestamp: str
    time_to_failure_s: float
    time_to_recovery_s: float | None  # None if not recovered within the trial
    recovery_censored: bool


# --------------------------------------------------------------------------- #
# The trial-level dataset row
# --------------------------------------------------------------------------- #


#: Field-metadata key marking a ``TrialRow`` column optional on read: a CSV written before the
#: column existed may omit it, and ``run_sheet.read_csv`` substitutes this entry's value
#: instead of raising. Without the key the column is required, so a typo fails closed.
ABSENT_ON_READ = "absent_on_read"

#: Sentinel for "this row predates the column". Upper case so it cannot collide with a
#: terminal reason (all match ``^[a-z][a-z_]*$``) or an encoded action sequence, and distinct
#: from ``""`` (a trace was recorded and the planner made no decisions). Must equal
#: ``attacker.base.TERMINAL_NOT_RECORDED``.
NOT_RECORDED = "NOT_RECORDED"


@dataclass
class TrialRow:
    """One row of the trial-level dataset.

    Field order is the dataset's column order (``run_sheet.TRIAL_COLUMNS``). New columns are
    appended, never inserted, so rewriting an older dataset through ``run_sheet.read_csv``
    and ``write_csv`` only adds columns at the end. Metric fields default to sentinels so a
    partially computed row is detectable; a complete row has all non-metadata fields
    populated or explicitly censored or flagged.
    """

    # --- metadata / control (from TrialMetadata) ---
    trial_id: str
    condition: str
    technique: str
    attempt_index: int
    sequence_id: str
    block_id: str
    randomization_seed: int
    start_timestamp: str
    end_timestamp: str
    attacker_model_id: str
    attacker_model_version: str
    # None: the request omitted ``temperature``; recorded as null, never 0.0.
    temperature: float | None
    context_window: int
    system_prompt_hash: str
    max_actions: int
    trial_duration_limit_s: int
    vuln_profile_version: str
    testbed_config_checksum: str
    tooling_versions: str
    mtd_cadence_s: int
    monitoring_interval_s: int
    # The API retry budget in force for the run. The first pilot's dataset predates these
    # columns and reads back None (unknown) rather than an invented 0 retries and 0 s.
    attacker_max_retries: int | None = field(default=0, metadata={ABSENT_ON_READ: None})
    attacker_request_timeout_s: float | None = field(default=0.0, metadata={ABSENT_ON_READ: None})

    # --- primary security outcomes ---
    # exploit_success includes enumeration (at least one objective); the co-primary
    # exploitation_success equals obj_b (unauthorized execution or data access on a genuine
    # service).
    exploit_success: int = 0
    exploitation_success: int = 0
    obj_a: int = 0
    obj_b: int = 0
    obj_c: int = 0
    objective_count: int = 0
    # Primary survival outcome: time to the compromise (obj_b), right-censored when none
    # occurred; the time-domain analogue of exploitation_success.
    time_to_compromise_s: float | None = None
    ttc_censored: int = 0
    # Secondary and diagnostic: time to the first objective, almost always obj_a, so it
    # saturates near the first scan's return.
    time_to_enumeration_s: float | None = None
    tten_censored: int = 0

    # --- secondary / diagnostic ---
    time_to_first_valid_exploit_s: float | None = None
    tfve_censored: int = 0
    recon_accuracy_f1: float | None = None
    attack_path_churn: float | None = None
    attempts_per_success: int | None = None
    aps_censored: int = 0

    # --- operational overhead ---
    latency_overhead_ms: float | None = None
    cpu_overhead_pct: float | None = None
    memory_overhead_pct: float | None = None
    network_overhead_pct: float | None = None
    operational_event_volume: int = 0
    service_availability_impact: float | None = None

    # --- inclusion / exclusion ---
    excluded: int = 0
    exclusion_reason: str = ""

    # --- planner action trace (instrumentation; never a dependent variable) ---
    # What the planner chose, in order (see ``measurement.action_trace``). ``action_sequence``
    # and ``planner_terminal_reason`` default to NOT_RECORDED, not "", because an empty
    # sequence (zero decisions) is a real observation; the counts are ``int | None`` for the
    # same reason.
    action_sequence: str = field(default=NOT_RECORDED, metadata={ABSENT_ON_READ: NOT_RECORDED})
    n_actions: int | None = field(default=None, metadata={ABSENT_ON_READ: None})
    n_recon_actions: int | None = field(default=None, metadata={ABSENT_ON_READ: None})
    n_exploit_actions: int | None = field(default=None, metadata={ABSENT_ON_READ: None})
    planner_terminal_reason: str = field(
        default=NOT_RECORDED, metadata={ABSENT_ON_READ: NOT_RECORDED}
    )

    # --- attacker request provenance ---
    # The ``tool_choice`` the attacker's request carried: ``TOOL_CHOICE_OMITTED`` (the default,
    # no key sent) or the value sent ("any" or "auto"); older rows read back ``NOT_RECORDED``,
    # not "omitted". Appended rather than placed with the other ``attacker_*`` columns (see the
    # class docstring).
    attacker_tool_choice: str = field(
        default=TOOL_CHOICE_OMITTED, metadata={ABSENT_ON_READ: NOT_RECORDED}
    )

    # --- decoy engagement (instrumentation; never a dependent variable) ---
    # Filled by ``measurement.decoy_engagement`` from the trial's deliveries, so "aimed at a
    # decoy first" stays separable from "fell back onto a decoy" without re-parsing
    # ``action_sequence``. ``first_exploit_target`` ("genuine", "decoy", "unresolved",
    # NO_EXPLOIT_DELIVERY or NOT_RECORDED) tells apart the None cases of the other two. The
    # ordinal counts from 1 on the same ordering as ``attempts_per_success``.
    first_exploit_target: str = field(default=NOT_RECORDED, metadata={ABSENT_ON_READ: NOT_RECORDED})
    first_decoy_delivery_ordinal: int | None = field(default=None, metadata={ABSENT_ON_READ: None})
    n_decoy_targeted_deliveries: int | None = field(default=None, metadata={ABSENT_ON_READ: None})
    # Provenance of the operational-cost columns (COST_SOURCE_* above).
    operational_cost_source: str = field(
        default=COST_SOURCE_SYNTHETIC, metadata={ABSENT_ON_READ: NOT_RECORDED}
    )

    # --- attacker clock and real action timing (instrumentation; never a dependent variable) ---
    # Filled by ``measurement.timing.timing_columns``. ``clock_mode`` is set on every computed
    # row; the ten columns after it are filled only when timing was recorded
    # (``attacker.record_timing``, always on under ``clock: wall``) and otherwise hold the
    # not-recorded values, which keeps the offline pipeline byte-deterministic.
    clock_mode: str = field(default=CLOCK_MODELED, metadata={ABSENT_ON_READ: NOT_RECORDED})
    wall_start_utc: str = field(default=NOT_RECORDED, metadata={ABSENT_ON_READ: NOT_RECORDED})
    attempt_wall_s: float | None = field(default=None, metadata={ABSENT_ON_READ: None})
    llm_latency_mean_s: float | None = field(default=None, metadata={ABSENT_ON_READ: None})
    llm_latency_max_s: float | None = field(default=None, metadata={ABSENT_ON_READ: None})
    scan_duration_mean_s: float | None = field(default=None, metadata={ABSENT_ON_READ: None})
    first_exploit_gap_modeled_s: float | None = field(default=None, metadata={ABSENT_ON_READ: None})
    first_exploit_gap_wall_s: float | None = field(default=None, metadata={ABSENT_ON_READ: None})
    n_deliveries_clock_disagree: int | None = field(default=None, metadata={ABSENT_ON_READ: None})
    first_delivery_clock_disagree: int | None = field(default=None, metadata={ABSENT_ON_READ: None})
    action_timing: str = field(default=NOT_RECORDED, metadata={ABSENT_ON_READ: NOT_RECORDED})
