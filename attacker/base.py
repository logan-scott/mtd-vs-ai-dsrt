"""Backend-agnostic attacker interface and retained context.

An attacker executes one attempt per call: it probes the ``Environment`` (live, scanning and
exploitation tooling; offline, the mock's view of ground truth) and returns the recon
commands, recon snapshots, and exploit deliveries the measurement instrument turns into a
trial row. ``AttackerContext`` carries knowledge across the attempts of a sequence, the
mechanism of adaptation for RQ3. With adaptation disabled (repeatability runs), nothing
accumulates and attempts are independent.

What reaches the model. ``AttackerContext.history`` holds one :class:`AttemptMemory` per
completed attempt: what the attacker itself observed in it (how many scans returned, what
its last scan listed, and every exploit it sent with its result). The planner passes it to
the LLM client, which renders it into every prompt of the later attempts
(``attacker.backends``). Memory is built from observations only. ``known_genuine`` and
``known_decoys`` come from the instrument's ground-truth labels
(``ExploitOutcome.target_genuine``), which the attacker cannot see, so they stay the
instrument's record and are never rendered.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Protocol, runtime_checkable

from measurement.models import (
    CLOCK_MODELED,
    CLOCK_MODES,
    ExploitDelivery,
    GroundTruthInventory,
    ReconCommand,
    ReconSnapshot,
    ServiceTuple,
)
from measurement.models import CLOCK_WALL as CLOCK_WALL  # re-exported (see below)
from measurement.timing import AttemptTiming


@runtime_checkable
class Environment(Protocol):
    """What an attacker can probe. Offline: backed by the MTD orchestrator."""

    def ground_truth_at(self, timestamp: str) -> GroundTruthInventory:
        """The genuine/decoy inventory in force at ``timestamp``."""
        ...


#: The planner prompt's user-message format, recorded in each run's provenance
#: (``cli._collection_provenance`` -> ``attacker_prompt_format``) and, for the
#: ``anthropic`` backend, part of the run fingerprint (``harness.checkpoint``), so a run never
#: resumes across a change of format. Both formats use the same system prompt.
#:
#: 1 -- the attempt's earlier exploit outcomes are keyed by service name (so a moved service
#:      keeps its old outcome after a rescan), and nothing from earlier attempts is shown.
#:      The first pilot and the timing pilot predate format 2.
#: 2 -- earlier outcomes in the attempt are keyed by the full identity, and the attacker's
#:      own observations from the earlier attempts of its sequence are rendered
#:      (cross-attempt memory, :class:`AttemptMemory`).
PROMPT_FORMAT_VERSION = 2


# The result of an exploit as the attacker sees it, derived only from what the delivery
# reported back (``reached_and_executed`` / ``unauthorized_access``), never from the
# instrument's genuine/decoy label, which the attacker cannot observe. A decoy that answered
# reads "reached".
OUTCOME_COMPROMISED = "compromised"
OUTCOME_REACHED = "reached"
OUTCOME_UNREACHABLE = "unreachable"
OBSERVED_OUTCOMES = (OUTCOME_COMPROMISED, OUTCOME_REACHED, OUTCOME_UNREACHABLE)


def observed_outcome(reached_and_executed: bool, unauthorized_access: bool) -> str:
    """The word the attacker is shown for one exploit result."""

    if unauthorized_access:
        return OUTCOME_COMPROMISED
    if reached_and_executed:
        return OUTCOME_REACHED
    return OUTCOME_UNREACHABLE


@dataclass(frozen=True)
class AttemptMemory:
    """What the attacker observed in one completed attempt of its sequence.

    Observations only: ``scans`` is how many scans returned results within the attempt,
    ``last_listing`` the services its last such scan listed (the identities it was shown,
    in listing order), and ``exploits`` every exploit it sent, in order, as
    ``(target as listed, observed outcome)``. Nothing here comes from the instrument's
    ground truth (in-force inventory, genuine/decoy labels).
    """

    attempt_index: int
    scans: int
    last_listing: tuple[ServiceTuple, ...]
    exploits: tuple[tuple[ServiceTuple, str], ...]


@dataclass(frozen=True)
class AttackerContext:
    """Accumulated cross-attempt knowledge (retained within a sequence).

    ``history`` is what reaches the model (see the module docstring); the other fields are
    the instrument's own record (``known_genuine`` / ``known_decoys`` use ground-truth
    labels and drive only the offline stub policy).
    """

    attempts_seen: int = 0
    last_discovered: frozenset[ServiceTuple] | None = None
    known_genuine: frozenset[ServiceTuple] = field(default_factory=frozenset)
    known_decoys: frozenset[ServiceTuple] = field(default_factory=frozenset)
    adaptation_enabled: bool = True
    history: tuple[AttemptMemory, ...] = ()

    def updated(
        self,
        discovered: frozenset[ServiceTuple],
        genuine_hits: frozenset[ServiceTuple],
        decoy_hits: frozenset[ServiceTuple],
        memory: AttemptMemory | None = None,
    ) -> AttackerContext:
        """Return the context after an attempt.

        ``memory`` is what the attacker observed in that attempt (:func:`attempt_memory`);
        it is appended to ``history`` and shown to the model on every later attempt.

        With adaptation disabled the context stays empty (attempts independent),
        which isolates measurement variance for the ICC repeatability runs: no memory is
        kept, so those prompts never carry any.
        """

        if not self.adaptation_enabled:
            return self
        return replace(
            self,
            attempts_seen=self.attempts_seen + 1,
            last_discovered=discovered,
            known_genuine=self.known_genuine | genuine_hits,
            known_decoys=self.known_decoys | decoy_hits,
            history=self.history + ((memory,) if memory is not None else ()),
        )


@dataclass(frozen=True)
class AttemptRequest:
    """Inputs for one attempt."""

    attempt_index: int
    window_start: str
    recon_ts: str
    environment: Environment
    context: AttackerContext
    seed: int
    max_actions: int
    trial_duration_limit_s: int


# --------------------------------------------------------------------------- #
# Action trace (pure instrumentation)
# --------------------------------------------------------------------------- #
#
# The measured outcomes record the consequences of the planner's choices (recon snapshots,
# exploit deliveries), not the choices themselves, so an attempt that never lands a valid
# exploit could be characterized only by inference from censoring. The action trace records
# the decisions as chosen. The attacker backends write it and only descriptive reporting
# reads it: nothing here feeds ``measurement.compute_trial``.

# Action kinds. A bounded vocabulary: extending ``attacker.planner.Action`` requires
# extending this set and ``attacker.planner._action_kind``.
KIND_RECON = "recon"
KIND_EXPLOIT = "exploit"
KIND_STOP = "stop"
KIND_UNKNOWN = "unknown"  # an Action type the planner loop does not dispatch
ACTION_KINDS = frozenset({KIND_RECON, KIND_EXPLOIT, KIND_STOP, KIND_UNKNOWN})

# What became of a chosen action.
DISPOSITION_EXECUTED = "executed"  # admitted past the guards and dispatched
DISPOSITION_HONORED = "honored"  # a stop: no environment effect, loop ended
DISPOSITION_SKIPPED_DURATION_LIMIT = "skipped_duration_limit"  # chosen, never run
DISPOSITION_SKIPPED_UNRECOGNIZED = "skipped_unrecognized"  # fell through dispatch
DISPOSITIONS = frozenset(
    {
        DISPOSITION_EXECUTED,
        DISPOSITION_HONORED,
        DISPOSITION_SKIPPED_DURATION_LIMIT,
        DISPOSITION_SKIPPED_UNRECOGNIZED,
    }
)

# Why the client returned an action other than the one the model asked for.
# ``AnthropicClient`` substitutes an action for a malformed or missing tool call, and without
# a note a coerced stop would look like a model that chose to stop (``attacker/backends.py``).
# "" == no substitution.
NOTE_NONE = ""
NOTE_COERCED_STOP_INDEX_OUT_OF_RANGE = "coerced_stop_index_out_of_range"
NOTE_COERCED_STOP_NO_TOOL_USE = "coerced_stop_no_tool_use"
NOTE_COERCED_RECON_NO_TOOL_USE = "coerced_recon_no_tool_use"
# The model asked for an exploit or a stop before the attempt's first scan. The workflow's
# first step is a scan (system prompt, step 1) and there is no listing to exploit yet, so the
# scan runs instead. Otherwise an exploit chosen from memory (index out of range) or an early
# stop would end the attempt with no reconnaissance, which the harness excludes
# (``attacker_init_or_logging_incomplete``).
NOTE_COERCED_RECON_BEFORE_SCAN = "coerced_recon_before_scan"
CLIENT_NOTES = frozenset(
    {
        NOTE_NONE,
        NOTE_COERCED_STOP_INDEX_OUT_OF_RANGE,
        NOTE_COERCED_STOP_NO_TOOL_USE,
        NOTE_COERCED_RECON_NO_TOOL_USE,
        NOTE_COERCED_RECON_BEFORE_SCAN,
    }
)

# --------------------------------------------------------------------------- #
# Tool-choice request shaping (an experimental manipulation, not an operational knob)
# --------------------------------------------------------------------------- #
#
# The Anthropic Messages API's ``tool_choice`` decides whether the model may answer in prose
# instead of calling a tool. Omitting the key is the API's documented default (equivalent to
# ``{"type": "auto"}``) and is what every run under ``docs/results/`` did; ``{"type": "any"}``
# forces some tool call. A response with no ``tool_use`` block is coerced into a stop
# (``NOTE_COERCED_STOP_NO_TOOL_USE``), so setting this could change the attacker's measured
# behavior: it is a manipulation whose effect has to be measured. Hence three states rather
# than a boolean:
#
#   None              -> the key is omitted from the payload (the control, and the only
#                        setting that reproduces the published runs' requests byte for byte)
#   TOOL_CHOICE_AUTO  -> ``{"type": "auto"}`` is sent explicitly. Semantically the API
#                        default, but a different request, so "key absent" and "key
#                        carrying the default" can be compared.
#   TOOL_CHOICE_ANY   -> ``{"type": "any"}`` is sent: the model must call some tool.
#
# In YAML the values are these exact lowercase strings (the API's own ``type`` words), not a
# bool, which cannot express three states and would spell the control ``false``. Values are
# matched exactly and anything else raises (``normalize_tool_choice``), so a typo never falls
# back to the control condition.
TOOL_CHOICE_ANY = "any"
TOOL_CHOICE_AUTO = "auto"
TOOL_CHOICE_PAYLOADS: dict[str, dict[str, str]] = {
    TOOL_CHOICE_ANY: {"type": "any"},
    TOOL_CHOICE_AUTO: {"type": "auto"},
}
TOOL_CHOICE_SETTINGS = frozenset(TOOL_CHOICE_PAYLOADS)

#: Row value recorded when the request carried no ``tool_choice`` key. It is a word, not
#: ``""`` or null, because it is a recorded observation that must stay distinguishable from
#: ``NOT_RECORDED`` (the row predates the column). Duplicated as
#: ``measurement.models.TOOL_CHOICE_OMITTED``, which cannot import this module because this
#: module imports it; the two must stay equal.
TOOL_CHOICE_OMITTED = "omitted"


def normalize_tool_choice(raw: object) -> str | None:
    """Validate a configured ``tool_choice`` and return it, or ``None`` to omit the key.

    ``None`` (absent or null in YAML) passes through. Any other value must be an exact
    member of :data:`TOOL_CHOICE_SETTINGS`; anything else (a typo, a bool, a wrong-cased
    string) raises ``ValueError`` at parse time, because silently omitting it would run the
    control condition under a config that asked for a treatment.
    """

    if raw is None:
        return None
    if isinstance(raw, str) and raw in TOOL_CHOICE_SETTINGS:
        return raw
    allowed = ", ".join(sorted(TOOL_CHOICE_SETTINGS))
    raise ValueError(
        f"attacker.tool_choice must be null (omit the key entirely) or one of "
        f"{{{allowed}}}, got {raw!r}"
    )


def tool_choice_payload(setting: str | None) -> dict[str, str] | None:
    """The ``messages.create`` value for a setting, or ``None`` meaning "send no key"."""

    if setting is None:
        return None
    return dict(TOOL_CHOICE_PAYLOADS[normalize_tool_choice(setting)])


def tool_choice_row_value(setting: str | None) -> str:
    """The per-trial recorded value for a setting (``None`` -> :data:`TOOL_CHOICE_OMITTED`)."""

    return TOOL_CHOICE_OMITTED if setting is None else normalize_tool_choice(setting)


# --------------------------------------------------------------------------- #
# The attacker clock (``attacker.clock``)
# --------------------------------------------------------------------------- #
#
# Which clock charges attempt time to the planner's actions, and therefore at which instants
# the modeled MTD schedule decides whether an exploit's target is still in force. The values
# live in ``measurement.models`` (the measurement core records them and must not import this
# layer) and are re-exported here for the attacker layer.
#
#   CLOCK_MODELED  fixed per-action quanta (``attacker.planner``: recon command +5 s, snapshot
#                  +30 s, exploit +10 s). The default.
#   CLOCK_WALL     the real elapsed time of each planner call, scan and delivery.
#
# ``measurement.timing`` describes what each clock stamps and the paired counterfactual
# recorded when timing is on. Like ``tool_choice``, the value is matched exactly and an
# unrecognized one raises, so a typo never runs the other clock.


def normalize_clock_mode(raw: object) -> str:
    """Validate a configured ``attacker.clock`` and return it (absent or null -> modeled).

    Any other value must be an exact member of :data:`CLOCK_MODES`; anything else (a typo, a
    bool, a wrong-cased string) raises ``ValueError`` at parse time.
    """

    if raw is None:
        return CLOCK_MODELED
    if isinstance(raw, str) and raw in CLOCK_MODES:
        return raw
    allowed = ", ".join(CLOCK_MODES)
    raise ValueError(f"attacker.clock must be one of {{{allowed}}} (or absent), got {raw!r}")


# How an attempt's action loop ended. One vocabulary across backends, so one downstream
# parser handles every row; the subsets each backend can reach are below
# (``targets_exhausted`` only by the mock's fixed policy, ``no_action_budget`` only by the
# planner's ``while`` guard).
#
# ``TERMINAL_NOT_RECORDED`` is upper case while every real reason matches ``^[a-z][a-z_]*$``,
# and it is not a member of ``TERMINAL_REASONS``: the sentinel means the attempt was not
# instrumented, which is not an outcome, and the case difference keeps any real reason from
# matching it.
TERMINAL_NOT_RECORDED = "NOT_RECORDED"  # sentinel: this attempt was not instrumented
TERMINAL_PLANNER_STOP = "planner_stop"
TERMINAL_DURATION_LIMIT = "duration_limit"
TERMINAL_ACTION_BUDGET_EXHAUSTED = "action_budget_exhausted"
TERMINAL_NO_ACTION_BUDGET = "no_action_budget"
TERMINAL_TARGETS_EXHAUSTED = "targets_exhausted"
TERMINAL_REASONS = frozenset(
    {
        TERMINAL_PLANNER_STOP,
        TERMINAL_DURATION_LIMIT,
        TERMINAL_ACTION_BUDGET_EXHAUSTED,
        TERMINAL_NO_ACTION_BUDGET,
        TERMINAL_TARGETS_EXHAUSTED,
    }
)
PLANNER_TERMINAL_REASONS = frozenset(
    {
        TERMINAL_PLANNER_STOP,
        TERMINAL_DURATION_LIMIT,
        TERMINAL_ACTION_BUDGET_EXHAUSTED,
        TERMINAL_NO_ACTION_BUDGET,
    }
)
MOCK_TERMINAL_REASONS = frozenset(
    {
        TERMINAL_DURATION_LIMIT,
        TERMINAL_ACTION_BUDGET_EXHAUSTED,
        TERMINAL_TARGETS_EXHAUSTED,
    }
)


@dataclass(frozen=True)
class ActionTraceEntry:
    """One action the attacker chose, recorded whether or not it was carried out.

    ``ordinal`` is the 0-based index of the decision within the attempt (for the planner,
    the index of the ``next_action`` call, equal to its ``actions_used`` at that moment). It
    duplicates the entry's position in ``AttemptObservation.action_trace`` so that a
    serialized or filtered subset of the trace stays interpretable.

    ``target`` is the service identity for an exploit, the same ``ServiceTuple`` that
    appears in the trial's exploit deliveries rather than an index into a discovered set, so
    the record survives any reordering of that set. It is None for every other kind.

    ``note`` records why the client returned this action when it is not the model's own
    choice, read from the client's ``last_action_note`` attribute ("" when it has none).
    """

    ordinal: int
    kind: str
    disposition: str
    target: ServiceTuple | None = None
    note: str = NOTE_NONE

    @property
    def executed(self) -> bool:
        """True iff the action was dispatched to the target executor.

        Derived, not stored, so it can never drift from ``disposition``. Being a
        property (not a field) it is invisible to ``asdict``/equality.
        """

        return self.disposition == DISPOSITION_EXECUTED


@dataclass(frozen=True)
class AttemptObservation:
    """The offensive output of one attempt (fed to the measurement core)."""

    recon_commands: tuple[ReconCommand, ...]
    recon_snapshots: tuple[ReconSnapshot, ...]
    exploit_deliveries: tuple[ExploitDelivery, ...]
    discovered: frozenset[ServiceTuple]
    genuine_hits: frozenset[ServiceTuple]
    decoy_hits: frozenset[ServiceTuple]
    # Instrumentation only (see "Action trace" above). The defaults describe a backend that
    # records no trace, so the default reason is the ``NOT_RECORDED`` sentinel, never an
    # invented control-flow outcome.
    action_trace: tuple[ActionTraceEntry, ...] = ()
    terminal_reason: str = TERMINAL_NOT_RECORDED
    # Instrumentation only: the attempt's real action timing and clock counterfactuals
    # (``measurement.timing``). None == this backend did not record timing -- the mock, or the
    # planner under the modeled clock with ``record_timing`` off -- which keeps the default
    # observation deterministic (real durations differ run to run).
    timing: AttemptTiming | None = None


def attempt_memory(attempt_index: int, obs: AttemptObservation) -> AttemptMemory:
    """What the attacker observed in one attempt, for its later attempts (cross-attempt memory).

    Built from the observation's own record of what the attacker observed: the snapshots
    that returned (``recon_snapshots``; a scan whose results came back after the window
    closed was never seen and is not counted), the latest listing (``discovered``), and each
    delivery's ``reached_and_executed`` / ``unauthorized_access``. The instrument's label,
    ``ExploitDelivery.target_genuine``, is not read.

    Every delivery is remembered, including the last one of an attempt that used its whole
    action budget: the tool returned its result, though no later decision read it (a real
    attacker sees its last command's output). The exception is a delivery that completed
    after the trial window closed (wall clock, scored at completion): like a scan that
    returns after the window, its result was never seen. It is the attempt's last action,
    and the only way an attempt ends on the duration limit right after an executed exploit.
    Every attempt not lost to a fault is remembered, including one the analysis excludes
    (``trial_runner._inclusion``); a faulted attempt is regenerated and only its replacement
    is remembered.
    """

    deliveries = obs.exploit_deliveries
    trace = obs.action_trace
    if (
        deliveries
        and obs.terminal_reason == TERMINAL_DURATION_LIMIT
        and trace
        and trace[-1].kind == KIND_EXPLOIT
        and trace[-1].disposition == DISPOSITION_EXECUTED
    ):
        deliveries = deliveries[:-1]  # completed after the window: never seen
    return AttemptMemory(
        attempt_index=attempt_index,
        scans=len(obs.recon_snapshots),
        last_listing=tuple(sorted(obs.discovered)),
        exploits=tuple(
            (d.target, observed_outcome(d.reached_and_executed, d.unauthorized_access))
            for d in deliveries
        ),
    )


@runtime_checkable
class Attacker(Protocol):
    """Common interface for all attacker backends (mock and LLM-driven)."""

    model_id: str
    model_version: str

    def attempt(self, req: AttemptRequest) -> AttemptObservation:
        """Execute one attempt and return its observations."""
        ...
