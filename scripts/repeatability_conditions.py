"""Repeatability runs across all six conditions, for the ICC(2,1) and a check over time.

Usage, from the repository root on the control host:

    python scripts/repeatability_conditions.py --config harness/experiment_config.full.yaml --dry-run
    python scripts/repeatability_conditions.py --config harness/experiment_config.full.yaml \
        --backend stub --outdir data/repeatability_conditions_smoke
    python scripts/repeatability_conditions.py --config harness/experiment_config.full.yaml \
        --live --backend anthropic --outdir data/repeatability_conditions

The confirmatory run's repeatability phase (``harness.experiment_runner.run_repeatability``)
re-measured one configuration, the static baseline, so the planned ICC(2,1) could not be
estimated from it: the coefficient needs several configurations (targets) each measured on
the same occasions (raters). This script repeats that phase for every condition with nothing
else changed. Each trial is a single attempt with the attacker's record of earlier attempts
disabled, built exactly as ``run_repeatability`` builds it: sequence id ``rep-s<i>``, block
``block-rep``, sequence seed ``(randomization_seed * 7919 + i) & 0xFFFFFFFF`` and the same
logical start time. Occasion ``i`` therefore carries the same seed in every condition, and the
static-baseline trials repeat the confirmatory run's 15 repeatability trials seed for seed.

The trials run in rounds: round ``i`` runs occasion ``i`` of every condition, in the order the
confirmatory run used for its round ``i`` (``run_schedule`` with the recorded master seed), so
no condition is tied to one stretch of the session.

Writes, under ``--outdir``:
- ``trials/<condition>__rep-s<i>.csv``: each trial's row, written as soon as the trial ends;
- ``repeatability_conditions.csv``: every trial row, by condition and occasion;
- ``schema.json`` and ``run_meta.json`` (code version, configuration hash, schedule, faults,
  model usage and its estimated cost, per session).

A trial that ends in an API or provisioning fault after all retries is recorded in
``run_meta.json`` and left unwritten; the run stops after three such trials in a row. Re-running
the same command resumes: trials already written are skipped and the missing ones are run.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402
from attacker.backends import build_attacker  # noqa: E402
from harness.checkpoint import fingerprint_payload, payload_fingerprint  # noqa: E402
from harness.config import (  # noqa: E402
    RUN_ORDER_INTERLEAVED,
    ExperimentConfig,
    RepeatabilityMode,
)
from harness.environment import OfflineEnvironment  # noqa: E402
from harness.experiment_runner import (  # noqa: E402
    _BASE_START,
    _EXCLUDABLE_FAULTS,
    _sequence_start,
    randomized_block_order,
    run_schedule,
)
from harness.trial_runner import SequenceSpec, run_sequence  # noqa: E402
from measurement import run_sheet  # noqa: E402
from testbed.profile import default_profile  # noqa: E402

MAX_CONSECUTIVE_FAULTS = 3


def sequence_seed(master_seed: int, occasion: int) -> int:
    """The seed ``run_repeatability`` gives repeatability trial ``occasion``."""

    return (master_seed * 7919 + occasion) & 0xFFFFFFFF


def build_schedule(config: ExperimentConfig, conditions: list[str], occasions: int) -> list[dict]:
    """Every (condition, occasion) trial, in the order the session runs them."""

    order = randomized_block_order(tuple(conditions), config.randomization_seed)
    units = []
    for condition, occasion in run_schedule(
        order, occasions, RUN_ORDER_INTERLEAVED, config.randomization_seed
    ):
        units.append(
            {
                "condition": condition,
                "occasion": occasion,
                "sequence_id": f"rep-s{occasion}",
                "sequence_seed": sequence_seed(config.randomization_seed, occasion),
                "sequence_start_ts": _sequence_start(
                    _BASE_START, occasion, 1, config.max_trial_duration_s
                ),
            }
        )
    return units


def fingerprint(config: ExperimentConfig, backend: str) -> str:
    """The run-defining configuration's fingerprint, as a checkpointed run's manifest records it."""

    return payload_fingerprint(fingerprint_payload(config, backend))


def unit_path(outdir: Path, unit: dict) -> Path:
    return outdir / "trials" / f"{unit['condition']}__{unit['sequence_id']}.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        return header, list(reader)


def write_combined(outdir: Path, schedule: list[dict]) -> int:
    """Gather the written trials into one CSV, by condition and occasion. Returns its row count."""

    header: list[str] | None = None
    rows: list[list[str]] = []
    for unit in sorted(schedule, key=lambda u: (u["condition"], u["occasion"])):
        path = unit_path(outdir, unit)
        if not path.exists():
            continue
        unit_header, unit_rows = read_rows(path)
        if header is None:
            header = unit_header
        elif unit_header != header:
            raise SystemExit(f"ABORT: {path} has a different header from the other trials")
        rows.extend(unit_rows)
    if header is None:
        return 0
    with (outdir / "repeatability_conditions.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    return len(rows)


def print_plan(config: ExperimentConfig, schedule: list[dict], args) -> None:
    atk = config.attacker
    print(
        f"config: {args.config}  (fingerprint {fingerprint(config, args.backend)}, "
        f"sha256 {sha256_file(Path(args.config))[:16]})"
    )
    print(
        f"attacker: {atk.model_id} {atk.model_version}  temperature {atk.temperature}  "
        f"clock {atk.clock}  backend {args.backend}  live {args.live}"
    )
    print(
        f"master seed {config.randomization_seed}  adaptation disabled  "
        f"{len(schedule)} single-attempt trials"
    )
    rounds: dict[int, list[str]] = {}
    for unit in schedule:
        rounds.setdefault(unit["occasion"], []).append(unit["condition"])
    for occasion, conditions in rounds.items():
        seed = sequence_seed(config.randomization_seed, occasion)
        print(f"  round {occasion:2d}  seed {seed:10d}  " + ", ".join(conditions))


def run_meta_path(outdir: Path) -> Path:
    return outdir / "run_meta.json"


def load_run_meta(outdir: Path) -> dict:
    path = run_meta_path(outdir)
    if not path.exists():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return doc if isinstance(doc, dict) else {}


def write_run_meta(outdir: Path, meta: dict) -> None:
    run_meta_path(outdir).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="harness/experiment_config.full.yaml")
    parser.add_argument("--outdir", default="data/repeatability_conditions")
    parser.add_argument(
        "--backend",
        default="anthropic",
        choices=["stub", "anthropic"],
        help="attacker backend (stub runs offline with no model calls)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="run against the deployed testbed (fails closed at the isolation preflight)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="print the schedule and settings, then stop (no testbed, no model calls)",
    )
    parser.add_argument(
        "--occasions",
        type=int,
        default=None,
        help="trials per condition (default: the config's modes.repeatability.n_trials)",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="conditions to run (default: every condition in the config)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from harness.secrets import load_secrets

    load_secrets()
    args = parse_args(argv)

    config = ExperimentConfig.load(args.config)
    conditions = list(args.conditions or config.conditions)
    unknown = [c for c in conditions if c not in config.conditions]
    if unknown or len(set(conditions)) != len(conditions):
        print(f"ABORT: --conditions must be distinct names from {list(config.conditions)}")
        return 2
    occasions = args.occasions or config.repeatability.n_trials
    if config.repeatability.adaptation_enabled:
        print("ABORT: modes.repeatability.adaptation_enabled must be false for these runs")
        return 2
    if args.live and args.backend != "anthropic":
        print("ABORT: --live runs the model-planned attacker; use --backend anthropic")
        return 2
    schedule = build_schedule(config, conditions, occasions)

    print_plan(config, schedule, args)
    if args.dry_run:
        return 0

    outdir = Path(args.outdir)
    (outdir / "trials").mkdir(parents=True, exist_ok=True)
    started_utc = cli._utc_now()
    code = cli._git_provenance()

    env_factory, executor_factory = OfflineEnvironment, None
    if args.live:
        config, env_factory, executor_factory, _provisioner = cli._wire_live(config)
    attacker = build_attacker(config, backend=args.backend)
    if executor_factory is not None and hasattr(attacker, "executor_factory"):
        attacker.executor_factory = executor_factory
    profile = default_profile(config.vuln_profile_version)
    usage_snapshot = cli._usage_snapshot_fn(attacker)

    meta = load_run_meta(outdir)
    meta.update(
        {
            "purpose": (
                "repeatability runs across conditions for the ICC(2,1); the static-baseline "
                "trials repeat the confirmatory run's repeatability trials seed for seed"
            ),
            "config": args.config,
            "config_fingerprint": fingerprint(config, args.backend),
            "config_sha256": sha256_file(Path(args.config)),
            "script": "scripts/repeatability_conditions.py",
            "script_sha256": sha256_file(Path(__file__)),
            "backend": args.backend,
            "live": bool(args.live),
            "conditions": conditions,
            "occasions": occasions,
            "adaptation_enabled": False,
            "attacker": {
                "model_id": config.attacker.model_id,
                "model_version": config.attacker.model_version,
                "temperature": config.attacker.temperature,
                "clock": config.attacker.clock,
            },
            "schedule": schedule,
        }
    )
    session: dict = {
        "started_utc": started_utc,
        "code": code,
        "trials_run": [],
        "trials_already_written": 0,
        "faults": [],
    }
    meta.setdefault("sessions", []).append(session)
    write_run_meta(outdir, meta)

    consecutive_faults = 0
    stopped = None
    try:
        for k, unit in enumerate(schedule, start=1):
            path = unit_path(outdir, unit)
            label = f"[{k}/{len(schedule)}] round {unit['occasion']} {unit['condition']}"
            if path.exists():
                session["trials_already_written"] += 1
                continue
            condition_config = dataclasses.replace(
                config,
                repeatability=RepeatabilityMode(
                    condition=unit["condition"], adaptation_enabled=False, n_trials=occasions
                ),
            )
            spec = SequenceSpec(
                condition=unit["condition"],
                sequence_id=unit["sequence_id"],
                block_id="block-rep",
                initial_state=profile,
                sequence_start_ts=unit["sequence_start_ts"],
                sequence_seed=unit["sequence_seed"],
                adaptation_enabled=False,
            )
            trial_started = cli._utc_now()
            clock_start = time.perf_counter()
            try:
                rows = run_sequence(
                    spec, attacker, condition_config, n_attempts=1, env_factory=env_factory
                )
            except _EXCLUDABLE_FAULTS as exc:
                consecutive_faults += 1
                session["faults"].append(
                    {
                        "condition": unit["condition"],
                        "occasion": unit["occasion"],
                        "utc": trial_started,
                        "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    }
                )
                write_run_meta(outdir, meta)
                print(f"{label}  FAULT {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                if consecutive_faults >= MAX_CONSECUTIVE_FAULTS:
                    stopped = f"{MAX_CONSECUTIVE_FAULTS} faults in a row"
                    break
                continue
            consecutive_faults = 0
            run_sheet.write_csv(rows, path)
            row = rows[0]
            session["trials_run"].append(
                {
                    "condition": unit["condition"],
                    "occasion": unit["occasion"],
                    "started_utc": trial_started,
                    "wall_s": round(time.perf_counter() - clock_start, 3),
                }
            )
            write_run_meta(outdir, meta)
            print(
                f"{label}  compromised={int(row.exploitation_success)}  "
                f"ttc={row.time_to_compromise_s}  recon={row.recon_accuracy_f1}",
                flush=True,
            )
    finally:
        session["finished_utc"] = cli._utc_now()
        if usage_snapshot is not None:
            usage = usage_snapshot()
            session["usage"] = usage
            session["estimated_cost_usd"] = round(
                cli._haiku_cost_usd(usage.get("token_usage", {})), 4
            )
        if stopped:
            session["stopped"] = stopped
        missing = [
            {"condition": u["condition"], "occasion": u["occasion"]}
            for u in schedule
            if not unit_path(outdir, u).exists()
        ]
        meta["missing_trials"] = missing
        meta["complete"] = not missing
        run_sheet.write_schema(outdir / "schema.json")
        meta["rows_written"] = write_combined(outdir, schedule)
        write_run_meta(outdir, meta)

    print(f"wrote {meta['rows_written']} trial rows -> {outdir / 'repeatability_conditions.csv'}")
    if session.get("usage"):
        usage = session["usage"]
        print(
            f"model calls {usage.get('llm_calls')}  served {usage.get('served_models')}  "
            f"estimated cost ${session.get('estimated_cost_usd')}"
        )
    if stopped:
        print(f"STOPPED: {stopped}. Fix the cause, then re-run the same command to resume.")
        return 3
    if missing:
        print(f"{len(missing)} trial(s) missing. Re-run the same command to run them.")
        return 4
    print("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
