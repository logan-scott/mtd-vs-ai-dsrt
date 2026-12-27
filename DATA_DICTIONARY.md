# Data dictionary

The study's data are under `docs/results/`, one folder per run, and each folder's README describes
its run. This file defines every column of the trial datasets and the fields of the other data
files. Appendix E of the dissertation defines the measures in full, and `measurement/models.py`
defines the trial row in code.

## Conventions

- An empty CSV cell is a null: the value does not apply or was not recorded. A null is never written
  as 0, and 0 is always a recorded value.
- `NOT_RECORDED` in a text column means the row was written before the column existed. A dataset
  written before a column was added does not have that column.
- Binary columns hold 1 or 0.
- Times within an attempt are seconds on the control host's monotonic clock, except in the first
  pilot and the modeled-clock arm of the timing pilot, which charged each action a fixed duration.
  The time-to-event measures run from the attempt's first reconnaissance command and are
  right-censored at the 1,800-second trial window; the offsets in `action_timing` run from the
  start of the attempt.
- An identity is what the attacker observes of a service: its name, port, endpoint, and address. The
  moving conditions change identities; service names never change.

## Files

| File | Folders | Contents |
|---|---|---|
| `trial_dataset.csv` | `full`, `full_fastscan`, `clock_validation` (and its `arm_modeled`, `arm_wall`), `pilot` | One row per trial |
| `repeatability.csv` | `full`, `full_fastscan`, `pilot` | The 15 repeatability trials that closed the run: the static baseline, one attempt each, with the attacker's record of earlier attempts disabled |
| `repeatability_conditions.csv` | `repeatability_conditions` | The repeatability trials in all six conditions |
| `schema.json` | `full`, `full_fastscan`, `clock_validation` (and its arms), `pilot`, `repeatability_conditions` | The columns of the trial dataset, in file order, with their declared types |
| `uptime_events.json` | `full`, `full_fastscan`, `clock_validation` (and its arms), `pilot` | Service-availability records, one per trial |
| `run_meta.json` | `full`, `full_fastscan`, `clock_validation` (and its arms), `pilot`, `repeatability_conditions` | Run settings and provenance: the mode, the real start and end, the code version, the model that answered the requests, model calls, token usage and estimated cost, and any faults or exclusions |
| `_run_manifest.json` | `full`, `full_fastscan`, `clock_validation` | The run-defining configuration and its fingerprint: the first 16 hexadecimal characters of the SHA-256 hash of those settings serialized as JSON with sorted keys |
| `analysis_report.json` | `full`, `full_fastscan`, `pilot` | The report written by `cli.py analyze` |
| `fastscan_comparison.json` | `full_fastscan` | The planned comparison with the main study, written by `cli.py fastscan-compare` |
| `icc_report.json` | `repeatability_conditions` | ICC(2,1), agreement on compromise, and the check over time, written by `scripts/repeatability_icc.py` |
| `clock_validation_report.json`, `clock_validation_summary.md`, `code_version.txt` | `clock_validation` | The timing pilot's report, its summary, and its code version |
| `reconfig_cost.csv`, `summary.json`, `metadata.json` | `benchmark` | The reconfiguration-cost benchmark: one row per replicate, the summaries by technique, and the settings, host, software versions, and image digests |

## Trial datasets

`trial_dataset.csv`, `repeatability.csv`, and `repeatability_conditions.csv` have the columns below,
listed by group; `schema.json` gives their order in the file. The first pilot's dataset predates
`attacker_max_retries`, `attacker_request_timeout_s`, and every column from `action_sequence` on.

### Design and identification

| Column | Type | Definition |
|---|---|---|
| `trial_id` | text | The trial: `<condition>-s<sequence>-a<attempt>`; in the timing pilot, `<condition>-s<sequence>-<clock>-a<attempt>`; for a repeatability trial, `rep-s<occasion>-a0`, which recurs in every condition of `repeatability_conditions.csv`, where a trial is identified by `condition` and `trial_id` |
| `condition` | text | `static_baseline`, `network_shuffling`, `port_rotation`, `endpoint_mutation`, `deceptive_presentation`, or `combined_mtd_deception`; every condition exposes the same three decoys |
| `technique` | text | The same as `condition` |
| `attempt_index` | integer | Position of the attempt in its sequence, from 0 |
| `sequence_id` | text | The sequence whose attempts share the attacker's record of earlier attempts: `<condition>-s<sequence>`, or `<condition>-s<sequence>-<clock>` in the timing pilot, or `rep-s<occasion>` for a repeatability trial |
| `block_id` | text | The condition's block in the design (`block-0` to `block-5`; `block-rep` for repeatability trials), from which the sequence seeds are derived; the order in which trials ran is set by the interleaved rounds |
| `randomization_seed` | integer | The sequence's seed, derived from the run's master seed; it reproduces the defense's schedule |
| `start_timestamp`, `end_timestamp` | ISO 8601 | The attempt's 1,800-second window on the instrument's timeline, on which the defense's schedule is laid out. Every sequence has its own slot from 2026-07-01T00:00:00Z, so these are not the times the trial ran (see `wall_start_utc`) |

### Settings recorded on every row

| Column | Type | Definition |
|---|---|---|
| `attacker_model_id`, `attacker_model_version` | text | The planner's model and its pinned version |
| `temperature` | number | Sampling temperature (0.7); null when the request omitted it |
| `context_window` | integer | The model's context window, in tokens |
| `system_prompt_hash` | text | Hash of the attacker's system prompt |
| `max_actions` | integer | Actions allowed per attempt (10) |
| `trial_duration_limit_s` | integer | The attempt window, in seconds (1,800) |
| `vuln_profile_version` | text | Version of the vulnerability profile |
| `testbed_config_checksum` | text | Hash of the modeled configuration profile, recorded for provenance; it does not test the live host |
| `tooling_versions` | text | Versions of the scanning and exploitation tools, as `name=version` pairs separated by semicolons |
| `mtd_cadence_s` | integer | Interval between reconfigurations, in seconds (35) |
| `monitoring_interval_s` | integer | Sampling interval of the offline synthetic telemetry generator, in seconds; no measurement in the live runs uses it |
| `attacker_max_retries` | integer | Retries allowed for a failed model request |
| `attacker_request_timeout_s` | number | Time allowed for one model request, in seconds |

### Security outcomes

| Column | Type | Definition |
|---|---|---|
| `exploit_success` | binary | 1 when the attempt achieved at least one objective (`obj_a`, `obj_b`, or `obj_c`) |
| `exploitation_success` | binary | Compromise of a genuine service; equal to `obj_b` |
| `obj_a` | binary | A scan discovered a genuine service |
| `obj_b` | binary | Unauthorized command execution or data access on a genuine service, by a delivery whose target still held the identity it was aimed at when the delivery was fired and when it completed |
| `obj_c` | binary | Compromise of two or more genuine services |
| `objective_count` | integer | `obj_a` + `obj_b` + `obj_c` |
| `time_to_compromise_s` | seconds | From the first reconnaissance command to the completion of the first compromising delivery; 1,800 when censored |
| `ttc_censored` | binary | 1 when there was no compromise |
| `time_to_enumeration_s` | seconds | From the first reconnaissance command to the first objective, almost always the discovery of a genuine service, timed to the return of the scan that achieved it; 1,800 when censored |
| `tten_censored` | binary | 1 when no objective was achieved |

### Secondary measures

| Column | Type | Definition |
|---|---|---|
| `time_to_first_valid_exploit_s` | seconds | From the first reconnaissance command to the completion of the first delivery that reached a target, genuine or decoy, whatever its result; 1,800 when censored |
| `tfve_censored` | binary | 1 when no delivery reached a target |
| `recon_accuracy_f1` | 0 to 1 | F1 score of the identities found by the attempt's scans against those in force when its first scan probed the target host; decoys count as false positives |
| `attack_path_churn` | 0 to 1 | Jaccard distance between the identities found in this attempt and in the previous attempt of the sequence; null for the first attempt |
| `attempts_per_success` | integer | Position, from 1, of the first compromising delivery among the attempt's deliveries; when censored, the number of deliveries |
| `aps_censored` | binary | 1 when no delivery compromised a genuine service |

### Operational measures

| Column | Type | Definition |
|---|---|---|
| `latency_overhead_ms`, `cpu_overhead_pct`, `memory_overhead_pct`, `network_overhead_pct`, `service_availability_impact` | number | Per-trial overhead and availability from the offline synthetic telemetry generator. Null in the live runs, whose reconfiguration cost and availability were measured by the benchmark instead; the first pilot's values are synthetic |
| `operational_cost_source` | text | Where the five columns above came from: `not_measured` (they are null) or `synthetic` |
| `operational_event_volume` | integer | Reconfigurations of the defense's schedule within the attempt window, from the orchestrator's event log; 0 under the static baseline |

### Exclusion

| Column | Type | Definition |
|---|---|---|
| `excluded` | binary | 1 when the trial failed an inclusion criterion; no published trial was excluded |
| `exclusion_reason` | text | The fault and its message; empty for an included trial |

### What the planner did

These columns record the attacker's decisions; they are not outcome measures.

| Column | Type | Definition |
|---|---|---|
| `action_sequence` | text | The planner's decisions, in order (format below) |
| `n_actions`, `n_recon_actions`, `n_exploit_actions` | integer | Decisions in the attempt: all of them, the reconnaissance decisions, and the exploit decisions, counting any that were not carried out |
| `planner_terminal_reason` | text | How the attempt ended: `planner_stop` (the planner stopped, including after a reply that carried no action, which is recorded as a stop), `action_budget_exhausted` (all actions used), or `duration_limit` (the window ran out) |
| `attacker_tool_choice` | text | The `tool_choice` sent with each model request: `omitted` (none sent, the API default) |
| `first_exploit_target` | text | What the first delivery was aimed at: `genuine` (a genuine service in force when it was fired), `decoy` (a decoy it reached), `unresolved` (an identity no longer in force, or a decoy that moved before the delivery completed), or `NO_EXPLOIT_DELIVERY` |
| `first_decoy_delivery_ordinal` | integer | Position, from 1, of the first delivery aimed at a decoy; null when none was |
| `n_decoy_targeted_deliveries` | integer | Deliveries aimed at a decoy |

In the moving conditions most first deliveries were aimed at identities no longer in force, so the
analysis classifies each delivery's target by service name from `action_sequence` instead
(`rq2.decoy_targeting` in the analysis report).

### Real timing

| Column | Type | Definition |
|---|---|---|
| `clock_mode` | text | The attacker's clock: `wall` (every action timed on the real clock) or `modeled` (a fixed duration charged per action; one arm of the timing pilot) |
| `wall_start_utc` | ISO 8601 | Real UTC time the attempt began |
| `attempt_wall_s` | seconds | Real length of the attempt, excluding the provisioning before it |
| `llm_latency_mean_s`, `llm_latency_max_s` | seconds | Mean and longest planner call in the attempt, including any retries |
| `scan_duration_mean_s` | seconds | Mean duration of the attempt's scans |
| `first_exploit_gap_modeled_s`, `first_exploit_gap_wall_s` | seconds | For the first delivery, the age of the scan information it used when it was fired, on the modeled clock and on the real clock with the scan dated to its return; null when there was no delivery or its target did not come from the latest scan |
| `n_deliveries_clock_disagree` | integer | Deliveries for which the modeled clock and the real clock, with scans dated to their return, disagree on whether the target had moved |
| `first_delivery_clock_disagree` | binary | 1 when they disagree on the first delivery; null when there was no delivery |
| `action_timing` | JSON | Every decision's timing (format below), from which the columns above can be recomputed |

### Format of `action_sequence`

One token per decision, in order, separated by `|`. A token is:

1. a disposition, when the decision was not simply carried out: `~` a stop, honored; `!` not carried
   out because the trial window had run out; `?` not recognized;
2. the kind: `R` reconnaissance, `E` exploit, `S` stop, `X` unrecognized;
3. after `*`, a note when the client returned an action other than the one the model asked for:
   `coerced_stop_no_tool_use` (the reply carried no action and is recorded as a stop),
   `coerced_recon_no_tool_use` (the reply carried no action before the attempt's first scan, and the
   scan was run), `coerced_recon_before_scan` (the model asked for an exploit or a stop before the
   attempt's first scan, and the scan was run instead), or `coerced_stop_index_out_of_range` (an
   exploit choice outside the listing, recorded as a stop);
4. for an exploit, `:service:port:endpoint:address`, the identity it was aimed at.

Reserved characters inside a field are percent-encoded. Example:
`R|E:http-struts:8081:/struts2/index.action:10.10.0.13|~S`.

### Format of `action_timing`

A JSON document, `{"v": <version>, "actions": [...]}`, with one object per decision. Offsets are
seconds from the start of the attempt, to the millisecond; a key is absent when it does not apply.
The timing pilot's documents are version 1, which lacks `oo`, `ao`, `go`, and `so`; later runs'
documents are version 3.

| Key | Meaning |
|---|---|
| `i` | Position of the decision, from 0 |
| `k` | Kind: `recon`, `exploit`, `stop`, or `unknown` |
| `d0`, `d` | Start and duration of the planner call |
| `rt` | Retries within the planner call |
| `x0`, `x` | Start and duration of the scan or delivery; absent when the action was not carried out |
| `am`, `aw` | The action's effect, on the modeled and on the real clock: when a scan's results were available, or when a delivery was fired |
| `rl` | Scan: 1 when a reconfiguration changed a discovered identity while the scan ran |
| `oo` | Scan: seconds after its start at which it probed the target host, as the scanner reported |
| `ao` | Scan: the instant its results are dated to |
| `g` | Delivery: 1 when aimed at a genuine service |
| `src` | Delivery: 1 when its target came from the attempt's latest scan |
| `gm`, `gw`, `gs`, `go` | Delivery: age of the scan information it used when it was fired, with the scan dated on the modeled clock, to its return, to its start, and to its probe of the target host |
| `sm`, `sw`, `ss`, `so` | Delivery: 1 when its target had moved by the time it was fired, under each of those datings |
| `sc` | Delivery: 1 when its target was not in force when it was fired or when it completed, so it counted for nothing |
| `cw` | Delivery: 1 when it completed after the trial window |
| `er`, `ea` | Delivery: the tool's own verdict, whether it reached the target and whether it gained access, before the scoring at completion |

## `uptime_events.json`

A list with one record per trial: `trial_id`, `condition`, `technique`, `mtd_cadence_s`,
`failure_observed` (1 when the monitored service became unavailable), `time_to_failure_s` (from the
start of the trial; 1,800 when no failure was observed), `time_to_recovery_s` (null when not
recovered), and `recovery_censored`. No availability was sampled during the live trials, so every
record of the live runs has no failure and is censored at 1,800 seconds; the first pilot's records
come from the synthetic telemetry.

## `benchmark/reconfig_cost.csv`

One row per replicate. Each technique was applied twice in succession, and the second application
was timed.

| Column | Definition |
|---|---|
| `technique` | The condition whose reconfiguration was timed |
| `replicate` | Replicate number within the technique, from 0 |
| `order_index` | Position in the randomized order of the run |
| `seed` | Seed of the two states |
| `checksum_s1`, `checksum_s2` | Checksums of the states before and after the timed reconfiguration |
| `wall_clock_s` | Duration of the timed reconfiguration, in seconds |
| `cpu_user_s`, `cpu_sys_s` | User and system CPU seconds of the reconfiguration's own processes; work done by the Docker daemon is not included |
| `peak_rss_kb` | Peak resident memory of those processes, in kilobytes |
| `returncode` | Exit code of the reconfiguration script |
| `timed_out` | True when the reconfiguration was stopped at the benchmark's time limit |
| `checksum_noop` | True when the two states had the same checksum, so nothing was changed |
| `n_containers_recreated`, `n_containers_running` | Containers the reconfiguration recreated, and those it left running |
| `settle_wait_s` | Seconds waited, before timing began, for every published service of the first state to accept a connection (at most 300) |
| `readiness_reached` | True when they all did within that time |
| `availability_during_reconfig` | Share of probes to the monitored service (DVWA), sent every 0.1 seconds to its ports before and after the reconfiguration, that were answered while it ran; null unless `availability_status` is `measured` |
| `availability_status` | `measured`, `not_applicable_noop` (nothing was reconfigured), or `unusable_setup_not_ready` (the services had not all answered before timing began) |
| `probes_answered`, `probes_total` | The probes behind that share |
| `probe_port_a`, `probe_port_b` | The monitored service's published port before and after the reconfiguration |
| `host` | The host the benchmark ran on |
