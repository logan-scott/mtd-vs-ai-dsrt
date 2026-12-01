"""ICC(2,1) and agreement from the repeatability runs across conditions, and the check over time.

Usage, from the repository root in the analysis environment (``.venv-analysis``; needs pingouin
and statsmodels from ``requirements-analysis.lock``):

    python scripts/repeatability_icc.py docs/results/repeatability_conditions \
        --original docs/results/full/repeatability.csv \
        --confirmatory docs/results/full/trial_dataset.csv

Reads ``repeatability_conditions.csv`` (written by ``scripts/repeatability_conditions.py``) and,
with ``--original``, the confirmatory run's ``repeatability.csv``. Writes ``icc_report.json``
next to the input (or to ``--out``) and prints the same figures.

- Continuous outcomes: ICC(2,1), two-way random effects, absolute agreement, single measurement,
  through ``analysis.reliability.icc2``. The targets are the six configurations and the raters
  are the occasions (occasion ``i`` carries the same seed in every configuration). Only occasions
  measured in every configuration enter, so the layout stays complete. Attack-path churn compares
  an attempt with the one before it, so it is undefined for single-attempt trials and is not
  estimated.
- Compromise (exploitation success): percent agreement between occasions within a configuration
  and Fleiss' kappa across the occasions.
- Over time (``--original``): the static-baseline trials against the confirmatory run's
  repeatability trials, which used the same seeds. Reports each outcome at both times, the
  difference in means with a Welch 95% interval, and whether the recorded configuration
  checksum, prompt hash, model, temperature, cadence and tool versions match.
- ``--confirmatory trial_dataset.csv`` (optional): the same coefficients from the confirmatory
  run's first attempts, round by round, as a cross-check.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from analysis.reliability import icc2  # noqa: E402

CONTINUOUS = ["time_to_compromise_s", "time_to_first_valid_exploit_s", "recon_accuracy_f1"]
BINARY = "exploitation_success"
IDENTITY_COLUMNS = [
    "testbed_config_checksum",
    "system_prompt_hash",
    "vuln_profile_version",
    "attacker_model_version",
    "temperature",
    "mtd_cadence_s",
    "tooling_versions",
]
TIMING_COLUMNS = ["scan_duration_mean_s", "llm_latency_mean_s", "attempt_wall_s"]


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _clean(value):
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else round(float(value), 4)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "excluded" in df.columns:
        df = df[_num(df["excluded"]).fillna(0) == 0]
    df = df.copy()
    df["occasion"] = df["sequence_id"].astype(str).str.extract(r"s(\d+)$")[0].astype(int)
    return df


def complete_occasions(df: pd.DataFrame) -> pd.DataFrame:
    n_conditions = df["condition"].nunique()
    per_occasion = df.groupby("occasion")["condition"].nunique()
    keep = per_occasion[per_occasion == n_conditions].index
    return df[df["occasion"].isin(keep)]


def describe(values: pd.Series) -> dict:
    v = _num(values).dropna()
    if not len(v):
        return {"n": 0}
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
        "min": float(v.min()),
        "median": float(v.median()),
        "max": float(v.max()),
    }


def by_condition(df: pd.DataFrame) -> dict:
    out = {}
    for condition, d in df.groupby("condition"):
        comp = _num(d[BINARY])
        out[condition] = {
            "n": int(len(d)),
            "compromised": int(comp.sum()),
            "compromise_rate": float(comp.mean()),
            **{col: describe(d[col]) for col in CONTINUOUS},
            **{col: describe(d[col]) for col in TIMING_COLUMNS if col in d.columns},
        }
    return out


def binary_agreement(df: pd.DataFrame) -> dict:
    from statsmodels.stats.inter_rater import fleiss_kappa

    table = (
        df.assign(y=_num(df[BINARY]).astype(int))
        .groupby("condition")["y"]
        .agg(ones="sum", n="count")
    )
    table["zeros"] = table["n"] - table["ones"]
    k = table["n"]
    pairs = k * (k - 1)
    agree = (table["ones"] * (table["ones"] - 1) + table["zeros"] * (table["zeros"] - 1)) / pairs
    counts = table[["zeros", "ones"]].to_numpy()
    if (counts.sum(axis=0) == 0).any():
        kappa = None
        note = "one outcome only across all trials: kappa undefined"
    else:
        kappa = float(fleiss_kappa(counts, method="fleiss"))
        note = None
    return {
        "outcome": BINARY,
        "percent_agreement": float(agree.mean()),
        "percent_agreement_by_condition": {c: float(a) for c, a in agree.items()},
        "fleiss_kappa": kappa,
        "note": note,
    }


def icc_block(df: pd.DataFrame) -> dict:
    out = {}
    for col in CONTINUOUS:
        long_df = df[["condition", "occasion"]].assign(y=_num(df[col]))
        out[col] = icc2(long_df, targets="condition", raters="occasion", ratings="y")
    out["attack_path_churn"] = {
        "note": "undefined for single-attempt trials (it compares an attempt with the one before it)"
    }
    return out


def welch(a: pd.Series, b: pd.Series) -> dict:
    a = _num(a).dropna()
    b = _num(b).dropna()
    if len(a) < 2 or len(b) < 2:
        return {"note": "too few values"}
    diff = float(b.mean() - a.mean())
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return {"difference": diff, "note": "no variation at either time"}
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    t = stats.t.ppf(0.975, dof)
    p = float(2 * stats.t.sf(abs(diff / se), dof))
    return {"difference": diff, "ci95": [diff - t * se, diff + t * se], "df": dof, "p": p}


def over_time(new: pd.DataFrame, original: pd.DataFrame) -> dict:
    now = new[new["condition"] == "static_baseline"]
    then = original[original["condition"] == "static_baseline"]
    out: dict = {
        "original": {"n": int(len(then)), "compromised": int(_num(then[BINARY]).sum())},
        "repeat": {"n": int(len(now)), "compromised": int(_num(now[BINARY]).sum())},
        "same_seeds": sorted(then["occasion"]) == sorted(now["occasion"]),
        "original_dates_utc": (
            [str(then["wall_start_utc"].min()), str(then["wall_start_utc"].max())]
            if "wall_start_utc" in then.columns
            else None
        ),
        "repeat_dates_utc": (
            [str(now["wall_start_utc"].min()), str(now["wall_start_utc"].max())]
            if "wall_start_utc" in now.columns
            else None
        ),
    }
    for col in CONTINUOUS + [c for c in TIMING_COLUMNS if c in now.columns]:
        out[col] = {
            "original": describe(then[col]),
            "repeat": describe(now[col]),
            "repeat_minus_original": welch(then[col], now[col]),
        }
    identity = {}
    for col in IDENTITY_COLUMNS:
        if col in now.columns and col in then.columns:
            a = sorted(set(then[col].astype(str)))
            b = sorted(set(now[col].astype(str)))
            identity[col] = {"match": a == b, "original": a, "repeat": b}
    out["recorded_configuration"] = identity
    return out


def confirmatory_cross_check(path: Path) -> dict:
    df = pd.read_csv(path)
    first = df[_num(df["attempt_index"]) == 0].copy()
    if "excluded" in first.columns:
        first = first[_num(first["excluded"]).fillna(0) == 0]
    first["occasion"] = first["sequence_id"].astype(str).str.extract(r"s(\d+)$")[0].astype(int)
    first = complete_occasions(first)
    return {
        "source": str(path),
        "n_rounds": int(first["occasion"].nunique()),
        "icc": icc_block(first),
        "compromise_agreement": binary_agreement(first),
    }


def print_report(report: dict) -> None:
    print(
        f"trials: {report['n_trials']}  configurations: {report['n_configurations']}  "
        f"occasions used: {report['n_occasions_used']}"
    )
    print("\nby configuration (compromised / n, mean TTC, mean recon accuracy)")
    for condition, d in report["by_condition"].items():
        ttc = d["time_to_compromise_s"].get("mean")
        recon = d["recon_accuracy_f1"].get("mean")
        print(
            f"  {condition:24s} {d['compromised']:2d}/{d['n']:<2d}  TTC {ttc:8.1f} s  recon {recon:.3f}"
        )
    print("\nICC(2,1), configurations x occasions")
    for col, res in report["icc"].items():
        if "ICC2_1" in res:
            lo, hi = res["ci95"]
            print(
                f"  {col:32s} {res['ICC2_1']:.3f}  95% CI [{lo:.2f}, {hi:.2f}]  {res['interpretation']}"
            )
        else:
            print(f"  {col:32s} {res.get('note')}")
    agree = report["compromise_agreement"]
    kappa = agree["fleiss_kappa"]
    print(
        f"\ncompromise: percent agreement {agree['percent_agreement']:.3f}  "
        f"Fleiss' kappa {kappa if kappa is None else round(kappa, 3)}"
    )
    if "over_time" in report:
        ot = report["over_time"]
        print(
            f"\nover time, static baseline: original {ot['original']['compromised']}/"
            f"{ot['original']['n']} compromised, repeat {ot['repeat']['compromised']}/"
            f"{ot['repeat']['n']}; same seeds {ot['same_seeds']}"
        )
        for col in CONTINUOUS + TIMING_COLUMNS:
            if col not in ot:
                continue
            o, r, w = ot[col]["original"], ot[col]["repeat"], ot[col]["repeat_minus_original"]
            if not o.get("n") or not r.get("n"):
                continue
            ci = w.get("ci95")
            ci_txt = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else w.get("note", "")
            print(
                f"  {col:32s} {o['mean']:.3f} (SD {o['sd']:.3f}) -> {r['mean']:.3f} "
                f"(SD {r['sd']:.3f})  diff {w.get('difference', 0):.3f} {ci_txt}"
            )
        for col, v in ot["recorded_configuration"].items():
            print(f"  {col:32s} match {v['match']}")
    if "confirmatory_first_attempts" in report:
        cc = report["confirmatory_first_attempts"]
        print(f"\ncross-check, confirmatory first attempts ({cc['n_rounds']} rounds)")
        for col, res in cc["icc"].items():
            if "ICC2_1" in res:
                lo, hi = res["ci95"]
                print(f"  {col:32s} {res['ICC2_1']:.3f}  95% CI [{lo:.2f}, {hi:.2f}]")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", help="the repeatability_conditions output folder")
    parser.add_argument("--original", default=None, help="the confirmatory run's repeatability.csv")
    parser.add_argument(
        "--confirmatory", default=None, help="the confirmatory run's trial_dataset.csv"
    )
    parser.add_argument(
        "--out", default=None, help="report path (default: <data_dir>/icc_report.json)"
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    df = load(data_dir / "repeatability_conditions.csv")
    used = complete_occasions(df)
    report: dict = {
        "source": str(data_dir / "repeatability_conditions.csv"),
        "n_trials": int(len(df)),
        "n_configurations": int(df["condition"].nunique()),
        "n_occasions_used": int(used["occasion"].nunique()),
        "occasions_dropped": sorted(set(df["occasion"]) - set(used["occasion"])),
        "by_condition": by_condition(df),
        "icc": icc_block(used),
        "compromise_agreement": binary_agreement(used),
        "constant_outcomes": [
            col for col in ("exploit_success", BINARY) if _num(df[col]).nunique() == 1
        ],
    }
    meta_path = data_dir / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sessions = meta.get("sessions", [])
        report["run"] = {
            "complete": meta.get("complete"),
            "config_fingerprint": meta.get("config_fingerprint"),
            "sessions": [
                {
                    "started_utc": s.get("started_utc"),
                    "finished_utc": s.get("finished_utc"),
                    "git_commit": (s.get("code") or {}).get("git_commit"),
                    "served_models": (s.get("usage") or {}).get("served_models"),
                    "llm_calls": (s.get("usage") or {}).get("llm_calls"),
                    "estimated_cost_usd": s.get("estimated_cost_usd"),
                    "faults": len(s.get("faults", [])),
                }
                for s in sessions
            ],
        }
    if args.original:
        report["over_time"] = over_time(df, load(Path(args.original)))
    if args.confirmatory:
        report["confirmatory_first_attempts"] = confirmatory_cross_check(Path(args.confirmatory))

    out = Path(args.out) if args.out else data_dir / "icc_report.json"
    out.write_text(json.dumps(_clean(report), indent=2) + "\n", encoding="utf-8")
    print_report(report)
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
