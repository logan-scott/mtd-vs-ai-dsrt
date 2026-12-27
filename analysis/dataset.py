"""Load and prepare the trial-level dataset for analysis.

Builds one DataFrame from run-sheet rows or a written CSV, screens out the trials excluded a
priori, and adds the derived columns the analyses use (``defense``: static or mtd;
``service_availability_loss``).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from measurement.models import NOT_RECORDED, TrialRow
from measurement.run_sheet import TRIAL_COLUMNS, row_to_dict

STATIC = "static_baseline"

# The column that shows whether a dataset carries the planner action trace. Not
# ``action_sequence``: pandas reads a column of empty strings as all-NaN float64, so a recorded
# run in which every sequence was empty would look like a dataset without the trace. Every
# recorded row has a non-empty terminal reason, because each attempt ends exactly one way.
TRACE_ANCHOR = "planner_terminal_reason"


def action_trace_recorded(df: pd.DataFrame) -> bool:
    """True if the frame comes from a run that recorded the planner's action sequence.

    False when the anchor column is absent (a CSV without the trace, loaded with
    :func:`load_csv`) or holds only ``NOT_RECORDED`` (the same file read through
    :func:`measurement.run_sheet.read_csv`), so callers report a note instead of an all-zero
    trace summary.
    """

    if TRACE_ANCHOR not in df.columns or len(df) == 0:
        return False
    values = df[TRACE_ANCHOR].astype("string")
    return not bool((values.isna() | (values == NOT_RECORDED)).all())


# ``service_availability_impact`` stores availability retained (the proportion of legitimate
# requests answered validly within the timeout), so higher is better despite the name. The
# dataset column keeps its name; every cost-oriented use reads the derived loss instead.
AVAILABILITY_RETAINED = "service_availability_impact"
AVAILABILITY_LOSS = "service_availability_loss"


def availability_loss(df: pd.DataFrame) -> pd.Series:
    """Cost-oriented availability: ``1 - service_availability_impact`` (higher = worse)."""

    if AVAILABILITY_RETAINED not in df.columns:
        return pd.Series(float("nan"), index=df.index, dtype=float)
    return 1.0 - pd.to_numeric(df[AVAILABILITY_RETAINED], errors="coerce")


def to_dataframe(rows: list[TrialRow]) -> pd.DataFrame:
    """Build a trial-level DataFrame from run-sheet rows (canonical columns)."""

    df = pd.DataFrame([row_to_dict(r) for r in rows], columns=TRIAL_COLUMNS)
    return df


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a written trial dataset CSV (empty cells become NaN).

    ``float_precision="round_trip"`` reads floats back bit-identical to what
    ``run_sheet.write_csv`` wrote. Pandas' default parser can differ in the last ULP, so an
    analysis of the CSV would not exactly reproduce the in-memory run it came from.
    """

    return pd.read_csv(path, float_precision="round_trip")


def screen(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only included trials (a-priori exclusion screening)."""

    return df.loc[df["excluded"] == 0].copy()


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add the ``defense`` grouping column and the availability loss."""

    out = df.copy()
    out["defense"] = out["condition"].apply(lambda c: "static" if c == STATIC else "mtd")
    # Only when the source column exists: an all-NaN column would empty every complete-case
    # analysis that lists it.
    if AVAILABILITY_RETAINED in out.columns:
        out[AVAILABILITY_LOSS] = availability_loss(out)
    return out


def to_frame(rows_or_df) -> pd.DataFrame:
    """Normalize ``list[TrialRow] | DataFrame`` to an unscreened DataFrame.

    Shared by ``prepare`` and by ``analysis.exclusions`` and ``analysis.pipeline``, which need
    the unscreened frame to count what the screen removed. A DataFrame is returned as is;
    ``screen`` and ``add_derived`` copy, so the caller's frame is never mutated.
    """

    if isinstance(rows_or_df, pd.DataFrame):
        return rows_or_df
    return to_dataframe(list(rows_or_df))


def prepare(rows_or_df, *, screen_excluded: bool = True) -> pd.DataFrame:
    """One-call preparation: to DataFrame -> screen -> derive columns."""

    df = to_frame(rows_or_df)
    if screen_excluded and "excluded" in df.columns:
        df = screen(df)
    return add_derived(df)


def mtd_conditions(df: pd.DataFrame) -> list[str]:
    """The MTD technique categories present (excludes the static baseline)."""

    return [c for c in df["condition"].unique().tolist() if c != STATIC]
