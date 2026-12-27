"""Run-sheet writer: serialize TrialRow objects to the trial-level dataset.

The canonical column order is the field order of ``TrialRow``. Writers are deterministic:
identical rows produce byte-identical output. Supports CSV (analysis-friendly) and JSONL
(lossless, preserves nulls), plus a JSON schema dump (each dataset's ``schema.json``).

The reader accepts datasets written before a column existed; see ``OPTIONAL_ON_READ`` and
:func:`read_csv`.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, fields
from pathlib import Path

from measurement.models import ABSENT_ON_READ, TrialRow

# Canonical column order = TrialRow field declaration order.
TRIAL_COLUMNS: list[str] = [f.name for f in fields(TrialRow)]

# Columns a dataset CSV may omit, mapped to the value substituted when it does. Derived from
# the per-field ``ABSENT_ON_READ`` marker in ``measurement.models`` rather than listed by hand,
# so the substitute lives next to the field's type and default and only an explicit marker on
# a ``TrialRow`` field can widen the set. Marker values must be immutable: the same object is
# given to every row that omits the column.
OPTIONAL_ON_READ: dict[str, object] = {
    f.name: f.metadata[ABSENT_ON_READ] for f in fields(TrialRow) if ABSENT_ON_READ in f.metadata
}

# Columns whose absence still makes a CSV "not a run sheet".
REQUIRED_COLUMNS: list[str] = [c for c in TRIAL_COLUMNS if c not in OPTIONAL_ON_READ]


_FIELD_TYPES: dict[str, str] = {f.name: str(f.type) for f in fields(TrialRow)}
_TRUEISH = frozenset({"1", "true", "yes", "t", "y"})
_FALSEISH = frozenset({"0", "false", "no", "f", "n"})


def _parse_value(column: str, raw: str | None):
    """Coerce one CSV cell back to the column's declared ``TrialRow`` type.

    Mirrors :func:`_csv_value`, which renders ``None`` as ``""``: an empty cell becomes
    ``None`` for an optional field and the field's zero or empty value otherwise. Integer
    columns are parsed exactly (``int(raw)`` first) so a value above 2**53, such as a 64-bit
    ``randomization_seed``, survives the round trip; ``int(float(raw))`` would round it.
    """

    declared = _FIELD_TYPES[column]
    if raw is None or raw == "":
        if "None" in declared:
            return None
        return "" if declared.startswith("str") else 0
    if declared.startswith("str"):
        return raw
    text = raw.strip()
    if declared.startswith("int"):
        try:
            return int(text)
        except ValueError:
            pass
        lowered = text.lower()
        if lowered in _TRUEISH:  # ``excluded`` is semantically boolean (TrialMetadata.excluded)
            return 1
        if lowered in _FALSEISH:
            return 0
        return int(float(text))  # tolerate "3.0" written by a third-party tool
    if declared.startswith("float"):
        return float(text)
    return raw


def read_csv(path: str | Path) -> list[TrialRow]:
    """Read a written trial dataset CSV back into ``TrialRow`` objects.

    Every value the CSV records survives the read unchanged, and nothing absent from it is
    invented. For a CSV with the current header, ``write_csv(read_csv(p), q)`` reproduces
    ``p`` byte for byte, so a dataset can be re-analyzed without re-running a trial.

    A CSV written before some columns existed also reads (see :data:`OPTIONAL_ON_READ`), and
    writing it back widens it: its own columns stay unchanged and in order, and the absent
    ones are appended with their not-recorded values. The widened file has the current
    header, so a further round trip is byte-stable.

    An absent optional column takes its substitute from the field marker, not from
    :func:`_parse_value`, which would turn a missing cell into ``""`` or ``0``, values a
    recorded row can also hold.

    Raises ``ValueError`` when a required column is missing, so pointing a tool at the wrong
    CSV fails loudly instead of yielding malformed rows.
    """

    path = Path(path)
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        present = set(reader.fieldnames or [])
        missing = [c for c in REQUIRED_COLUMNS if c not in present]
        if missing:
            raise ValueError(f"{path}: not a run-sheet CSV; missing columns {missing}")
        # Computed once from the header: a column's absence is a property of the file, not of
        # a cell, so a present but empty cell keeps its own meaning.
        absent = {c: v for c, v in OPTIONAL_ON_READ.items() if c not in present}
        return [
            TrialRow(
                **{
                    c: (absent[c] if c in absent else _parse_value(c, rec.get(c)))
                    for c in TRIAL_COLUMNS
                }
            )
            for rec in reader
        ]


def row_to_dict(row: TrialRow) -> dict:
    """Ordered dict of a row (canonical column order)."""

    d = asdict(row)
    return {col: d[col] for col in TRIAL_COLUMNS}


def _csv_value(v: object) -> str:
    """Render a cell: None -> empty string; everything else via str()."""

    return "" if v is None else str(v)


def write_csv(rows: list[TrialRow], path: str | Path) -> Path:
    """Write rows to CSV with the canonical header. Returns the path."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(TRIAL_COLUMNS)
        for row in rows:
            d = row_to_dict(row)
            writer.writerow([_csv_value(d[col]) for col in TRIAL_COLUMNS])
    return path


def write_jsonl(rows: list[TrialRow], path: str | Path) -> Path:
    """Write rows to JSONL (one JSON object per line, nulls preserved)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row_to_dict(row), sort_keys=False) + "\n")
    return path


def _py_type_name(t: object) -> str:
    return getattr(t, "__name__", str(t))


def schema() -> dict:
    """Machine-readable schema: column -> declared type (for the data dictionary)."""

    return {"columns": [{"name": f.name, "type": _py_type_name(f.type)} for f in fields(TrialRow)]}


def write_schema(path: str | Path) -> Path:
    """Dump the schema to JSON."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema(), indent=2) + "\n", encoding="utf-8")
    return path
