"""Load a gitignored ``.secrets`` file of ``KEY=VALUE`` lines into ``os.environ``.

The tool reads keys such as ``ANTHROPIC_API_KEY`` from the environment, so nothing has to be
exported in the shell. A variable already set in the environment takes precedence over the file.
Blank lines, ``#`` comments, surrounding quotes and a leading ``export`` are handled, and a
missing file is a no-op.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_PATH = ".secrets"


def load_secrets(path: str | os.PathLike = DEFAULT_PATH, *, override: bool = False) -> list[str]:
    """Load ``KEY=VALUE`` pairs from ``path`` into ``os.environ``; return the keys applied.

    Existing environment variables are kept unless ``override=True``.
    """

    p = Path(path)
    if not p.is_file():
        return []
    applied: list[str] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
            applied.append(key)
    return applied
