"""Multiplicity control: Benjamini-Hochberg within each research question, and Holm."""

from __future__ import annotations

import numpy as np
from statsmodels.stats.multitest import multipletests


def benjamini_hochberg(pvalues: dict[str, float], alpha: float = 0.05) -> dict:
    """Apply BH-FDR to a name->p-value mapping.

    Returns name -> {p, p_adj, reject}. p-values that are None/NaN are passed
    through untouched (excluded from the correction).
    """

    names = [k for k, v in pvalues.items() if v is not None and v == v]  # drop None/NaN
    if not names:
        return {k: {"p": v, "p_adj": None, "reject": None} for k, v in pvalues.items()}

    ps = [pvalues[k] for k in names]
    reject, p_adj, _, _ = multipletests(ps, alpha=alpha, method="fdr_bh")
    out = {
        name: {"p": float(pvalues[name]), "p_adj": float(padj), "reject": bool(rej)}
        for name, padj, rej in zip(names, p_adj, reject, strict=True)
    }
    for k, v in pvalues.items():
        if k not in out:
            out[k] = {"p": v, "p_adj": None, "reject": None}
    return out


def holm(pvalues: dict[str, float | None]) -> dict[str, float]:
    """Holm step-down adjusted p-values (strong FWER control) for a name->p mapping.

    Members whose p is None or not finite were not tested: they are left out of the family
    and out of the result (counting a NaN would inflate every other adjusted p).
    """

    finite = {k: float(v) for k, v in pvalues.items() if v is not None and np.isfinite(v)}
    items = sorted(finite.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * float(p)))
        adj[name] = running
    return adj


def bh_adjust(pvalues: list[float], family_size: int) -> list[float]:
    """BH-adjusted p-values for ``pvalues`` against a family of ``family_size``.

    ``family_size`` (m) may exceed ``len(pvalues)`` (k) when some members of the planned
    family produced no p-value. The adjustment is
    ``p_adj_(i) = min(1, min_{j>=i} m * p_(j) / j)``: ordinary BH with the denominator fixed
    at the declared family size rather than at the number of tests that could be run.

    ``multipletests(..., method="fdr_bh")`` is not reused because it clips at 1.0 after the
    running minimum, so rescaling its output by m/k is exact only when nothing was clipped.
    This follows statsmodels' arithmetic (``p / ecdf`` with ``ecdf = arange(1, k+1)/k``), so
    at ``m == k`` it is bit-identical to the library.
    """

    ps = np.asarray(pvalues, dtype=float)
    k = ps.size
    if k == 0:
        return []
    order = np.argsort(ps, kind="stable")
    ordered = ps[order]
    ecdf = np.arange(1, k + 1) / float(k)
    raw = ordered / ecdf * (float(family_size) / float(k))
    adj = np.minimum.accumulate(raw[::-1])[::-1]
    out = np.empty(k, dtype=float)
    out[order] = np.minimum(adj, 1.0)
    return [float(x) for x in out]


def bh_family(
    pvalues: dict[str, float | None],
    *,
    alpha: float = 0.05,
    skipped: dict[str, dict] | None = None,
    family_size: int | None = None,
) -> dict:
    """BH over a planned family, with untestable members accounted for.

    ``pvalues`` maps every outcome in the family to its p-value, or to ``None``/NaN when no
    test was run; ``skipped`` gives the reason for members already known to be untestable.

    The denominator is the planned family size (``family_size``, default ``len(pvalues)``),
    not the number of tests that could be run. Shrinking m after seeing which outcomes
    degenerated would make every remaining test more significant on data-dependent grounds.
    Keeping an untestable member is conservative: it can never be rejected, so FDR control
    holds at the price of slightly larger adjusted p-values.

    A skipped outcome is left out of ``tests`` and named in ``skipped``. It is never reported
    with ``reject: null``, which would read as tested and inconclusive, and never dropped
    silently, which would hide a deviation from the analysis plan. ``n_planned`` records the
    family size and ``bh_denominator`` the m used, so the arithmetic can be checked.

    ``benjamini_hochberg`` stays a plain implementation of the procedure for callers whose
    p-values are all real floats (``rq2._binary``, ``rq4``); family membership is decided here.
    """

    skipped_out = {k: dict(v) for k, v in (skipped or {}).items()}
    usable: dict[str, float] = {}
    for name, p in pvalues.items():
        if name in skipped_out:
            continue
        if p is None or p != p:
            skipped_out[name] = {
                "reason": "p_unavailable",
                "detail": "the primary model produced no p-value for this outcome",
            }
        else:
            usable[name] = float(p)

    m = int(family_size) if family_size is not None else len(pvalues)
    m = max(m, len(usable))
    names = list(usable)
    adj = bh_adjust([usable[n] for n in names], m)
    tests = {
        n: {"p": usable[n], "p_adj": a, "reject": bool(a <= alpha)}
        for n, a in zip(names, adj, strict=True)
    }
    return {
        "method": "benjamini_hochberg",
        "alpha": float(alpha),
        "n_planned": len(pvalues),
        "n_tests": len(tests),
        "bh_denominator": m,
        "denominator_basis": (
            "pre-registered family size (untestable outcomes are retained in the "
            "denominator, so the correction never loosens in response to the data)"
        ),
        "tests": tests,
        "skipped": dict(sorted(skipped_out.items())),
    }
