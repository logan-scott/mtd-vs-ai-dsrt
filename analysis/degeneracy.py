"""Variance screening and numerical-health diagnostics for the analysis layer.

``statsmodels`` still fits a model to an outcome that does not vary, and the result depends on
the numerical stack: on a constant column, round-off coefficients over round-off standard
errors give ``p = 0.0`` under one build, and huge standard errors give ``p = 1.0`` under
another. Both come from a random intercept that collapses on an outcome constant within
groups. Every routing signal here therefore keys on the data (the outcome column's own variance
structure), which does not change with the linear-algebra stack, never on a fitted symptom such
as an implausibly large standard error. No signal, routing or advisory, reads the magnitude of
a model's own p-value: that would select the estimator on its p-value, and in one direction
only (a large p could promote a different test; a small p never could).

Two screens answer different questions:

1. Pooled variance screen (``variance_profile``, ``zero_variance_skip``, ``is_constant``):
   does this outcome vary at all? If not, no model is fit, no test is performed, and the skip
   is recorded. The RQ estimators call it before handing a column to ``statsmodels``.
2. Fit-conditioning screen (``lmm_degeneracy``): given that the outcome varies, is the fitted
   random-intercept LMM numerically trustworthy? An outcome exactly constant within a level of
   the fixed factor leaves the model unidentified there: both variance components are zero,
   the REML profile is maximized on the boundary ``sigma_b^2 = 0``, and the fixed-effect
   covariance comes from a numerically singular Hessian, so the EMMean standard errors, the
   pairwise contrasts and the omnibus Wald test are not estimates.

The screens apply in this order and cannot both fire, because a pooled-constant outcome returns
from ``variance_profile`` before the within-group pass. The status column is the
``variance_profile`` status:

===  ====================================  ========================  ===========================
#    predicate                             status                    action
===  ====================================  ========================  ===========================
0    column absent                         ``missing``               skip the model and the test
1    fewer than two finite values          ``insufficient_data``     skip the model and the test
2    ``ptp(pooled) <= tol``                ``constant``              skip the model and the test
3    some group has ``ptp(group) <= tol``  ``some_groups_constant``  hand to ``lmm_degeneracy``
4    otherwise                             ``ok``                    normal path
===  ====================================  ========================  ===========================

Status 3 alone is no reason to discard a result: ``exploitation_success`` can carry it, but it
is analyzed with a logit GLMM, not an LMM, and ``lmm_degeneracy`` is not applied to it.

Tolerances
----------
The pooled screen calls an outcome constant when ``ptp(x) <= max(ATOL, RTOL * max(|x|, 1))``
with ``RTOL = 1e-9`` and ``ATOL = 1e-12``. RTOL sits about six orders of magnitude above
double-precision round-off (2.2e-16 relative) and far below any genuine between-condition
difference in the declared outcomes. ``max(|x|)`` is a faithful scale only for ratio-scaled
outcomes with a meaningful zero, which every declared outcome is (elapsed seconds, percentages,
F1 ratios, counts, z-scores). Do not apply the screen to an offset-scaled column such as an
epoch timestamp, where a real 0.5 s spread on a 1e9 base would fall inside the tolerance.

The fit-conditioning thresholds are justified one by one in ``LMM_DEGENERACY_THRESHOLDS``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Screen 1: pooled variance ("is this outcome estimable at all?")
# --------------------------------------------------------------------------- #

# Tolerance relative to the outcome's own scale (see the module docstring). ``tolerance``
# floors the scale at 1, which protects outcomes whose scale is below 1 (proportions, F1
# ratios); ATOL is an absolute floor beneath that.
ZERO_VARIANCE_RTOL = 1e-9
ZERO_VARIANCE_ATOL = 1e-12


def _values(series) -> np.ndarray:
    """Finite numeric values of ``series`` as a float array (non-numeric -> dropped)."""

    v = pd.to_numeric(pd.Series(series), errors="coerce").to_numpy(dtype=float)
    return v[np.isfinite(v)]


def tolerance(values) -> float:
    """Scale-relative tolerance below which a range counts as zero.

    ``values`` supplies the scale. Non-finite entries are ignored rather than
    propagated, so a single NaN cannot silently disable the screen.
    """

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)] if v.size else v
    scale = float(np.max(np.abs(v))) if v.size else 1.0
    if not np.isfinite(scale):
        scale = 1.0
    return max(ZERO_VARIANCE_ATOL, ZERO_VARIANCE_RTOL * max(scale, 1.0))


def is_constant(series) -> bool:
    """True when ``series`` has no resolvable variance (fewer than 2 values counts)."""

    v = _values(series)
    if v.size < 2:
        return True
    return bool(float(np.ptp(v)) <= tolerance(v))


def variance_profile(
    d: pd.DataFrame,
    outcome: str,
    groupcol: str | None = "condition",
    *,
    label: str | None = None,
) -> dict:
    """Describe an outcome's variance; ``status`` is its row in the module's decision table."""

    name = label or outcome
    if outcome not in d.columns:
        return {"outcome": name, "status": "missing"}
    v = _values(d[outcome])
    tol = tolerance(v)
    prof: dict = {
        "outcome": name,
        "n": int(v.size),
        "tolerance": float(tol),
        "pooled_mean": float(np.mean(v)) if v.size else None,
        "pooled_range": float(np.ptp(v)) if v.size else None,
        "pooled_sd": float(np.std(v, ddof=1)) if v.size > 1 else None,
    }
    if v.size < 2:
        prof["status"] = "insufficient_data"
        return prof
    if float(np.ptp(v)) <= tol:
        prof["status"] = "constant"
        return prof
    if not groupcol or groupcol not in d.columns:
        prof["status"] = "ok"
        return prof

    within: dict[str, float] = {}
    means: list[float] = []
    for key, g in d.groupby(groupcol, observed=True):
        gv = _values(g[outcome])
        if gv.size == 0:
            continue
        within[str(key)] = float(np.ptp(gv))
        means.append(float(np.mean(gv)))
    const_groups = sorted(k for k, r in within.items() if r <= tol)
    prof.update(
        group=groupcol,
        n_groups=len(within),
        within_group_range=within,
        constant_groups=const_groups,
        between_group_mean_range=(float(np.ptp(np.asarray(means))) if means else None),
        status="some_groups_constant" if const_groups else "ok",
    )
    return prof


def zero_variance_skip(
    d: pd.DataFrame,
    outcome: str,
    groupcol: str | None = "condition",
    *,
    label: str | None = None,
) -> dict | None:
    """Skip payload for a non-estimable outcome, or ``None`` when it is estimable.

    Like the rest of the analysis layer it returns a ``note`` instead of raising. ``skipped``
    and ``skipped_reason`` carry the same fact in machine-readable form, so the FDR layer can
    tell "not tested" from "tested and null" without parsing prose.
    """

    prof = variance_profile(d, outcome, groupcol, label=label)
    name = prof["outcome"]
    status = prof["status"]
    if status == "missing":
        return {
            "note": f"{name} is not present in the analyzed dataset; no model was fit",
            "skipped": True,
            "skipped_reason": "outcome_missing",
            "variance_profile": prof,
        }
    if status == "insufficient_data":
        return {
            "note": f"{name} has fewer than two non-missing values; no model was fit",
            "skipped": True,
            "skipped_reason": "insufficient_data",
            "variance_profile": prof,
        }
    if status == "constant":
        return {
            "note": (
                f"{name} is constant across all analyzed trials "
                f"(range {prof['pooled_range']:.3g} <= tolerance {prof['tolerance']:.3g}); "
                "no model was fit and no test was performed"
            ),
            "skipped": True,
            "skipped_reason": "zero_variance",
            "variance_profile": prof,
        }
    return None


# --------------------------------------------------------------------------- #
# Screen 2: fit conditioning ("is this fitted LMM numerically trustworthy?")
# --------------------------------------------------------------------------- #

LMM_DEGENERACY_THRESHOLDS: dict[str, float] = {
    # Routes. A level whose SD is below this fraction of the outcome's own SD is treated as
    # exactly constant. Scale-free (a ratio of two SDs in the same units). In the main study's
    # data the smallest nonzero level SD ratio is orders of magnitude above it, while the
    # levels that trigger it sit at exactly 0.
    "zero_level_sd_over_sd": 1e-9,
    # Routes. For y_ij = mu_l + b_i + e_ij, the EMMean of a level supported by k >= 1
    # clusters of size m has Var = (sigma_b^2 + sigma_e^2/m)/k, which is at most
    # sigma_b^2 + sigma_e^2 <= Var(y). So SE(emmean) <= SD(y) is a hard algebraic ceiling for
    # an identified marginal mean; 10x is slack for unbalanced or covariate-adjusted designs.
    # This independent signal also catches the huge-SE form of the degeneracy; it is not
    # sufficient alone, because the tiny-SE form is invisible to it.
    "max_emmean_se_over_sd": 10.0,
    # Advisory only; never routes. Random-intercept variance as a fraction of Var(y). It does
    # not discriminate (a healthy outcome can sit below a degenerate one), so it is reported
    # for the reader and drives no decision.
    "re_var_boundary_over_var": 1e-6,
}

_REASON_TEXT = {
    "outcome_constant": (
        "the outcome has no variance anywhere in the analysis subset, so there is no "
        "between-group contrast to estimate"
    ),
    "zero_within_level_variance": (
        "at least one level of the fixed factor has exactly zero variance in this outcome, "
        "which leaves the cluster random intercept unidentified in that stratum and makes "
        "the fixed-effect covariance (EMMean SEs, contrasts, Wald omnibus) untrustworthy"
    ),
    "lmm_failed": "the mixed model or its EMMeans/contrast step raised",
    "lmm_not_converged": "the mixed-model optimizer reported non-convergence",
    "nonfinite_emmeans": (
        "at least one estimated marginal mean or its standard error is non-finite"
    ),
    "omnibus_unavailable": "the Wald omnibus for the factor could not be formed",
    "emmean_se_implausible": (
        "an EMMean standard error exceeds the outcome's own standard deviation by more "
        "than the allowed factor, which is impossible for an identified marginal mean"
    ),
}

_ADVISORY_TEXT = {
    "random_intercept_at_boundary": (
        "the estimated random-intercept variance is at the optimizer's zero boundary "
        "relative to the outcome's variance; diagnostic only -- a genuinely zero ICC is "
        "benign (the model reduces to OLS) and several healthy outcomes in this study "
        "sit here, so this signal never routes on its own"
    ),
}

_NOTE_DEGENERATE = (
    "degenerate=true means the clustered linear mixed model is not numerically "
    "trustworthy for this outcome; the fit is retained verbatim for audit but the "
    "result to cite is <rq>.<outcome>.reported_result. No signal in this dict -- "
    "routing or advisory -- reads the magnitude of the model's own p-value; the "
    "routing decision is a function of the data and of the fit's numerical health only."
)
_NOTE_HEALTHY = (
    "no degeneracy signal fired; the clustered LMM is the reported result. No signal "
    "in this dict -- routing or advisory -- reads the magnitude of the model's own "
    "p-value; the routing decision is a function of the data and of the fit's "
    "numerical health only."
)


def _finite(x) -> bool:
    """True for a real, finite int/float (bools and None excluded)."""

    if isinstance(x, bool) or x is None:
        return False
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _level_stats(values, groups, tol_rel: float) -> tuple[dict, list[str], dict]:
    """Per-level n / SD / mean from the raw data, plus the zero-variance level list."""

    try:
        frame = pd.DataFrame(
            {
                "_y": pd.to_numeric(pd.Series(list(values)), errors="coerce"),
                "_g": pd.Series(list(groups)).astype("object"),
            }
        ).dropna()
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        return {}, [], {}
    if frame.empty:
        return {}, [], {}
    sd_all = float(frame["_y"].std(ddof=1)) if len(frame) > 1 else 0.0
    if not math.isfinite(sd_all):
        sd_all = 0.0
    cutoff = tol_rel * sd_all
    per_level: dict = {}
    zero_levels: list[str] = []
    means: dict = {}
    for lvl, g in frame.groupby("_g", observed=True):
        sd = float(g["_y"].std(ddof=1)) if len(g) > 1 else 0.0
        if not math.isfinite(sd):
            sd = 0.0
        key = str(lvl)
        per_level[key] = {"n": int(len(g)), "sd": sd, "mean": float(g["_y"].mean())}
        means[key] = float(g["_y"].mean())
        if len(g) >= 2 and sd_all > 0.0 and sd <= cutoff:
            zero_levels.append(key)
    return per_level, sorted(zero_levels), means


def lmm_degeneracy(res: dict, values, groups=None, thresholds: dict | None = None) -> dict:
    """Score a ``lmm_continuous``/``emmeans_pairwise`` result dict for degeneracy.

    ``res`` is the partially built per-outcome dict (may carry ``note``,
    ``emmeans_note``, ``converged``, ``random_intercept_var``, ``residual_var``,
    ``emmeans``, ``omnibus_wald``). ``values`` is the raw outcome column and
    ``groups`` the aligned fixed-factor column for the same analysis subset.

    The routing signals are ``outcome_constant`` and ``zero_within_level_variance`` (functions
    of the data, so invariant to the linear-algebra stack), plus the fit-health signals
    ``lmm_failed``, ``lmm_not_converged``, ``nonfinite_emmeans``, ``omnibus_unavailable`` and
    ``emmean_se_implausible``. Only the finiteness of the omnibus p is read, never its
    magnitude. Returns a JSON-serializable diagnostics dict and never raises.
    """

    th = {**LMM_DEGENERACY_THRESHOLDS, **(thresholds or {})}
    res = res or {}
    try:
        s = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna()
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        s = pd.Series(dtype=float)
    n = int(len(s))
    sd = float(s.std(ddof=1)) if n > 1 else 0.0
    if not math.isfinite(sd):
        sd = 0.0

    reasons: list[str] = []
    advisory: list[str] = []
    diag: dict = {"n": n, "outcome_sd": sd, "thresholds": th}

    # --- data-side signals (version-stable; these are the routing signals) --- #
    if n < 2 or sd == 0.0 or int(s.nunique()) < 2:
        reasons.append("outcome_constant")

    level_stats, zero_levels, obs_means = ({}, [], {})
    if groups is not None:
        level_stats, zero_levels, obs_means = _level_stats(
            values, groups, float(th["zero_level_sd_over_sd"])
        )
    diag["level_stats"] = level_stats
    diag["zero_variance_levels"] = zero_levels
    # Computed from the data, not the fit, so the corroborating evidence does not come from the
    # model being judged. The fit's own spread is reported separately with a ``_fit`` suffix.
    diag["observed_group_means"] = obs_means
    if len(obs_means) > 1:
        spread = float(max(obs_means.values()) - min(obs_means.values()))
        diag["observed_spread"] = spread
        diag["observed_spread_over_sd"] = (spread / sd) if sd > 0 else None
    else:
        diag["observed_spread"] = None
        diag["observed_spread_over_sd"] = None
    if zero_levels:
        reasons.append("zero_within_level_variance")

    # --- fit-health signals -------------------------------------------------- #
    err = res.get("note") or res.get("emmeans_note")
    if err:
        diag["error"] = str(err)
        reasons.append("lmm_failed")

    conv = res.get("converged")
    diag["converged"] = conv
    if conv is False:
        reasons.append("lmm_not_converged")

    re_var, resid = res.get("random_intercept_var"), res.get("residual_var")
    icc = None
    # ICC is the random intercept's share of the outcome's variance; it is undefined
    # (not zero) when the outcome has no variance, so do not report a ratio there.
    if sd > 0 and _finite(re_var) and _finite(resid):
        total = float(re_var) + float(resid)
        icc = float(re_var) / total if total > 0 else None
    diag["random_intercept_var"] = re_var if _finite(re_var) else None
    diag["residual_var"] = resid if _finite(resid) else None
    diag["icc_hat"] = icc
    re_ratio = (float(re_var) / (sd * sd)) if (_finite(re_var) and sd > 0) else None
    diag["re_var_over_outcome_var"] = re_ratio
    if re_ratio is not None and re_ratio < th["re_var_boundary_over_var"]:
        advisory.append("random_intercept_at_boundary")

    emm = res.get("emmeans") or {}
    ses = [v.get("se") for v in emm.values() if isinstance(v, dict)]
    mus = [v.get("emmean") for v in emm.values() if isinstance(v, dict)]
    fin_ses = [float(x) for x in ses if _finite(x)]
    fin_mus = [float(x) for x in mus if _finite(x)]
    if emm and (len(fin_ses) < len(ses) or len(fin_mus) < len(mus)):
        reasons.append("nonfinite_emmeans")

    max_se = max(fin_ses) if fin_ses else None
    fit_spread = (max(fin_mus) - min(fin_mus)) if len(fin_mus) > 1 else None
    diag["max_emmean_se"] = max_se
    diag["emmean_spread_fit"] = fit_spread
    diag["emmean_spread_over_sd_fit"] = (
        (fit_spread / sd) if (fit_spread is not None and sd > 0) else None
    )

    ratio = (max_se / sd) if (max_se is not None and sd > 0) else None
    diag["max_emmean_se_over_sd"] = ratio
    if ratio is not None and ratio > th["max_emmean_se_over_sd"]:
        reasons.append("emmean_se_implausible")

    omni_p = (res.get("omnibus_wald") or {}).get("p")
    diag["omnibus_p_finite"] = bool(_finite(omni_p))
    # Only the finiteness of the omnibus p is read, never its magnitude. When the LMM itself
    # raised, "lmm_failed" already covers it.
    if not res.get("note") and not _finite(omni_p):
        reasons.append("omnibus_unavailable")

    diag["reasons"] = reasons
    diag["reason_text"] = [_REASON_TEXT[r] for r in reasons]
    diag["advisory_reasons"] = advisory
    diag["advisory_reason_text"] = [_ADVISORY_TEXT[a] for a in advisory]
    diag["degenerate"] = bool(reasons)
    diag["note"] = _NOTE_DEGENERATE if reasons else _NOTE_HEALTHY
    return diag
