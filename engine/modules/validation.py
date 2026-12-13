"""
Engine Module — Input Validation Layer (Phase 1 Reliability)
=============================================================
Pre-flight validation of DataFrame + column mapping BEFORE any analysis runs.

Returns a structured ValidationResult so the pipeline can decide to block
(on errors) or warn (on warnings) without raising raw exceptions.

Usage::

    from engine.modules.validation import validate_inputs, ValidationResult

    result = validate_inputs(df, mapping, min_rows=30)
    if not result.valid:
        raise ValueError("\\n".join(result.errors))
    # else proceed with result.normalized_mapping

Public API
----------
validate_inputs(df, mapping, min_rows=MIN_ROWS_DEFAULT) -> ValidationResult
ValidationResult(valid, errors, warnings, normalized_mapping)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    import pandas as pd
    import numpy as np
    _PANDAS_OK = True
except ImportError:  # pragma: no cover
    _PANDAS_OK = False

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
MIN_ROWS_DEFAULT: int = 10   # configurable per-call
MIN_ROWS_WARNING: int = 30   # below this a warning is always emitted


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    """Returned by :func:`validate_inputs`.

    Attributes
    ----------
    valid : bool
        False when at least one *error* was found; callers should abort.
    errors : list[str]
        Human-readable error messages (block the run).
    warnings : list[str]
        Human-readable warning messages (do not block the run).
    normalized_mapping : dict
        Column mapping with empty-string values coerced to ``None``.
    """
    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    normalized_mapping: Dict[str, Optional[str]] = field(default_factory=dict)


# ── Main entry point ──────────────────────────────────────────────────────────

def validate_inputs(
    df: Any,
    mapping: Optional[Dict[str, Optional[str]]] = None,
    min_rows: int = MIN_ROWS_DEFAULT,
) -> ValidationResult:
    """Validate a DataFrame and column mapping before any analysis runs.

    Parameters
    ----------
    df : object
        Expected to be a ``pandas.DataFrame``; non-DataFrame inputs are
        flagged as an error so the caller gets a clear message.
    mapping : dict, optional
        Keys are logical names (``"target"``, ``"prediction"``, ``"timestamp"``,
        ``"sensitive"``, ``"treatment"``, ``"reference_dataset"``); values are
        the actual column names (or ``None`` / ``""`` if not provided).
    min_rows : int
        Minimum number of rows required.  Values below this produce an error.

    Returns
    -------
    ValidationResult
    """
    errors: List[str] = []
    warnings: List[str] = []

    # ── 0. Pandas availability ─────────────────────────────────────────────
    if not _PANDAS_OK:
        errors.append("pandas is not installed — cannot validate inputs.")
        return ValidationResult(valid=False, errors=errors, warnings=warnings)

    # ── 1. DataFrame check ────────────────────────────────────────────────
    if not isinstance(df, pd.DataFrame):
        errors.append(
            f"Expected a pandas DataFrame but got {type(df).__name__!r}."
        )
        return ValidationResult(valid=False, errors=errors, warnings=warnings)

    # ── 2. Not empty ──────────────────────────────────────────────────────
    if df.empty:
        errors.append("Dataset is empty (0 rows × 0 columns).")
        return ValidationResult(valid=False, errors=errors, warnings=warnings)

    n_rows = len(df)
    if n_rows < min_rows:
        errors.append(
            f"Dataset has only {n_rows} row(s); minimum required is {min_rows}."
        )
        # Still continue to collect more errors
    elif n_rows < MIN_ROWS_WARNING:
        warnings.append(
            f"Dataset has only {n_rows} rows; results may be unreliable "
            f"(recommended ≥ {MIN_ROWS_WARNING})."
        )

    # ── 3. Duplicate column names ─────────────────────────────────────────
    col_list = list(df.columns)
    seen: Dict[str, int] = {}
    for col in col_list:
        seen[col] = seen.get(col, 0) + 1
    dupes = [c for c, n in seen.items() if n > 1]
    if dupes:
        errors.append(f"Duplicate column names found: {dupes}.")

    # ── 4. Normalize mapping ──────────────────────────────────────────────
    mapping = mapping or {}
    normalized: Dict[str, Optional[str]] = {
        k: (v if v else None) for k, v in mapping.items()
    }

    # ── 5. Column-existence checks ────────────────────────────────────────
    REQUIRED_KEYS = {"target"}   # must exist if provided
    OPTIONAL_KEYS = {
        "prediction", "timestamp", "sensitive", "treatment", "reference_dataset"
    }

    for key in REQUIRED_KEYS:
        col = normalized.get(key)
        if col is not None and col not in df.columns:
            errors.append(
                f"Required column '{col}' (mapped as '{key}') not found in "
                f"dataset.  Available columns: {list(df.columns[:10])}."
            )

    for key in OPTIONAL_KEYS:
        col = normalized.get(key)
        if col is not None and col not in df.columns:
            warnings.append(
                f"Optional column '{col}' (mapped as '{key}') not found in "
                f"dataset — the corresponding analysis will be skipped."
            )
            normalized[key] = None   # null it out so callers don't use it

    # ── 6. Target dtype checks ────────────────────────────────────────────
    target_col = normalized.get("target") or mapping.get("target")
    if target_col and target_col in df.columns:
        target_series = df[target_col]
        if target_series.isna().all():
            errors.append(
                f"Target column '{target_col}' is all-null."
            )
        else:
            n_unique = target_series.dropna().nunique()
            if n_unique == 1:
                warnings.append(
                    f"Target column '{target_col}' has only 1 unique value — "
                    "classification metrics require at least 2 classes."
                )

    # ── 7. Probability-range check ────────────────────────────────────────
    pred_col = normalized.get("prediction")
    if pred_col and pred_col in df.columns:
        pred_series = df[pred_col].dropna()
        if pd.api.types.is_numeric_dtype(pred_series):
            lo, hi = pred_series.min(), pred_series.max()
            if lo < 0 or hi > 1:
                # Not necessarily wrong (could be raw logits), but worth a warning
                warnings.append(
                    f"Prediction column '{pred_col}' has values outside [0, 1] "
                    f"(range [{lo:.4g}, {hi:.4g}]). Normalization will be applied."
                )

    # ── 8. Timestamp parseable check ─────────────────────────────────────
    ts_col = normalized.get("timestamp")
    if ts_col and ts_col in df.columns:
        try:
            converted = pd.to_datetime(df[ts_col], errors="coerce")
            frac_ok = converted.notna().mean()
            if frac_ok < 0.8:
                warnings.append(
                    f"Timestamp column '{ts_col}': only {frac_ok:.0%} of values "
                    "could be parsed as dates — temporal analysis may be unreliable."
                )
                normalized["timestamp"] = None
        except Exception as exc:
            warnings.append(
                f"Timestamp column '{ts_col}' could not be parsed: {exc} — "
                "temporal analysis will be skipped."
            )
            normalized["timestamp"] = None

    # ── 9. All-null column detection (warning only) ───────────────────────
    all_null_cols = [c for c in df.columns if df[c].isna().all()]
    if all_null_cols:
        warnings.append(
            f"All-null columns detected: {all_null_cols[:5]}"
            + ("..." if len(all_null_cols) > 5 else "") + "."
        )

    # ── 10. Constant column detection (warning only) ──────────────────────
    constant_cols = [
        c for c in df.columns
        if df[c].dropna().nunique() == 1 and c not in (target_col, pred_col)
    ]
    if constant_cols:
        warnings.append(
            f"Constant-value columns detected: {constant_cols[:5]}"
            + ("..." if len(constant_cols) > 5 else "")
            + " — these carry no information."
        )

    valid = len(errors) == 0
    return ValidationResult(
        valid=valid,
        errors=errors,
        warnings=warnings,
        normalized_mapping=normalized,
    )
