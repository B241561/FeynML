"""
Engine Module — Module Result / Pipeline Orchestration Structures (Phase 1)
============================================================================
Defines ``ModuleResult`` and ``InvestigationRun``-compatible structures for
the None-safe, structured pipeline described in Phase 1 Step 3.

These are used by the orchestrator wrapper ``run_module()`` below.

Public API
----------
run_module(name, func, *args, **kwargs) -> ModuleResult
ModuleResult  (dataclass)
PipelineStatus (str enum values)
"""

from __future__ import annotations

import logging
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Status constants ──────────────────────────────────────────────────────────
class PipelineStatus:
    SUCCESS  = "SUCCESS"
    SKIPPED  = "SKIPPED"
    DEGRADED = "DEGRADED"
    FAILED   = "FAILED"


# ── Per-module result ─────────────────────────────────────────────────────────
@dataclass
class ModuleResult:
    """Uniform result envelope for every analysis module.

    Attributes
    ----------
    module : str
        Human-readable module name.
    status : str
        One of PipelineStatus constants.
    reason : str | None
        Human-readable explanation (mandatory when status != SUCCESS).
    data : dict | None
        Module-specific payload (may be None when status == FAILED).
    warnings : list[str]
        Non-blocking advisory messages attached to this module's run.
    duration_s : float
        Wall-clock seconds the module took.
    """
    module: str
    status: str = PipelineStatus.FAILED
    reason: Optional[str] = None
    data: Optional[Dict[str, Any]] = None
    warnings: List[str] = field(default_factory=list)
    duration_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module": self.module,
            "status": self.status,
            "reason": self.reason,
            "data": self.data,
            "warnings": self.warnings,
            "duration_s": round(self.duration_s, 3),
        }


# ── Orchestration wrapper ─────────────────────────────────────────────────────

def run_module(
    name: str,
    func: Callable,
    *args: Any,
    skip_reason: Optional[str] = None,
    **kwargs: Any,
) -> ModuleResult:
    """Execute *func* inside a try/except and return a :class:`ModuleResult`.

    Parameters
    ----------
    name : str
        Module name for logging / result envelope.
    func : callable
        Zero-argument callable (or use ``functools.partial``).
        If *skip_reason* is provided, *func* is NOT called.
    skip_reason : str, optional
        When provided the module is marked SKIPPED without calling *func*.
    *args / **kwargs :
        Forwarded to *func* if it accepts arguments.

    Returns
    -------
    ModuleResult
    """
    t0 = time.monotonic()

    # ── Pre-determined skip ───────────────────────────────────────────────
    if skip_reason is not None:
        logger.info("[%s] SKIPPED — %s", name, skip_reason)
        return ModuleResult(
            module=name,
            status=PipelineStatus.SKIPPED,
            reason=skip_reason,
            duration_s=time.monotonic() - t0,
        )

    # ── Execute ───────────────────────────────────────────────────────────
    try:
        logger.info("[%s] Starting", name)
        result = func(*args, **kwargs)
        duration = time.monotonic() - t0
        logger.info("[%s] Completed in %.2fs", name, duration)

        # Normalise whatever the engine returned into a ModuleResult
        if isinstance(result, ModuleResult):
            result.duration_s = duration
            return result

        # Engine returned a plain dict — wrap it
        engine_status = str(result.get("status", "")) if isinstance(result, dict) else ""
        # Map engine status strings to PipelineStatus
        if engine_status in ("SUCCESS", "ok", "VALID", "NONE", "LOW"):
            ps = PipelineStatus.SUCCESS
        elif engine_status in ("PARTIAL", "WARNING", "MEDIUM", "DEGRADED"):
            ps = PipelineStatus.DEGRADED
        elif engine_status in ("SKIPPED",):
            ps = PipelineStatus.SKIPPED
        else:
            ps = PipelineStatus.SUCCESS   # default — engine ran without exception

        return ModuleResult(
            module=name,
            status=ps,
            reason=result.get("skip_reason") if isinstance(result, dict) else None,
            data=result if isinstance(result, dict) else {"raw": result},
            warnings=result.get("warnings", []) if isinstance(result, dict) else [],
            duration_s=duration,
        )

    except Exception as exc:
        duration = time.monotonic() - t0
        tb = traceback.format_exc()
        short_reason = f"{type(exc).__name__}: {exc}"
        logger.error("[%s] FAILED — %s\n%s", name, short_reason, tb)
        return ModuleResult(
            module=name,
            status=PipelineStatus.FAILED,
            reason=short_reason,
            data={"traceback": tb},
            duration_s=duration,
        )


# ── Overall status derivation ─────────────────────────────────────────────────

def derive_overall_status(
    module_results: List[ModuleResult],
    required_modules: Optional[List[str]] = None,
) -> str:
    """Derive the aggregate ``overall_status`` from per-module results.

    Rules (per spec Step 3):
    - SUCCESS  : no module FAILED and no *required* module SKIPPED.
    - PARTIAL  : some modules SKIPPED/DEGRADED/FAILED but at least one SUCCESS.
    - FAILED   : nothing succeeded OR validation failed.
    """
    required_modules = required_modules or []
    statuses = {r.module: r.status for r in module_results}

    has_success  = any(r.status == PipelineStatus.SUCCESS for r in module_results)
    has_failed   = any(r.status == PipelineStatus.FAILED  for r in module_results)
    has_degraded = any(r.status == PipelineStatus.DEGRADED for r in module_results)
    has_skipped  = any(r.status == PipelineStatus.SKIPPED  for r in module_results)

    required_skipped = any(
        statuses.get(m) == PipelineStatus.SKIPPED
        for m in required_modules
    )

    if not has_success:
        return PipelineStatus.FAILED

    if has_failed or has_degraded or has_skipped or required_skipped:
        return "PARTIAL"

    return PipelineStatus.SUCCESS
