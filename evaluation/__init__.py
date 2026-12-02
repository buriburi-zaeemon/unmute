"""
UNMUTE System Evaluation Package (Contributor 3 — Week 7).
Provides automated CPU latency, FPS throughput, memory utilization, and
evaluation planning utilities across ASL and ISL pipelines.
"""

from importlib import import_module
from typing import Any

_SYSTEM_METRICS_EXPORTS = (
    "DEFAULT_PORT",
    "LatencySummary",
    "SystemMetricsCollector",
    "collect_system_metrics",
)

__all__ = list(_SYSTEM_METRICS_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _SYSTEM_METRICS_EXPORTS:
        module = import_module(".system_metrics", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
