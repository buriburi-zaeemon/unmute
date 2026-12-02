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
_WS_BENCHMARK_EXPORTS = (
    "audit_threejs_tab_lifecycle",
    "benchmark_websocket_port_8505",
    "run_ws_and_3d_benchmark",
)
_ROBUSTNESS_EXPORTS = (
    "evaluate_distance_orientation_and_users",
    "evaluate_isl_interhand_occlusion",
    "evaluate_lighting_and_backgrounds",
    "run_multi_environment_robustness",
)
_SEMANTIC_EXPORTS = (
    "evaluate_out_of_scope_boundaries",
    "evaluate_sentence_semantic_fidelity",
)

__all__ = (
    list(_SYSTEM_METRICS_EXPORTS)
    + list(_WS_BENCHMARK_EXPORTS)
    + list(_ROBUSTNESS_EXPORTS)
    + list(_SEMANTIC_EXPORTS)
)


def __getattr__(name: str) -> Any:
    if name in _SYSTEM_METRICS_EXPORTS:
        module = import_module(".system_metrics", __name__)
        return getattr(module, name)
    if name in _WS_BENCHMARK_EXPORTS:
        module = import_module(".ws_benchmark", __name__)
        return getattr(module, name)
    if name in _ROBUSTNESS_EXPORTS:
        module = import_module(".robustness_suite", __name__)
        return getattr(module, name)
    if name in _SEMANTIC_EXPORTS:
        module = import_module(".semantic_fidelity", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
