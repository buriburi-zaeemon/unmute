"""
Pytest configuration and Week 6 Sub-task 6.4 Test Category Taxonomy.

Automatically assigns one of three mutually exclusive category markers
(`unit`, `integration`, or `model_eval`) to every collected test item unless
the test already carries an explicit category marker.
"""

from typing import Dict, List, Tuple
import pytest

CATEGORY_MARKERS = ("unit", "integration", "model_eval")

# Whole-module defaults for pure single-category test files
MODULE_DEFAULT_CATEGORY: Dict[str, str] = {
    "test_nlp_week2.py": "unit",
    "test_nlp_week3.py": "unit",
    "test_mock_generator.py": "unit",
    "test_sign_engine.py": "unit",
    "test_inference.py": "unit",
    "test_software_correctness_vs_ml_eval.py": "unit",
    "test_backend.py": "integration",
    "test_nlp_week4.py": "integration",
    "test_speech_alignment.py": "integration",
    "test_integration_e2e.py": "integration",
    "test_dynamic_integration.py": "integration",
    "test_full_system_audit.py": "integration",
    "test_system_metrics.py": "integration",
    "test_ws_benchmark.py": "integration",
    "test_robustness_suite.py": "integration",
    "test_semantic_fidelity.py": "integration",
    "test_release_and_coverage.py": "integration",
    "test_deep_blackbox_whitebox.py": "unit",
    "test_ml_data.py": "model_eval",
    "test_static_mlp.py": "model_eval",
    "test_evaluation.py": "model_eval",
    "test_robustness.py": "model_eval",
    "test_dynamic_ml.py": "model_eval",
}

# Fine-grained per-item overrides within multi-section test files:
# (module_filename, nodeid_substring) -> category_marker
ITEM_CATEGORY_OVERRIDES: List[Tuple[str, str, str]] = [
    ("test_dynamic_integration.py", "test_rolling_feature_buffer_", "unit"),
    ("test_dynamic_integration.py", "test_dynamic_recognizer_", "unit"),
    ("test_dynamic_integration.py", "test_boundary_sequence_buffer_", "unit"),
    ("test_dynamic_integration.py", "test_dynamic_nlp_", "unit"),
    ("test_dynamic_integration.py", "test_dynamic_model_loader_", "model_eval"),
    ("test_deep_blackbox_whitebox.py", "test_whitebox_ml_datasets_", "model_eval"),
    ("test_deep_blackbox_whitebox.py", "test_blackbox_api_fuzz_", "integration"),
    ("test_deep_blackbox_whitebox.py", "test_optimization_no_duplicate_", "integration"),
    ("test_full_system_audit.py", "test_audit_05_ml_assets_", "model_eval"),
    ("test_full_system_audit.py", "test_audit_10_reports_and_benchmark_schemas", "model_eval"),
]


def classify_test_nodeid(nodeid: str) -> str:
    """Resolve canonical Sub-task 6.4 category (`unit` | `integration` | `model_eval`) for a nodeid."""
    normalized = nodeid.replace("\\", "/")
    module_part = normalized.split("::", 1)[0].rsplit("/", 1)[-1]

    for mod_name, needle, category in ITEM_CATEGORY_OVERRIDES:
        if module_part == mod_name and needle in normalized:
            return category

    return MODULE_DEFAULT_CATEGORY.get(module_part, "integration")


def pytest_collection_modifyitems(items: List[pytest.Item]) -> None:
    """Apply default category markers to items lacking an explicit Sub-task 6.4 marker."""
    marker_builders = {
        "unit": pytest.mark.unit,
        "integration": pytest.mark.integration,
        "model_eval": pytest.mark.model_eval,
    }
    for item in items:
        existing = {m.name for m in item.iter_markers() if m.name in CATEGORY_MARKERS}
        if not existing:
            category = classify_test_nodeid(item.nodeid)
            item.add_marker(marker_builders[category])
