"""Describe archived outputs without changing any model computation."""

from __future__ import annotations

from collections.abc import Iterable

from src.score.interaction_coverage import COVERAGE_COLUMNS, PANEL_SIZE, THRESHOLD


# Supplementary Methods 6.3 distinguishes panel coverage from historical
# interaction scores. Only describe the fields actually present in the export.
_INTERACTION_FIELDS = {
    "mu_int": "local_ensemble_mean",
    "sigma_int": "local_ensemble_standard_deviation",
    "S_int": "local_interaction_score",
    "top_target_id": "predicted_target_identifier",
    "top_target_score": "single_target_prediction",
}


def score_semantics(entry_point: str, *, exported_columns: Iterable[str] = (), coverage=False) -> dict:
    """Record column meanings without retaining row values or unrecognized fields."""
    order = {
        "release.predict": ["input_order"],
        "release.generate": ["predicted_mic:ascending", "sequence:ascending"],
        "research.predict": ["R_t:descending", "peptide_id:ascending"],
    }
    columns = tuple(exported_columns)
    fields = _INTERACTION_FIELDS.copy()
    if coverage:
        fields.update(N_int="covered_protein_count", C_int="predicted_panel_coverage",
                      S_int="predicted_panel_coverage")
    report = {
        "entry_point": entry_point,
        "row_order": order[entry_point],
        "interaction_summary": "DEG162_predicted_coverage" if coverage else "local_ensemble_aggregate",
        "interaction_columns": {
            name: fields[name] for name in columns if name in fields
        },
        "panel_coverage_reported": coverage and set(COVERAGE_COLUMNS).issubset(columns),
        "experimental_binding_reported": False,
        "R_t": "product_priority",
        "separate_ranking_network_used": False,
        "calibrated_probability": False,
        "historical_reproduction_verified": False,
    }
    if coverage:
        report["coverage_definition"] = {
            "panel": "DEG162", "panel_size": PANEL_SIZE,
            "pair_score": "mean_of_five_sigmoid_outputs", "threshold_inclusive": THRESHOLD,
            "interaction_uncertainty_penalty": False, "mic_input": "mu_int",
        }
    return report
