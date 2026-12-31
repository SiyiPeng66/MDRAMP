"""Synthetic exports only. Never import model checkpoints or the training pipeline."""

from argparse import Namespace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.score.calibration import brier_score, expected_calibration_error, negative_log_likelihood
from src.score.reporting import score_semantics
from src.score.retrospective import analyze, main

ROOT = Path(__file__).resolve().parents[1]
ROUNDS = b"""unit_id,endpoint,round,outcome,score_a,score_b,probability,fit_through
a,one,R0,0,1,2,,
b,one,R0,1,2,1,,
c,one,R1,1,4,1,0.75,R0
d,one,R1,0,1,1,0.25,R0
e,one,R2,0,1,1,0.25,R1
f,one,R3,1,2,1,0.25,R2
g,one,R3,1,4,1,0.75,R2
h,one,R3,0,1,1,0.25,R2
i,one,R3,,,,,
a,two,R0,,,,,
c,two,R1,0,2,1,0.5,R0
"""
FIXED = b"""unit_id,endpoint,outcome,probability
001,one,1,0.9
002,one,0,0.1
003,one,1,0.5
"""


def test_round_report_preserves_denominators_and_scope():
    result = analyze(ROUNDS, mode="roundwise", trend_endpoint="one", replicates=50)
    assert result["input_sha256"] == hashlib.sha256(ROUNDS).hexdigest()
    assert result["analysis"] == "post_hoc"
    first, second = result["endpoints"].values()
    assert "probability_metrics" not in first["R0"]
    assert first["R0"]["paired_auroc"]["difference_a_minus_b"]["estimate"] == 1
    assert first["R1"]["declared_fit_through"] == "R0"
    assert first["R1"]["probability_metrics"]["brier"] == pytest.approx(0.0625)
    assert first["R2"]["paired_auroc"] == {"unavailable": "single_class"}
    assert first["R3"]["n"] == 3 and first["R3"]["excluded_missing"] == 1
    assert first["R3"]["rate"] == pytest.approx(2 / 3)
    assert second["R0"]["n"] == 0 and second["R0"]["rate"] is None
    assert second["R1"]["hits"] == 0
    assert result["round_tests"]["endpoint"] == "one"
    assert "unit_id" not in json.dumps(result, allow_nan=False)


def test_row_order_does_not_change_results():
    header, *rows = ROUNDS.splitlines()
    reversed_export = b"\n".join([header, *reversed(rows)])
    first = analyze(ROUNDS, mode="roundwise", replicates=60)
    second = analyze(reversed_export, mode="roundwise", replicates=60)
    assert first["endpoints"] == second["endpoints"]
    assert first["input_sha256"] != second["input_sha256"]


def test_fixed_metrics_and_bin_edges():
    result = analyze(FIXED, mode="fixed")
    metrics = result["endpoints"]["one"]["fixed"]["probability_metrics"]
    assert metrics["brier"] == pytest.approx(0.09)
    assert metrics["nll"] == pytest.approx(-math.log(0.9 * 0.9 * 0.5) / 3)
    assert metrics["ece"] == pytest.approx(0.7 / 3)
    assert expected_calibration_error([0, 1, 0], [0, 0.5, 1], 2) == pytest.approx(1 / 6)
    assert math.isfinite(negative_log_likelihood([0, 1], [1, 0]))
    assert "round_tests" not in result


def test_ece_distinguishes_decimal_edge_from_preceding_value():
    left = np.nextafter(0.29, 0.0)
    assert expected_calibration_error([0, 1], [left, 0.29], 100) == pytest.approx(0.5)
    assert expected_calibration_error([0, 1], [0.29, 0.295], 100) == pytest.approx(0.2075)


@pytest.mark.parametrize("fn", [brier_score, negative_log_likelihood, expected_calibration_error])
@pytest.mark.parametrize(("y", "p"), [
    ([], []), ([0, 1], [0.5]), ([0], [[0.5]]), ([1], [np.nan]),
    ([0], [1.1]), ([np.inf], [0.1]), ([2], [0.1]),
    (np.ma.array([1], mask=True), [0.1]), ([1], np.ma.array([0.5], mask=True)),
    (np.array([1j]), [0.5]), ([1], np.array([0.5 + 1j])),
])
def test_bad_metrics_inputs_are_rejected(fn, y, p):
    with pytest.raises(ValueError):
        fn(y, p)


@pytest.mark.parametrize(("before", "after", "why"), [
    (b"0.75,R0", b"0.75,R1", "fit_through"),
    (b"0.25,R1", b"0.25,R3", "fit_through"),
    (b"1,2,,", b"1,2,0.5,", "R0"),
    (b"c,one", b"a,one", "duplicate unit"),
    (b"g,one,R3", b"g,one,R4", "expected R0"),
    (b"d,one,R1,0,1", b"d,one,R1,0,", "missing score_a"),
    (b"0.75,R0", b"NaN,R0", "non-finite"),
    (b"score_b", b"score_a", "unique field"),
    (b"score_a,score_b", b"score_a", "Missing columns"),
    (b"a,one,R0,0", b"a,one,R0,2", "binary"),
    (b"c,one,R1,1", b"c,one,R1", "number of columns"),
])
def test_reject_invalid_exports(before, after, why):
    with pytest.raises(ValueError, match=why):
        analyze(ROUNDS.replace(before, after, 1), mode="roundwise")


def test_fixed_roundwise_and_incomplete_series_are_not_interchangeable():
    with pytest.raises(ValueError, match="Unexpected columns"):
        analyze(ROUNDS, mode="fixed")
    with pytest.raises(ValueError, match="Missing columns"):
        analyze(FIXED, mode="roundwise")
    with pytest.raises(ValueError, match="roundwise"):
        analyze(FIXED, mode="fixed", trend_endpoint="one")
    with pytest.raises(ValueError, match="four rounds"):
        analyze(ROUNDS, mode="roundwise", trend_endpoint="two")


def test_constant_series_has_no_trend_statistic():
    payload = "unit_id,endpoint,outcome,round\n" + "".join(f"{i},A,0,R{i}\n" for i in range(4))
    report = analyze(payload.encode(), mode="roundwise", trend_endpoint="A")
    assert report["round_tests"]["cochran_armitage_two_sided"] == {"unavailable": "single_class"}


def test_cli_writes_only_a_new_aggregate_report(tmp_path):
    source = tmp_path / "archive.csv"
    source.write_bytes(FIXED)
    target = tmp_path / "report.json"
    args = ["--input", str(source), "--output", str(target), "--mode", "fixed"]
    subprocess.run([sys.executable, "-B", "main.py", "analyze", "retrospective", *args],
                   check=True, cwd=ROOT)
    original = target.read_bytes()
    assert json.loads(original) == analyze(FIXED, mode="fixed")
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 2
    assert target.read_bytes() == original and source.read_bytes() == FIXED


def test_invalid_export_does_not_publish(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("unit_id,endpoint,outcome\na,b,invalid\n")
    target = tmp_path / "report.json"
    with pytest.raises(SystemExit):
        main(["--input", str(path), "--output", str(target), "--mode", "fixed"])
    assert not target.exists()


def test_partial_write_is_never_published(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    source.write_bytes(FIXED)

    def fail_midstream(report, stream, **kwargs):
        stream.write("{")
        raise OSError("write failed")

    monkeypatch.setattr(json, "dump", fail_midstream)
    with pytest.raises(SystemExit):
        main(["--input", str(source), "--output", str(tmp_path / "result.json"), "--mode", "fixed"])
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("action", ["predict", "generate"])
def test_release_run_preserves_metadata_and_records_score_meanings(tmp_path, action):
    from mdramp.release_cli import write_run

    args = Namespace(action=action, model="custom")
    write_run(tmp_path, args, {"model": "digest"}, extra_key="extra_value")
    manifest = json.loads((tmp_path / "run.json").read_text())
    assert manifest["score_semantics"] == score_semantics("release." + action)
    assert manifest["arguments"] == vars(args)
    assert manifest["artifact_sha256"] == {"model": "digest"}
    assert manifest["extra_key"] == "extra_value"


def test_output_orders_are_distinct_from_archived_probabilities():
    assert score_semantics("release.predict")["row_order"] == ["input_order"]
    assert score_semantics("research.predict")["row_order"][0] == "R_t:descending"
    release = score_semantics("release.generate")
    assert release["row_order"] == ["predicted_mic:ascending", "sequence:ascending"]
    assert release["R_t"] == "product_priority"
    assert not release["calibrated_probability"]
    assert not release["panel_coverage_reported"]
    assert not release["separate_ranking_network_used"]


@pytest.mark.parametrize("action", ["predict", "generate"])
@pytest.mark.parametrize("details", [False, True])
def test_interaction_metadata_only_describes_exported_fields(tmp_path, action, details):
    from mdramp.release_cli import write_run

    columns = ["id", "mu_int", "sigma_int", "top_target_id", "top_target_score", "other"]
    args = Namespace(action=action, details=details)
    write_run(tmp_path, args, {}, result_columns=columns)
    manifest = json.loads((tmp_path / "run.json").read_text())
    semantics = manifest["score_semantics"]
    expected = {
        "mu_int": "local_ensemble_mean",
        "sigma_int": "local_ensemble_standard_deviation",
        "top_target_id": "predicted_target_identifier",
        "top_target_score": "single_target_prediction",
    }
    assert semantics["interaction_columns"] == (expected if details else {})
    assert semantics["panel_coverage_reported"] is False
    assert semantics["experimental_binding_reported"] is False
    assert semantics["historical_reproduction_verified"] is False
    assert "result_columns" not in manifest


def test_research_export_does_not_certify_coverage_from_a_field_name():
    fields = iter(["S_int", "unrecognized", "peptide_id"])
    report = score_semantics("research.predict", exported_columns=fields)
    assert report["interaction_columns"] == {"S_int": "local_interaction_score"}
    assert report["panel_coverage_reported"] is False
    assert report["experimental_binding_reported"] is False
    assert report["historical_reproduction_verified"] is False
