from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.gated_integrator import integrate_experts, integrate_numpy
from src.score.interaction_coverage import aggregate_coverage, coverage_counts, main, use_coverage
from src.score.reporting import score_semantics
from src.score.score_candidates import interaction_columns


@pytest.fixture(scope="module")
def panel():
    workbook = Path(__file__).resolve().parents[1] / "data/protein_panel/DEG162_Protein_Sequences.xlsx"
    sheets = pd.read_excel(workbook, sheet_name=None, dtype=str, keep_default_na=False)
    frame = pd.concat(sheets.values(), ignore_index=True)
    return frame[["Panel accession", "Amino acid sequence"]].rename(
        columns={"Panel accession": "record_id", "Amino acid sequence": "sequence"}
    )


def test_fixed_panel_fingerprints_and_modes(panel):
    assert len(panel) == panel.record_id.nunique() == panel.sequence.nunique() == 162
    assert use_coverage(panel.iloc[::-1])
    assert use_coverage(panel[["record_id"]], "coverage")
    assert not use_coverage(panel, "legacy")
    local = panel.assign(record_id=[f"local_{i}" for i in range(162)])
    assert use_coverage(local, "coverage")
    for other in (panel.iloc[:-1], local[["record_id"]], local.assign(sequence="")):
        assert not use_coverage(other)
        with pytest.raises(ValueError):
            use_coverage(other, "coverage")
    with pytest.raises(ValueError):
        use_coverage(panel.assign(sequence=np.roll(panel.sequence, 1)))
    with pytest.raises(ValueError):
        use_coverage(local.assign(record_id="duplicate"))


def test_threshold_on_pair_mean_before_counting():
    scores = np.zeros((5, 162, 5))
    scores[0, 0] = 0.5
    scores[1, 0] = [1, 1, 0.25, 0.25, 0]  # Mean 0.5 despite only two positive votes.
    scores[2, 0] = [0.6, 0.6, 0.6, 0, 0]  # Three positive votes, mean below 0.5.
    scores[3, :] = 1
    np.testing.assert_array_equal(coverage_counts(scores), [1, 1, 0, 162, 0])


@pytest.mark.parametrize("invalid", [-0.01, 1.01, np.nan, np.inf])
def test_invalid_probability(invalid):
    scores = np.zeros((1, 162, 5))
    scores[0, -1, -1] = invalid
    with pytest.raises(ValueError):
        coverage_counts(scores)


@pytest.mark.parametrize("shape", [(162, 5), (1, 161, 5), (1, 162, 4), (1, 162, 6)])
def test_incomplete_or_extra_scores(shape):
    with pytest.raises(ValueError):
        coverage_counts(np.zeros(shape))


@pytest.fixture
def pairs(panel):
    rows = pd.DataFrame({"target_id": panel.record_id, "s_aff_pair": 1.0})
    for i in range(5):
        rows[f"member_{i}"] = (rows.index < 17).astype(float)
    return rows.assign(peptide_id="007")


def test_interleaved_peptides_ignore_precomputed_scores(pairs):
    other = pairs.assign(peptide_id="NA", member_0=0, member_1=0, member_2=0)
    mixed = pd.concat([other.iloc[::-1], pairs]).sample(frac=1, random_state=11)
    result = aggregate_coverage(mixed).set_index("peptide_id")
    assert result.index.tolist() == mixed.peptide_id.unique().tolist()
    assert result.N_int.to_dict() == {"007": 17, "NA": 0}
    assert result.C_int.to_dict() == {"007": 17 / 162, "NA": 0}
    assert result.S_int.equals(result.C_int)


def test_complete_unique_panel_and_five_members_required_per_peptide(pairs):
    other = pairs.assign(peptide_id="second")
    for invalid in (
        pd.concat([pairs, other.iloc[1:]]),
        pd.concat([pairs, other.iloc[1:], other.iloc[[1]]]),
        pairs.assign(target_id=pairs.target_id.mask(pairs.index == 0, "unknown")),
        pairs.drop(columns="member_4"),
        pairs.assign(member_5=0.5),
    ):
        with pytest.raises(ValueError):
            aggregate_coverage(invalid)


def test_cli_verifies_local_ids_and_preserves_existing_output(tmp_path, panel, pairs):
    source, metadata, output = (tmp_path / name for name in ("pairs.csv", "panel.csv", "result.csv"))
    local = panel.assign(record_id=[f"local_{i}" for i in range(162)])
    local.to_csv(metadata, index=False)
    pairs.assign(target_id=local.record_id).to_csv(source, index=False)
    args = ["--input", str(source), "--output", str(output)]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2 and not output.exists()
    args.extend(["--target-embedding-metadata", str(metadata)])
    main(args)
    result = pd.read_csv(output, dtype={"peptide_id": str})
    assert result.peptide_id.tolist() == ["007"] and result.N_int.tolist() == [17]
    output.write_text("existing report")
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2 and output.read_text() == "existing report"


def test_gate_uses_coverage_directly_and_keeps_legacy_scores():
    evidence = dict(mu_prior=np.array([0.6]), sigma_prior=np.array([0.1]),
                    mu_mem=np.array([0.5]), sigma_mem=np.array([0.1]),
                    mu_int=np.array([0.9]), sigma_int=np.array([0.3]))
    legacy = integrate_experts(evidence)
    assert "C_int" not in legacy
    assert legacy["S_int"][0] == pytest.approx(0.6)
    expected = integrate_numpy(
        evidence["mu_prior"], evidence["mu_mem"], evidence["mu_int"],
        prior_std=evidence["sigma_prior"], mem_std=evidence["sigma_mem"], aff_std=evidence["sigma_int"])
    np.testing.assert_array_equal(legacy["p_cons"], expected["p_cons"])

    evidence["N_int"] = np.array([27])
    result = integrate_experts(evidence)
    assert result["S_prior"][0] == pytest.approx(0.5)
    assert result["S_mem"][0] == pytest.approx(0.4)
    assert result["C_int"][0] == result["S_int"][0] == 1 / 6
    expected_gate = 0.5 * (0.7 * (1 - 0.6 * (1 - 1 / 6)) + 0.3 * 0.4 / 6)
    assert result["p_cons"][0] == pytest.approx(expected_gate)
    evidence["sigma_int"][:] = 0.75
    np.testing.assert_array_equal(integrate_experts(evidence)["p_cons"], result["p_cons"])


def test_cached_summary_rejects_inconsistent_counts(pairs):
    summary = aggregate_coverage(pairs).assign(
        S_int_mean=0.7, S_int_std=0.4, top_target_id="t", top_target_score=1.0)
    assert "N_int" in interaction_columns(summary)
    legacy = summary.drop(columns=["N_int", "C_int", "S_int"])
    assert "N_int" not in interaction_columns(legacy)
    for invalid in (summary.drop(columns="C_int"), summary.assign(S_int=0.7),
                    summary.assign(C_int=0), summary.assign(N_int=17.5), summary.assign(N_int=163)):
        with pytest.raises(ValueError):
            interaction_columns(invalid)


def test_embedding_indices_cannot_alias_another_target(panel):
    from src.score.predict_target_affinity import validate_panel_indices

    metadata = panel.assign(global_index=np.arange(162, dtype=float))
    validate_panel_indices(metadata, 162)
    for index in (-1, 0.5, 1, 162, np.nan):
        metadata.loc[0, "global_index"] = index
        with pytest.raises(ValueError):
            validate_panel_indices(metadata, 162)


def test_contributions_cannot_mix_local_and_coverage_scores(tmp_path, pairs):
    from src.models.gated_integrator import GateParams
    from src.score.contribution_analysis import contribution_table

    scores, reference, output = (tmp_path / f"{name}.csv" for name in ("scores", "ref", "out"))
    frame = aggregate_coverage(pairs).assign(S_prior=0.5, S_mem=0.6, p_cons=0.1)
    frame.to_csv(scores, index=False)
    frame.drop(columns=["N_int", "C_int"]).to_csv(reference, index=False)
    with pytest.raises(ValueError, match="same interaction definition"):
        contribution_table(scores, output, GateParams(), reference)
    assert not output.exists()


def test_release_and_pair_csv_agree_without_changing_mic_features(panel, monkeypatch):
    from mdramp import release_runtime

    # Synthetic logits, with hits on both sides of the runtime's 128-row chunk boundary.
    logits = torch.full((162, 5), -2.0)
    logits[::3] = 0.0
    logits[1] = torch.tensor([4.0, 4.0, -0.5, -0.5, -0.5])
    logits[2] = torch.tensor([-4.0, -4.0, 0.5, 0.5, 0.5])
    pairs = pd.DataFrame(logits.sigmoid().numpy(), columns=[f"member_{i}" for i in range(5)])
    summary = aggregate_coverage(pairs.assign(peptide_id="row", target_id=panel.record_id))

    class Member:
        def __init__(self, index):
            self.index = index

        def pair_logits(self, peptide, targets, features):
            return targets[:, self.index]

    def expert(*args):
        return {"mean": torch.tensor([0.7]), "std": torch.tensor([0.1])}

    monkeypatch.setattr(release_runtime, "compute_descriptors", lambda _: {"test": 0.0})
    runtime = release_runtime.Runtime.__new__(release_runtime.Runtime)
    runtime.device = "cpu"
    runtime.encoder = SimpleNamespace(encode_sequence=lambda *_: SimpleNamespace(global_embedding=np.zeros(1, np.float32)))
    runtime.scaler = SimpleNamespace(columns=["test"], transform=lambda x: x.copy())
    runtime.prior = runtime.membrane = expert
    runtime.targets, runtime.target_ids = logits, panel.record_id.tolist()
    runtime.interaction = SimpleNamespace(members=[Member(i) for i in range(5)])
    runtime.coverage = False
    old_x, old = runtime.extract(["row"])
    runtime.coverage = True
    new_x, new = runtime.extract(["row"])
    np.testing.assert_array_equal(old_x, new_x)
    assert "C_int" not in old and "S_int" not in old
    assert new.mu_int[0] == old.mu_int[0] == new_x[0, -1]
    assert new.N_int[0] == summary.N_int[0] == 55
    assert new.S_int[0] == new.C_int[0] == 55 / 162
    assert new.p_cons[0] != old.p_cons[0]


def test_reporting_requires_verified_panel_and_exported_columns():
    fields = ["mu_int", "N_int", "C_int", "S_int"]
    assert not score_semantics("release.predict", exported_columns=fields)["panel_coverage_reported"]
    assert not score_semantics("release.predict", coverage=True)["panel_coverage_reported"]
    report = score_semantics("research.predict", exported_columns=fields, coverage=True)
    assert report["panel_coverage_reported"]
    assert report["coverage_definition"]["panel_size"] == 162
    assert report["interaction_columns"]["S_int"] == "predicted_panel_coverage"
    assert not report["experimental_binding_reported"]
