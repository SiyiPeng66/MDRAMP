"""Predicted interaction coverage on the fixed DEG162 panel (Methods 2.2, 6.3)."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


PANEL_SIZE = 162
MEMBER_COLUMNS = [f"member_{i}" for i in range(5)]
THRESHOLD = 0.5
COVERAGE_COLUMNS = ("N_int", "C_int", "S_int")

# Order-independent fingerprints of data/protein_panel/DEG162_Protein_Sequences.xlsx.
# Keep installed scorers independent of the checkout. Tests verify these against
# the workbook, including the mapping when canonical accessions are available.
_ACCESSIONS = "a0988261a1bfb4054bdadfe30119a887eac96e99e3a52c57092e15be760faa64"
_SEQUENCES = "80c3af35f17f31a8b157954b43a1a988d655d61ee60cccd6bb532ee13a4bc961"
_RECORDS = "6950b2b13603757d8117d2674144204f9a7c31f13c050676e58c82e2c8d487d6"


def _digest(values) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def use_coverage(metadata: pd.DataFrame, mode: str = "auto") -> bool:
    """Recognize the full panel by accession or by full sequences for local IDs."""
    if mode not in {"auto", "coverage", "legacy"}:
        raise ValueError("interaction_mode must be auto, coverage or legacy")
    if mode == "legacy":
        return False
    if len(metadata) == PANEL_SIZE and "record_id" in metadata:
        ids = metadata["record_id"].fillna("").astype(str)
        canonical = _digest(ids) == _ACCESSIONS
        if "sequence" in metadata:
            sequences = metadata["sequence"].fillna("").astype(str).str.strip().str.upper()
            if canonical:
                if _digest(ids + ":" + sequences) != _RECORDS:
                    raise ValueError("DEG162 accessions and sequences disagree")
                return True
            if _digest(sequences) == _SEQUENCES:
                if ids.str.strip().eq("").any() or ids.duplicated().any():
                    raise ValueError("DEG162 requires 162 distinct nonempty record IDs")
                return True
        elif canonical:
            return True
    if mode == "coverage":
        raise ValueError("Coverage requires the complete fixed DEG162 panel of 162 unique proteins")
    return False


def coverage_counts(probabilities: np.ndarray) -> np.ndarray:
    """Count passing targets per peptide from [peptide, protein, member] sigmoid outputs."""
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.ndim != 3 or scores.shape[1:] != (PANEL_SIZE, len(MEMBER_COLUMNS)):
        raise ValueError("Expected 162 proteins and five member probabilities per peptide")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Member probabilities must be finite and in [0, 1]")
    return np.count_nonzero(scores.mean(axis=2) >= THRESHOLD, axis=1)


def coverage_fields(counts) -> dict[str, np.ndarray]:
    counts = np.asarray(counts, dtype=np.float64)
    if (not np.isfinite(counts).all() or np.any(counts != np.floor(counts))
            or np.any((counts < 0) | (counts > PANEL_SIZE))):
        raise ValueError("N_int must be an integer from 0 to 162")
    fraction = counts / PANEL_SIZE
    return {"N_int": counts.astype(np.int64), "C_int": fraction, "S_int": fraction}


def has_coverage_summary(frame: pd.DataFrame) -> bool:
    """An old S_int alone is local. Validate the complete triplet when present."""
    if "N_int" not in frame and "C_int" not in frame:
        return False
    if not set(COVERAGE_COLUMNS).issubset(frame):
        raise ValueError("Incomplete DEG162 coverage summary")
    fields = coverage_fields(frame["N_int"])
    for key in ("C_int", "S_int"):
        if not np.allclose(frame[key].to_numpy(float), fields[key], rtol=0, atol=1e-12):
            raise ValueError(f"{key} must equal N_int / 162")
    return True


def aggregate_coverage(pairs: pd.DataFrame, metadata: pd.DataFrame | None = None) -> pd.DataFrame:
    """Require a complete set of distinct panel targets for every peptide."""
    keys = ["peptide_id", "target_id"]
    members = {c for c in pairs if c.startswith("member_")}
    if not set(keys).issubset(pairs) or members != set(MEMBER_COLUMNS) or not pairs.columns.is_unique:
        raise ValueError("Expected peptide_id, target_id and exactly member_0 through member_4")
    if pairs.empty or pairs[keys].isna().any().any() or pairs["peptide_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Nonempty peptide and target IDs required")
    identifiers = pairs[keys].astype(str)
    target_ids = identifiers["target_id"].unique()
    if metadata is None:
        metadata = pd.DataFrame({"record_id": target_ids})
    use_coverage(metadata, "coverage")
    if set(target_ids) != set(metadata["record_id"].astype(str)):
        raise ValueError("Pair target IDs do not match DEG162 metadata")
    if identifiers.duplicated().any():
        raise ValueError("Duplicate peptide–protein pair")
    grouped = identifiers.groupby("peptide_id", sort=False)
    sizes = grouped.size()
    if not sizes.eq(PANEL_SIZE).all():
        raise ValueError("Each peptide requires all 162 proteins")
    # Group interleaved rows without changing the first-seen order of peptides.
    order = np.argsort(grouped.ngroup().to_numpy(), kind="stable")
    scores = pairs[MEMBER_COLUMNS].to_numpy(dtype=np.float64)[order]
    counts = coverage_counts(scores.reshape(-1, PANEL_SIZE, len(MEMBER_COLUMNS)))
    return pd.DataFrame({"peptide_id": sizes.index, **coverage_fields(counts)})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Pair CSV from score interaction")
    parser.add_argument("--target-embedding-metadata", type=Path, help="Required for local target IDs")
    parser.add_argument("--output", required=True, type=Path, help="New per-peptide CSV")
    args = parser.parse_args(argv)
    try:
        pairs = pd.read_csv(args.input, dtype=str, keep_default_na=False)
        metadata = None
        if args.target_embedding_metadata:
            metadata = pd.read_csv(args.target_embedding_metadata, dtype=str, keep_default_na=False)
        result = aggregate_coverage(pairs, metadata)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False, mode="x")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
