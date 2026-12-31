"""Report pair predictions, original ensemble summaries and DEG162 coverage."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.external.tpeppro_wrapper import aggregate_pair_frame
from src.features.embedding_store import EmbeddingStore
from src.features.physicochemical import feature_columns
from src.features.scaler import StateFeatureScaler
from src.models.ensemble import ExpertEnsemble
from src.models.expert_modules import ProjectedPairAffinityExpert
from src.score.interaction_coverage import aggregate_coverage, use_coverage
from src.train.train_utils import require_file


def validate_panel_indices(metadata: pd.DataFrame, embedding_count: int) -> None:
    """Reject indices that would alias another protein when converted to int."""
    index = metadata["global_index"].to_numpy(dtype=float)
    if (not np.isfinite(index).all() or np.any(index != np.floor(index))
            or np.any(index < 0) or np.any(index >= embedding_count)
            or len(np.unique(index)) != len(index) or metadata["record_id"].astype(str).duplicated().any()):
        raise ValueError("DEG162 requires a unique valid embedding index and ID per protein")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scaler", required=True)
    parser.add_argument("--peptide-features", required=True)
    parser.add_argument("--peptide-embeddings", required=True)
    parser.add_argument("--peptide-embedding-metadata", required=True)
    parser.add_argument("--target-embeddings", required=True)
    parser.add_argument("--target-embedding-metadata", required=True)
    parser.add_argument("--peptide-id-column", default="private_record_id")
    parser.add_argument("--target-limit", type=int)
    parser.add_argument("--interaction-mode", choices=("auto", "coverage", "legacy"), default="auto",
                        help="Auto adds coverage for DEG162. Coverage requires the complete panel.")
    parser.add_argument("--pair-output", default="outputs/teacher_scores/model_pair_affinity.csv",
                        help="Pair-level predictions")
    parser.add_argument("--aggregate-output", default="outputs/teacher_scores/model_aggregated_affinity.csv",
                        help="Original summaries for MIC plus N_int, C_int and S_int for DEG162")
    parser.add_argument("--aggregation-coefficient", type=float, default=0.8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.target_limit is not None and args.target_limit < 1:
        parser.error("--target-limit must be positive")

    ckpt = torch.load(require_file(args.checkpoint), map_location="cpu")
    meta = ckpt["metadata"]
    if meta.get("architecture") != "ProjectedPairAffinityExpert":
        raise ValueError("Paper mode requires a ProjectedPairAffinityExpert ensemble checkpoint")
    model = ExpertEnsemble(
        lambda: ProjectedPairAffinityExpert(meta["peptide_dim"], meta["target_dim"], meta["physchem_dim"]),
        seeds=meta["seeds"],
    )
    model.load_state_dict(ckpt["state_dict"]); model.to(args.device); model.eval()
    peptides = pd.read_csv(require_file(args.peptide_features))
    peptide_store = EmbeddingStore.load(args.peptide_embeddings, args.peptide_embedding_metadata)
    target_store = EmbeddingStore.load(args.target_embeddings, args.target_embedding_metadata)
    target_meta = target_store.metadata.head(args.target_limit) if args.target_limit else target_store.metadata
    coverage = use_coverage(target_meta, args.interaction_mode)
    if coverage:
        if len(model.seeds) != 5 or len(set(model.seeds)) != 5:
            raise ValueError("Coverage requires five independently seeded interaction members")
        validate_panel_indices(target_store.metadata, len(target_store.global_embeddings))
    pc_cols = feature_columns(peptides)
    scaler = StateFeatureScaler.load(args.scaler)
    if scaler.columns != pc_cols: raise ValueError("Scoring descriptors do not match the frozen scaler")
    scaled_pc = scaler.transform(peptides[pc_cols].to_numpy(dtype=np.float32))
    rows = []
    with torch.no_grad():
        for row_index, peptide in enumerate(peptides.itertuples(index=False)):
            peptide_id = str(getattr(peptide, args.peptide_id_column))
            pep = torch.as_tensor(peptide_store.global_by_record_id([peptide_id]), device=args.device)
            pc = torch.as_tensor(scaled_pc[row_index:row_index + 1], device=args.device)
            for target in target_meta.itertuples(index=False):
                target_id = str(target.record_id)
                tar = torch.as_tensor(target_store.global_by_record_id([target_id]), device=args.device)
                member_outputs = [member.forward_with_attention(pep, tar, pc) for member in model.members]
                scores = np.asarray([item["probability"].item() for item in member_outputs])
                attention = np.asarray([item["attention_logit"].item() for item in member_outputs])
                record = {"peptide_id": peptide_id, "target_id": target_id, "s_aff_pair": float(scores.mean())}
                record.update({f"member_{i}": float(score) for i, score in enumerate(scores)})
                record.update({f"attention_{i}": float(score) for i, score in enumerate(attention)})
                rows.append(record)
    pair_df = pd.DataFrame(rows)
    panel_scores = aggregate_coverage(pair_df, target_meta) if coverage else None
    aggregate_members = []
    for i in range(len(model.members)):
        member_frame = pair_df[["peptide_id", "target_id", f"member_{i}", f"attention_{i}"]].rename(columns={f"member_{i}": "s_aff_pair", f"attention_{i}": "attention_logit"})
        aggregate = aggregate_pair_frame(member_frame, attention_noisy_or_weight=args.aggregation_coefficient)
        aggregate_members.append(aggregate.set_index("peptide_id")["S_aff"].rename(f"member_{i}"))
    result = pd.concat(aggregate_members, axis=1)
    result["S_int_mean"] = result.mean(axis=1)
    result["S_int_std"] = result[[f"member_{i}" for i in range(len(model.members))]].std(axis=1, ddof=1)
    best = pair_df.sort_values("s_aff_pair", ascending=False).groupby("peptide_id").first()
    result["top_target_id"] = best["target_id"]
    result["top_target_score"] = best["s_aff_pair"]
    result = result.reset_index()
    if panel_scores is not None:
        result = result.merge(panel_scores, on="peptide_id", validate="one_to_one")
    Path(args.pair_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.aggregate_output).parent.mkdir(parents=True, exist_ok=True)
    pair_df.to_csv(args.pair_output, index=False)
    result.to_csv(args.aggregate_output, index=False)


if __name__ == "__main__": main()
